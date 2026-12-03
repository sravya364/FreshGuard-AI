"""Service layer for startup model loading, secure upload handling, and CV inspection."""

from __future__ import annotations

import logging
import sys
import uuid
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import ROOT_DIR, Settings
from app.models.batch import ProduceBatch
from app.models.batch_event import BatchEvent
from app.models.inspection import Inspection
from app.schemas.inspection import InspectionPredictionResponse

# Ensure repository root is importable when uvicorn is launched from backend/
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from ml.vision.model import LoadedModelBundle, load_model_bundle, predict_image_bytes  # noqa: E402
from ml.vision.preprocessing import ImageValidationError  # noqa: E402

logger = logging.getLogger(__name__)

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "application/octet-stream",
}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
UPLOAD_CHUNK_SIZE = 64 * 1024  # 64 KB chunks to enforce size limit before buffering large files


class UnsupportedImageTypeError(ValueError):
    """Raised when uploaded file MIME type or extension is unsupported."""


class ImageTooLargeError(ValueError):
    """Raised when uploaded file exceeds configured maximum byte limit."""


class BatchNotFoundError(LookupError):
    """Raised when a caller supplies a batch_id that does not exist."""


def load_vision_model_safe(model_dir: Path) -> tuple[LoadedModelBundle | None, str | None]:
    """Load the MobileNetV3-Large bundle once at startup without crashing on missing artifacts."""
    try:
        bundle = load_model_bundle(model_dir)
        logger.info("Loaded CV model bundle '%s' from '%s'.", bundle.model_version, model_dir)
        return bundle, None
    except Exception as exc:
        err_msg = f"Failed to load CV model from '{model_dir}': {exc}"
        logger.warning(err_msg)
        return None, err_msg


async def read_upload_bytes_safely(upload: UploadFile, *, max_bytes: int) -> bytes:
    """Validate upload headers and stream bytes in memory up to max_bytes."""
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedImageTypeError(
            f"Unsupported content type '{content_type}'. Allowed types: JPEG, PNG, WEBP."
        )

    filename = (upload.filename or "").strip()
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix and suffix not in ALLOWED_EXTENSIONS:
            raise UnsupportedImageTypeError(
                f"Unsupported file extension '{suffix}'. Allowed extensions: {sorted(ALLOWED_EXTENSIONS)}."
            )

    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise ImageTooLargeError(
                f"Uploaded image exceeds maximum size of {max_bytes // (1024 * 1024)} MB."
            )
        chunks.append(chunk)

    return b"".join(chunks)


def run_image_inspection(
    db: Session,
    *,
    bundle: LoadedModelBundle,
    image_bytes: bytes,
    settings: Settings,
    batch_id: uuid.UUID | None = None,
    actor: str | None = None,
) -> InspectionPredictionResponse:
    """Run trust-aware CV inference and optionally persist the record against an existing batch."""
    batch: ProduceBatch | None = None
    if batch_id is not None:
        batch = db.scalar(select(ProduceBatch).where(ProduceBatch.id == batch_id))
        if batch is None:
            raise BatchNotFoundError(f"Produce batch '{batch_id}' was not found.")

    raw_result: dict[str, Any] = predict_image_bytes(
        bundle,
        image_bytes,
        confidence_threshold=settings.cv_confidence_threshold,
        max_file_bytes=settings.cv_max_image_size_mb * 1024 * 1024,
        min_dimension=settings.cv_min_image_dimension,
        max_aspect_ratio=settings.cv_max_aspect_ratio,
    )

    review_reasons = list(raw_result["review_reasons"])
    predicted_fruit = str(raw_result["predicted_fruit"])
    if batch is not None and batch.produce_type.strip().lower() != predicted_fruit.lower():
        review_reasons.append(
            f"Predicted fruit '{predicted_fruit}' does not match registered batch produce_type '{batch.produce_type}'."
        )

    needs_human_review = len(review_reasons) > 0
    human_review_status = "NEEDS_HUMAN_REVIEW" if needs_human_review else "APPROVED_AUTO"
    quality_warnings = list(raw_result["image_metadata"].get("quality_warnings", []))

    inspection_id: uuid.UUID | None = None
    saved_to_batch = False

    if batch is not None:
        notes_parts = [
            f"Predicted {predicted_fruit} ({raw_result['predicted_quality_class']}) "
            f"with confidence {raw_result['confidence']:.3f}.",
            raw_result["scope_limitation"],
        ]
        if review_reasons:
            notes_parts.append("Review reasons: " + " | ".join(review_reasons))

        inspection = Inspection(
            batch_id=batch.id,
            inspector_type="CV_MODEL",
            inspector_id=raw_result["model_version"],
            quality_grade=(
                "NEEDS_HUMAN_REVIEW"
                if needs_human_review
                else str(raw_result["predicted_quality_class"]).upper()
            ),
            freshness_score=float(raw_result["confidence"]),
            defect_notes=" ".join(notes_parts),
            image_uri=None,  # Uploaded images are processed in-memory and never stored permanently
            extra_metadata={
                "predicted_fruit": predicted_fruit,
                "predicted_quality_class": raw_result["predicted_quality_class"],
                "predicted_class": raw_result["predicted_class"],
                "confidence": raw_result["confidence"],
                "fruit_confidence": raw_result["fruit_confidence"],
                "confidence_threshold": raw_result["confidence_threshold"],
                "needs_human_review": needs_human_review,
                "human_review_status": human_review_status,
                "review_reasons": review_reasons,
                "image_quality_warnings": quality_warnings,
                "image_metadata": raw_result["image_metadata"],
                "class_probabilities": raw_result["class_probabilities"],
                "scope_limitation": raw_result["scope_limitation"],
            },
        )
        db.add(inspection)
        db.flush()

        event = BatchEvent(
            batch_id=batch.id,
            event_type="INSPECTED",
            location=batch.origin_location,
            actor=actor or raw_result["model_version"],
            details={
                "inspection_id": str(inspection.id),
                "predicted_class": raw_result["predicted_class"],
                "confidence": raw_result["confidence"],
                "human_review_status": human_review_status,
            },
        )
        db.add(event)
        db.commit()
        db.refresh(inspection)
        inspection_id = inspection.id
        saved_to_batch = True

    return InspectionPredictionResponse(
        inspection_id=inspection_id,
        batch_id=batch.id if batch is not None else None,
        saved_to_batch=saved_to_batch,
        model_version=raw_result["model_version"],
        predicted_fruit=predicted_fruit,
        predicted_quality_class=raw_result["predicted_quality_class"],
        predicted_class=raw_result["predicted_class"],
        confidence=raw_result["confidence"],
        fruit_confidence=raw_result["fruit_confidence"],
        confidence_threshold=raw_result["confidence_threshold"],
        needs_human_review=needs_human_review,
        human_review_status=human_review_status,
        review_reasons=review_reasons,
        image_quality_warnings=quality_warnings,
        image_metadata=raw_result["image_metadata"],
        class_probabilities=raw_result["class_probabilities"],
        scope_limitation=raw_result["scope_limitation"],
    )


def list_inspections(
    db: Session,
    *,
    batch_id: uuid.UUID | None = None,
    skip: int = 0,
    limit: int = 100,
) -> tuple[list[Inspection], int]:
    """Retrieve saved inspection records, optionally filtered by batch_id."""
    filters = []
    if batch_id is not None:
        filters.append(Inspection.batch_id == batch_id)

    total = db.scalar(select(func.count()).select_from(Inspection).where(*filters)) or 0
    items = list(
        db.scalars(
            select(Inspection)
            .where(*filters)
            .order_by(Inspection.inspected_at.desc())
            .offset(skip)
            .limit(limit)
        ).all()
    )
    return items, total


__all__ = [
    "BatchNotFoundError",
    "ImageTooLargeError",
    "ImageValidationError",
    "UnsupportedImageTypeError",
    "list_inspections",
    "load_vision_model_safe",
    "read_upload_bytes_safely",
    "run_image_inspection",
]
