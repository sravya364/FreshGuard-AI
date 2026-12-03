"""Endpoints for CV-based produce image inspection and saved inspection queries."""

import uuid

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_db
from app.schemas.inspection import (
    InspectionListResponse,
    InspectionPredictionResponse,
    InspectionRecordResponse,
)
from app.services.inspection_service import (
    BatchNotFoundError,
    ImageTooLargeError,
    ImageValidationError,
    UnsupportedImageTypeError,
    list_inspections,
    read_upload_bytes_safely,
    run_image_inspection,
)

router = APIRouter(prefix="/inspections", tags=["inspections"])


@router.post(
    "",
    response_model=InspectionPredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect an uploaded fruit image for visible quality condition",
)
async def inspect_produce_image(
    request: Request,
    file: UploadFile = File(..., description="Fruit RGB image (JPEG, PNG, or WEBP)"),
    batch_id: uuid.UUID | None = Form(
        default=None,
        description="Optional registered produce batch ID to persist inspection results",
    ),
    actor: str | None = Form(default=None, max_length=120),
    db: Session = Depends(get_db),
) -> InspectionPredictionResponse:
    """Validate uploaded image, run trust-aware MobileNetV3-Large inference, and return predictions."""
    bundle = getattr(request.app.state, "vision_bundle", None)
    if bundle is None:
        load_err = getattr(request.app.state, "vision_load_error", "CV model is not loaded.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vision inspection model is currently unavailable: {load_err}",
        )

    settings = get_settings()
    max_bytes = settings.cv_max_image_size_mb * 1024 * 1024

    try:
        image_bytes = await read_upload_bytes_safely(file, max_bytes=max_bytes)
        return run_image_inspection(
            db,
            bundle=bundle,
            image_bytes=image_bytes,
            settings=settings,
            batch_id=batch_id,
            actor=actor,
        )
    except UnsupportedImageTypeError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except ImageTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except BatchNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    finally:
        await file.close()


@router.get(
    "",
    response_model=InspectionListResponse,
    summary="Retrieve saved inspection records",
)
def get_inspections(
    batch_id: uuid.UUID | None = Query(default=None, description="Optional batch ID filter"),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> InspectionListResponse:
    """Return persisted batch inspection records ordered from newest to oldest."""
    items, total = list_inspections(db, batch_id=batch_id, skip=skip, limit=limit)
    return InspectionListResponse(
        items=[InspectionRecordResponse.model_validate(item) for item in items],
        total=total,
    )
