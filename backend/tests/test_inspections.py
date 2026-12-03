"""End-to-end API tests for Phase 2C FastAPI CV image inspection integration."""

import io
import uuid
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import ROOT_DIR, Settings, get_settings
from app.models.batch_event import BatchEvent
from app.models.inspection import Inspection


def _make_image_bytes(
    size: tuple[int, int] = (224, 224),
    fmt: str = "JPEG",
    *,
    dark: bool = False,
    solid_color: tuple[int, int, int] | None = None,
) -> bytes:
    """Create an in-memory encoded image for API upload tests."""
    if solid_color is not None:
        img = Image.new("RGB", size, color=solid_color)
    else:
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
        if dark:
            # Mean brightness ~18/255 with visible texture (contrast_std > 3.0) -> triggers dark warning
            arr[..., 0] = 10 + ((xx * 3 + yy) % 16)
            arr[..., 1] = 10 + ((xx + yy * 5) % 16)
            arr[..., 2] = 10 + (((xx ^ yy) * 2) % 16)
        else:
            arr[..., 0] = (xx * 3 + yy) % 255
            arr[..., 1] = (xx + yy * 5) % 255
            arr[..., 2] = ((xx ^ yy) * 2) % 255
        img = Image.fromarray(arr, mode="RGB")

    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


SUPPORTED_FRUITS = {
    "Banana",
    "Lemon",
    "Lulo",
    "Mango",
    "Orange",
    "Strawberry",
    "Tamarillo",
    "Tomato",
}


def test_inspect_valid_image_standalone_and_batch_persistence(
    client: TestClient,
    db_session: Session,
) -> None:
    """POST /api/v1/inspections returns prediction fields and saves when batch_id is given."""
    # Prefer a real held-out v2 test banana image if present on disk; fall back to synthetic image
    sample_dir = ROOT_DIR / "data" / "processed" / "freshguard_v2" / "test" / "banana_fresh"
    real_samples = sorted(sample_dir.glob("*.jpg")) if sample_dir.exists() else []
    if real_samples:
        img_bytes = real_samples[0].read_bytes()
        filename = real_samples[0].name
    else:
        img_bytes = _make_image_bytes((224, 224), "JPEG")
        filename = "sample.jpg"

    # 1. Standalone inspection (no batch_id)
    resp = client.post(
        "/api/v1/inspections",
        files={"file": (filename, img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["saved_to_batch"] is False
    assert body["inspection_id"] is None
    assert body["model_version"] == "mobilenet_v3_large_v2"
    assert body["predicted_fruit"] in SUPPORTED_FRUITS
    assert body["predicted_quality_class"] in {"Fresh", "Spoiled"}
    assert len(body["class_probabilities"]) == 16
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["confidence_threshold"] == 0.75
    assert body["human_review_status"] in {"APPROVED_AUTO", "NEEDS_HUMAN_REVIEW"}
    assert isinstance(body["image_quality_warnings"], list)
    assert "internal spoilage" in body["scope_limitation"].lower()
    assert "food safety" in body["scope_limitation"].lower()

    if real_samples:
        assert body["predicted_fruit"] == "Banana"
        assert body["predicted_quality_class"] == "Fresh"
        assert body["needs_human_review"] is False
        assert body["human_review_status"] == "APPROVED_AUTO"

    # 2. Register a batch and inspect against its batch_id
    batch_resp = client.post(
        "/api/v1/batches",
        json={
            "batch_code": "FG-2026-CV01",
            "produce_type": "Banana",
            "origin_location": "Cold Room A",
            "quantity_kg": 150.0,
            "harvested_at": "2026-12-01T06:00:00Z",
        },
    )
    assert batch_resp.status_code == 201
    batch_id = batch_resp.json()["id"]

    saved_resp = client.post(
        "/api/v1/inspections",
        data={"batch_id": batch_id, "actor": "qc-station-01"},
        files={"file": (filename, img_bytes, "image/jpeg")},
    )
    assert saved_resp.status_code == 200
    saved_body = saved_resp.json()
    assert saved_body["saved_to_batch"] is True
    assert saved_body["batch_id"] == batch_id
    assert saved_body["inspection_id"] is not None

    # Verify DB persistence without storing raw image on disk
    db_inspections = list(db_session.scalars(select(Inspection)).all())
    assert len(db_inspections) == 1
    assert db_inspections[0].inspector_type == "CV_MODEL"
    assert db_inspections[0].image_uri is None

    db_events = list(db_session.scalars(select(BatchEvent)).all())
    assert [e.event_type for e in db_events] == ["REGISTERED", "INSPECTED"]

    list_resp = client.get("/api/v1/inspections", params={"batch_id": batch_id})
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1


def test_inspect_rejects_invalid_file_format(client: TestClient) -> None:
    """Non-image MIME types and unsupported image formats return HTTP 415."""
    txt_resp = client.post(
        "/api/v1/inspections",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert txt_resp.status_code == 415

    gif_bytes = _make_image_bytes((128, 128), "GIF")
    gif_resp = client.post(
        "/api/v1/inspections",
        files={"file": ("anim.gif", gif_bytes, "image/gif")},
    )
    assert gif_resp.status_code == 415


def test_inspect_rejects_corrupted_and_invalid_dimension_images(client: TestClient) -> None:
    """Corrupted bytes, empty files, tiny dimensions, and blank frames return HTTP 422."""
    corrupt_resp = client.post(
        "/api/v1/inspections",
        files={"file": ("broken.jpg", b"not-a-valid-jpeg-stream", "image/jpeg")},
    )
    assert corrupt_resp.status_code == 422

    empty_resp = client.post(
        "/api/v1/inspections",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert empty_resp.status_code == 422

    tiny_bytes = _make_image_bytes((32, 32), "PNG")
    tiny_resp = client.post(
        "/api/v1/inspections",
        files={"file": ("tiny.png", tiny_bytes, "image/png")},
    )
    assert tiny_resp.status_code == 422

    blank_bytes = _make_image_bytes((128, 128), "PNG", solid_color=(128, 128, 128))
    blank_resp = client.post(
        "/api/v1/inspections",
        files={"file": ("blank.png", blank_bytes, "image/png")},
    )
    assert blank_resp.status_code == 422


def test_inspect_rejects_oversized_image(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Images exceeding CV_MAX_IMAGE_SIZE_MB are rejected with HTTP 413."""
    from app.api.v1 import inspections as inspections_module

    monkeypatch.setattr(
        inspections_module,
        "get_settings",
        lambda: Settings(cv_max_image_size_mb=1),
    )
    oversized_payload = b"\xff\xd8\xff" + (b"0" * (1024 * 1024 + 128))
    resp = client.post(
        "/api/v1/inspections",
        files={"file": ("huge.jpg", oversized_payload, "image/jpeg")},
    )
    assert resp.status_code == 413


def test_inspect_flags_low_confidence_for_human_review(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Predictions below the 0.75 confidence threshold are flagged NEEDS_HUMAN_REVIEW."""
    import torch

    bundle = client.app.state.vision_bundle
    assert bundle is not None
    # Return uniform logits so softmax yields 1/num_classes (< 0.75 threshold) deterministically
    monkeypatch.setattr(
        bundle,
        "model",
        lambda x: torch.zeros((x.shape[0], len(bundle.class_names))),
    )
    img_bytes = _make_image_bytes((224, 224), "JPEG")
    resp = client.post(
        "/api/v1/inspections",
        files={"file": ("uncertain.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["confidence"] < 0.75
    assert body["confidence_threshold"] == 0.75
    assert body["needs_human_review"] is True
    assert body["human_review_status"] == "NEEDS_HUMAN_REVIEW"
    assert any("below threshold" in reason.lower() for reason in body["review_reasons"])


def test_inspect_reports_image_quality_warnings_and_flags_review(client: TestClient) -> None:
    """Dark low-contrast images emit quality warnings and require human review."""
    dark_bytes = _make_image_bytes((224, 224), "PNG", dark=True)
    resp = client.post(
        "/api/v1/inspections",
        files={"file": ("dark.png", dark_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["image_quality_warnings"]) >= 1
    assert any("dark" in w.lower() for w in body["image_quality_warnings"])
    assert body["needs_human_review"] is True
    assert body["human_review_status"] == "NEEDS_HUMAN_REVIEW"


def test_inspect_returns_404_for_unknown_batch_id(client: TestClient) -> None:
    """Supplying a nonexistent batch_id returns HTTP 404."""
    img_bytes = _make_image_bytes((224, 224), "JPEG")
    missing_id = str(uuid.uuid4())
    resp = client.post(
        "/api/v1/inspections",
        data={"batch_id": missing_id},
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 404


def test_model_unavailable_returns_503_and_degraded_health(client: TestClient) -> None:
    """When startup model bundle is missing, /inspections returns 503 and /health reports degraded."""
    original_bundle = client.app.state.vision_bundle
    original_err = client.app.state.vision_load_error
    try:
        client.app.state.vision_bundle = None
        client.app.state.vision_load_error = "Artifact missing in test"

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_body = health_resp.json()
        assert health_body["status"] == "degraded"
        assert health_body["database"] == "connected"
        assert health_body["vision_model"] == "unavailable"

        img_bytes = _make_image_bytes((224, 224), "JPEG")
        inspect_resp = client.post(
            "/api/v1/inspections",
            files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
        )
        assert inspect_resp.status_code == 503
        assert "unavailable" in inspect_resp.json()["detail"].lower()
    finally:
        client.app.state.vision_bundle = original_bundle
        client.app.state.vision_load_error = original_err
        get_settings.cache_clear()


@pytest.mark.parametrize(
    ("class_folder", "expected_fruit", "expected_quality"),
    [
        ("lemon_spoiled", "Lemon", "Spoiled"),
        ("lulo_fresh", "Lulo", "Fresh"),
        ("orange_fresh", "Orange", "Fresh"),
        ("strawberry_spoiled", "Strawberry", "Spoiled"),
        ("tamarillo_spoiled", "Tamarillo", "Spoiled"),
    ],
)
def test_inspect_supports_additional_v2_fruits_and_16_classes(
    client: TestClient,
    class_folder: str,
    expected_fruit: str,
    expected_quality: str,
) -> None:
    """POST /api/v1/inspections predicts all newly added v2 fruits with 16 class probabilities."""
    sample_dir = ROOT_DIR / "data" / "processed" / "freshguard_v2" / "test" / class_folder
    samples = sorted(sample_dir.glob("*.jpg")) if sample_dir.exists() else []
    if not samples:
        pytest.skip(f"Held-out v2 sample directory not available: {sample_dir}")

    sample_path = samples[0]
    resp = client.post(
        "/api/v1/inspections",
        files={"file": (sample_path.name, sample_path.read_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "mobilenet_v3_large_v2"
    assert body["predicted_fruit"] == expected_fruit
    assert body["predicted_quality_class"] == expected_quality
    assert body["predicted_class"] == class_folder
    assert len(body["class_probabilities"]) == 16
    assert abs(sum(body["class_probabilities"].values()) - 1.0) < 0.01


def test_inspect_flags_batch_produce_type_mismatch_for_human_review(
    client: TestClient,
) -> None:
    """Linking an image whose predicted fruit mismatches the batch produce_type flags human review."""
    sample_dir = ROOT_DIR / "data" / "processed" / "freshguard_v2" / "test" / "orange_fresh"
    samples = sorted(sample_dir.glob("*.jpg")) if sample_dir.exists() else []
    if not samples:
        pytest.skip(f"Held-out v2 sample directory not available: {sample_dir}")

    batch_resp = client.post(
        "/api/v1/batches",
        json={
            "batch_code": "FG-2026-MISMATCH",
            "produce_type": "Strawberry",
            "origin_location": "Cold Room C",
            "quantity_kg": 80.0,
            "harvested_at": "2026-12-03T06:00:00Z",
        },
    )
    assert batch_resp.status_code == 201
    batch_id = batch_resp.json()["id"]

    sample_path = samples[0]
    resp = client.post(
        "/api/v1/inspections",
        data={"batch_id": batch_id},
        files={"file": (sample_path.name, sample_path.read_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_fruit"] == "Orange"
    assert body["saved_to_batch"] is True
    assert body["needs_human_review"] is True
    assert body["human_review_status"] == "NEEDS_HUMAN_REVIEW"
    assert any("does not match registered batch produce_type" in r for r in body["review_reasons"])
