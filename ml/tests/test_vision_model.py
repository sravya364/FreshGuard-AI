"""Unit tests for Phase 2B image preprocessing, MobileNetV3-Large model, and calibration."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.vision.preprocessing import (
    CANONICAL_CLASSES,
    CLASS_DISPLAY_MAP,
    V1_CANONICAL_CLASSES,
    ImageValidationError,
    validate_and_load_image,
)


def _encode_image(
    size: tuple[int, int] = (224, 224),
    fmt: str = "JPEG",
    *,
    solid_color: tuple[int, int, int] | None = None,
) -> bytes:
    """Create an encoded in-memory image for validation and inference tests."""
    if solid_color is not None:
        img = Image.new("RGB", size, color=solid_color)
    else:
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
        arr[..., 0] = (xx * 3 + yy) % 255
        arr[..., 1] = (xx + yy * 5) % 255
        arr[..., 2] = ((xx ^ yy) * 2) % 255
        img = Image.fromarray(arr, mode="RGB")

    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_validate_and_load_image_accepts_valid_and_rejects_invalid() -> None:
    """Verify valid JPEG/PNG pass while corrupted, tiny, blank, or unsupported files fail."""
    valid_jpeg = _encode_image((224, 224), "JPEG")
    res = validate_and_load_image(valid_jpeg)
    assert res.width == 224
    assert res.height == 224
    assert res.original_format == "JPEG"

    with pytest.raises(ImageValidationError, match="empty"):
        validate_and_load_image(b"")

    with pytest.raises(ImageValidationError, match="Invalid or corrupted"):
        validate_and_load_image(b"not-an-image")

    gif_bytes = _encode_image((128, 128), "GIF")
    with pytest.raises(ImageValidationError, match="Unsupported image format"):
        validate_and_load_image(gif_bytes)

    tiny_bytes = _encode_image((32, 32), "PNG")
    with pytest.raises(ImageValidationError, match="too small"):
        validate_and_load_image(tiny_bytes)

    blank_bytes = _encode_image((128, 128), "PNG", solid_color=(120, 120, 120))
    with pytest.raises(ImageValidationError, match="nearly blank"):
        validate_and_load_image(blank_bytes)


def test_canonical_classes_and_display_map_preserve_v1_and_cover_16_classes() -> None:
    """Verify all 16 canonical classes are mapped while preserving the 6 v1 classes."""
    assert len(V1_CANONICAL_CLASSES) == 6
    assert len(CANONICAL_CLASSES) == 16
    assert set(V1_CANONICAL_CLASSES).issubset(set(CANONICAL_CLASSES))
    assert list(CANONICAL_CLASSES) == sorted(CANONICAL_CLASSES)
    assert set(CLASS_DISPLAY_MAP.keys()) == set(CANONICAL_CLASSES)

    fruits = {CLASS_DISPLAY_MAP[c]["fruit_category"] for c in CANONICAL_CLASSES}
    assert fruits == {
        "Banana",
        "Lemon",
        "Lulo",
        "Mango",
        "Orange",
        "Strawberry",
        "Tamarillo",
        "Tomato",
    }
    assert CLASS_DISPLAY_MAP["banana_fresh"] == {"fruit_category": "Banana", "quality_class": "Fresh"}
    assert CLASS_DISPLAY_MAP["tomato_spoiled"] == {"fruit_category": "Tomato", "quality_class": "Spoiled"}


def test_mobilenet_bundle_save_load_16_classes_and_v1_backward_compatibility(tmp_path: Path) -> None:
    """Verify 16-class v2 bundle and backward-compatible 6-class v1 bundle loading/inference."""
    import torch

    from ml.vision.model import (
        SCOPE_LIMITATION_NOTICE,
        build_mobilenet_v3_large,
        load_model_bundle,
        predict_image_bytes,
        save_model_bundle,
    )

    # 1. 16-class v2 bundle
    model_v2 = build_mobilenet_v3_large(num_classes=len(CANONICAL_CLASSES), pretrained=False)
    model_v2.eval()
    out_v2 = model_v2(torch.randn(2, 3, 224, 224))
    assert out_v2.shape == (2, 16)

    v2_dir = tmp_path / "artifact_v2"
    save_model_bundle(
        v2_dir,
        model=model_v2,
        class_names=CANONICAL_CLASSES,
        temperature=1.2,
        training_config={"epochs": 1, "image_size": 224},
        evaluation_report={"status": "unit_test"},
        model_version="mobilenet_v3_large_v2",
    )

    assert (v2_dir / "model.pt").exists()
    assert (v2_dir / "class_mapping.json").exists()
    assert (v2_dir / "training_config.json").exists()
    assert (v2_dir / "evaluation_report.json").exists()

    mapping_v2 = json.loads((v2_dir / "class_mapping.json").read_text(encoding="utf-8"))
    assert len(mapping_v2["index_to_class"]) == 16

    bundle_v2 = load_model_bundle(v2_dir)
    assert bundle_v2.model_version == "mobilenet_v3_large_v2"
    assert len(bundle_v2.class_names) == 16
    img_bytes = _encode_image((224, 224), "JPEG")

    pred_review = predict_image_bytes(bundle_v2, img_bytes, confidence_threshold=0.9999)
    assert pred_review["model_version"] == "mobilenet_v3_large_v2"
    assert pred_review["needs_human_review"] is True
    assert pred_review["decision_status"] == "NEEDS_HUMAN_REVIEW"
    assert len(pred_review["review_reasons"]) >= 1
    assert pred_review["scope_limitation"] == SCOPE_LIMITATION_NOTICE
    assert len(pred_review["class_probabilities"]) == 16

    pred_accept = predict_image_bytes(bundle_v2, img_bytes, confidence_threshold=0.01)
    assert pred_accept["needs_human_review"] is False
    assert pred_accept["decision_status"] == pred_accept["predicted_class"]

    # 2. Synthetic 6-class v1 bundle backward compatibility
    model_v1 = build_mobilenet_v3_large(num_classes=len(V1_CANONICAL_CLASSES), pretrained=False)
    model_v1.eval()
    v1_dir = tmp_path / "artifact_v1"
    save_model_bundle(
        v1_dir,
        model=model_v1,
        class_names=V1_CANONICAL_CLASSES,
        temperature=1.0,
        training_config={"epochs": 1, "image_size": 224},
        evaluation_report={"status": "unit_test_v1"},
        model_version="mobilenet_v3_large_v1",
    )
    bundle_v1 = load_model_bundle(v1_dir)
    assert bundle_v1.model_version == "mobilenet_v3_large_v1"
    assert len(bundle_v1.class_names) == 6
    pred_v1 = predict_image_bytes(bundle_v1, img_bytes, confidence_threshold=0.01)
    assert pred_v1["predicted_fruit"] in {"Banana", "Mango", "Tomato"}
    assert len(pred_v1["class_probabilities"]) == 6

    # 3. Verify real persisted v1 artifact bundle on disk remains loadable if present
    real_v1_dir = Path("ml/artifacts/mobilenet_v3_large_v1")
    if (real_v1_dir / "model.pt").exists():
        real_bundle = load_model_bundle(real_v1_dir)
        assert real_bundle.model_version == "mobilenet_v3_large_v1"
        assert real_bundle.class_names == V1_CANONICAL_CLASSES
        real_pred = predict_image_bytes(real_bundle, img_bytes)
        assert real_pred["predicted_fruit"] in {"Banana", "Mango", "Tomato"}


def test_calibration_threshold_selection_and_class_weights() -> None:
    """Verify ECE, 16-class metrics, validation threshold selection, and class weights."""
    from ml.vision.train import (
        compute_class_weights,
        compute_classification_metrics,
        compute_ece,
        evaluate_confidence_thresholds,
        select_recommended_threshold,
    )

    row0 = [0.85] + [0.01] * 15  # correct if label=0, high conf (0.85)
    row1 = [0.55] + [0.03] * 15  # wrong if label=1, low conf (0.55)
    row2 = [0.01, 0.85] + [0.01] * 14  # correct if label=1, high conf (0.85)
    probs = np.array([row0, row1, row2])
    labels = np.array([0, 1, 1])

    ece = compute_ece(probs, labels, n_bins=5)
    assert 0.0 <= ece <= 1.0

    sweep = evaluate_confidence_thresholds(probs, labels, thresholds=(0.50, 0.75, 0.90))
    assert sweep[0]["threshold"] == 0.50
    assert sweep[0]["accepted_count"] == 3
    assert sweep[0]["human_review_count"] == 0

    assert sweep[1]["threshold"] == 0.75
    assert sweep[1]["accepted_count"] == 2
    assert sweep[1]["human_review_count"] == 1
    assert sweep[1]["accepted_accuracy"] == 1.0
    assert sweep[1]["error_capture_rate"] == 1.0

    selection = select_recommended_threshold(sweep, min_accepted_accuracy=0.98, fallback_threshold=0.75)
    assert selection["recommended_threshold"] == 0.75
    assert selection["selection_basis"] == "lowest_threshold_meeting_target_accepted_accuracy"

    metrics = compute_classification_metrics(probs, labels, list(CANONICAL_CLASSES))
    assert metrics["accuracy"] == round(2 / 3, 4)
    assert len(metrics["confusion_matrix"]) == 16

    # Inverse-frequency training weights: 2 classes with counts [1, 3] -> weights [2.0, 2/3]
    weights = compute_class_weights([0, 1, 1, 1], num_classes=2, strategy="inverse")
    assert np.isclose(weights[0].item(), 2.0)
    assert np.isclose(weights[1].item(), 2.0 / 3.0)
    assert weights[0].item() > weights[1].item()

    with pytest.raises(ValueError, match="zero samples"):
        compute_class_weights([0, 0], num_classes=2, strategy="inverse")


def test_training_guards_protect_v1_and_non_empty_artifacts(tmp_path: Path) -> None:
    """Ensure train_and_evaluate refuses v1 dataset/artifact paths and unapproved overwrites."""
    from ml.vision.train import train_and_evaluate

    safe_data = tmp_path / "freshguard_v2"
    safe_artifact = tmp_path / "mobilenet_v3_large_v2"

    with pytest.raises(ValueError, match="freshguard_v1"):
        train_and_evaluate(
            data_dir=Path("data/processed/freshguard_v1"),
            artifact_dir=safe_artifact,
        )

    with pytest.raises(ValueError, match="mobilenet_v3_large_v1"):
        train_and_evaluate(
            data_dir=safe_data,
            artifact_dir=Path("ml/artifacts/mobilenet_v3_large_v1"),
        )

    non_empty_dir = tmp_path / "existing_artifact"
    non_empty_dir.mkdir(parents=True)
    (non_empty_dir / "model.pt").write_bytes(b"placeholder")
    with pytest.raises(FileExistsError, match="already exists"):
        train_and_evaluate(
            data_dir=safe_data,
            artifact_dir=non_empty_dir,
            overwrite_artifact_dir=False,
        )
