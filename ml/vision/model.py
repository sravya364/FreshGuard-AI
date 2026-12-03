"""MobileNetV3-Large model definition, bundle persistence, and trust-aware inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from ml.vision.preprocessing import (
    CANONICAL_CLASSES,
    CLASS_DISPLAY_MAP,
    IMAGE_SIZE,
    build_eval_transform,
    validate_and_load_image,
)

SCOPE_LIMITATION_NOTICE = (
    "RGB visual inspection evaluates visible surface appearance only. "
    "It cannot detect internal spoilage, hidden pathogens, or certify food safety."
)


def build_mobilenet_v3_large(
    num_classes: int = len(CANONICAL_CLASSES),
    *,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Create a MobileNetV3-Large classifier adapted for FreshGuard AI classes."""
    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_large(weights=weights)

    if isinstance(model.classifier, nn.Sequential) and len(model.classifier) >= 4:
        if isinstance(model.classifier[2], nn.Dropout):
            model.classifier[2] = nn.Dropout(p=dropout, inplace=True)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    else:
        raise RuntimeError("Unexpected MobileNetV3-Large classifier head structure.")

    return model


@dataclass
class LoadedModelBundle:
    """In-memory trained model bundle ready for deterministic CPU inference."""

    model: nn.Module
    class_names: tuple[str, ...]
    temperature: float
    image_size: int
    model_version: str
    transform: Any
    class_display_map: dict[str, dict[str, str]] | None = None


def _resolve_display_map(
    class_names: list[str] | tuple[str, ...],
    explicit_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, dict[str, str]]:
    """Resolve fruit_category and quality_class metadata for every canonical class."""
    resolved: dict[str, dict[str, str]] = {}
    for cls_name in class_names:
        if explicit_map and cls_name in explicit_map:
            resolved[cls_name] = dict(explicit_map[cls_name])
        elif cls_name in CLASS_DISPLAY_MAP:
            resolved[cls_name] = dict(CLASS_DISPLAY_MAP[cls_name])
        else:
            raise KeyError(f"Missing class display mapping for canonical class '{cls_name}'.")
    return resolved


def save_model_bundle(
    artifact_dir: Path,
    *,
    model: nn.Module,
    class_names: list[str] | tuple[str, ...],
    temperature: float,
    training_config: dict[str, Any],
    evaluation_report: dict[str, Any],
    model_version: str = "mobilenet_v3_large_v2",
) -> None:
    """Persist trained model checkpoint, class mapping, training config, and eval report."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    class_list = list(class_names)
    display_map = _resolve_display_map(class_list)

    checkpoint = {
        "architecture": "mobilenet_v3_large",
        "model_version": model_version,
        "num_classes": len(class_list),
        "class_names": class_list,
        "temperature": float(temperature),
        "image_size": int(training_config.get("image_size", IMAGE_SIZE)),
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, artifact_dir / "model.pt")

    class_mapping = {
        "index_to_class": {str(idx): name for idx, name in enumerate(class_list)},
        "class_to_index": {name: idx for idx, name in enumerate(class_list)},
        "class_display_map": display_map,
    }
    (artifact_dir / "class_mapping.json").write_text(
        json.dumps(class_mapping, indent=2),
        encoding="utf-8",
    )
    (artifact_dir / "training_config.json").write_text(
        json.dumps(training_config, indent=2),
        encoding="utf-8",
    )
    (artifact_dir / "evaluation_report.json").write_text(
        json.dumps(evaluation_report, indent=2),
        encoding="utf-8",
    )


def load_model_bundle(artifact_dir: Path) -> LoadedModelBundle:
    """Load a saved MobileNetV3-Large bundle (v1 6-class or v2 16-class) for CPU inference."""
    checkpoint_path = artifact_dir / "model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at '{checkpoint_path}'.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    class_names = tuple(checkpoint["class_names"])
    image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
    temperature = float(checkpoint.get("temperature", 1.0))
    model_version = str(checkpoint.get("model_version", "mobilenet_v3_large_v1"))

    mapping_path = artifact_dir / "class_mapping.json"
    file_display_map: dict[str, dict[str, str]] | None = None
    if mapping_path.exists():
        mapping_payload = json.loads(mapping_path.read_text(encoding="utf-8"))
        raw_display = mapping_payload.get("class_display_map")
        if isinstance(raw_display, dict):
            file_display_map = raw_display
    resolved_display_map = _resolve_display_map(class_names, file_display_map)

    model = build_mobilenet_v3_large(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return LoadedModelBundle(
        model=model,
        class_names=class_names,
        temperature=temperature,
        image_size=image_size,
        model_version=model_version,
        transform=build_eval_transform(image_size=image_size),
        class_display_map=resolved_display_map,
    )


def predict_image_bytes(
    bundle: LoadedModelBundle,
    image_bytes: bytes,
    *,
    confidence_threshold: float = 0.75,
    max_file_bytes: int = 10 * 1024 * 1024,
    min_dimension: int = 64,
    max_aspect_ratio: float = 4.0,
) -> dict[str, Any]:
    """Validate image bytes and run trust-aware inference with confidence thresholding."""
    validated = validate_and_load_image(
        image_bytes,
        max_file_bytes=max_file_bytes,
        min_dimension=min_dimension,
        max_aspect_ratio=max_aspect_ratio,
    )
    tensor = bundle.transform(validated.image).unsqueeze(0)

    with torch.no_grad():
        logits = bundle.model(tensor)
        scaled_logits = logits / max(bundle.temperature, 1e-3)
        probs = torch.softmax(scaled_logits, dim=1).squeeze(0).tolist()

    class_probs = {
        cls_name: round(float(prob), 6)
        for cls_name, prob in zip(bundle.class_names, probs, strict=True)
    }
    top_class = max(class_probs, key=lambda name: class_probs[name])
    top_confidence = float(class_probs[top_class])

    display_map = _resolve_display_map(bundle.class_names, bundle.class_display_map)

    # Aggregate fruit-level and condition-level probabilities across all model classes
    fruit_probs: dict[str, float] = {}
    for cls_name, prob in class_probs.items():
        fruit_label = display_map[cls_name]["fruit_category"]
        fruit_probs[fruit_label] = round(fruit_probs.get(fruit_label, 0.0) + prob, 6)

    top_fruit = max(fruit_probs, key=lambda name: fruit_probs[name])
    top_fruit_conf = float(fruit_probs[top_fruit])
    top_quality = display_map[top_class]["quality_class"]

    review_reasons: list[str] = []
    if top_confidence < confidence_threshold:
        review_reasons.append(
            f"Model confidence ({top_confidence:.3f}) is below threshold ({confidence_threshold:.3f})."
        )
    if validated.quality_warnings:
        review_reasons.extend(validated.quality_warnings)

    needs_human_review = len(review_reasons) > 0
    decision_label = "NEEDS_HUMAN_REVIEW" if needs_human_review else top_class

    return {
        "model_version": bundle.model_version,
        "predicted_class": top_class,
        "predicted_fruit": top_fruit,
        "predicted_quality_class": top_quality,
        "decision_status": decision_label,
        "needs_human_review": needs_human_review,
        "confidence": round(top_confidence, 6),
        "fruit_confidence": round(top_fruit_conf, 6),
        "confidence_threshold": confidence_threshold,
        "temperature_used": bundle.temperature,
        "review_reasons": review_reasons,
        "class_probabilities": class_probs,
        "image_metadata": {
            "format": validated.original_format,
            "width": validated.width,
            "height": validated.height,
            "quality_metrics": validated.quality_metrics,
            "quality_warnings": validated.quality_warnings,
        },
        "scope_limitation": SCOPE_LIMITATION_NOTICE,
    }
