"""Image validation, quality checks, and preprocessing transforms for FreshGuard AI."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

V1_CANONICAL_CLASSES: tuple[str, ...] = (
    "banana_fresh",
    "banana_spoiled",
    "mango_fresh",
    "mango_spoiled",
    "tomato_fresh",
    "tomato_spoiled",
)

CANONICAL_CLASSES: tuple[str, ...] = (
    "banana_fresh",
    "banana_spoiled",
    "lemon_fresh",
    "lemon_spoiled",
    "lulo_fresh",
    "lulo_spoiled",
    "mango_fresh",
    "mango_spoiled",
    "orange_fresh",
    "orange_spoiled",
    "strawberry_fresh",
    "strawberry_spoiled",
    "tamarillo_fresh",
    "tamarillo_spoiled",
    "tomato_fresh",
    "tomato_spoiled",
)

CLASS_DISPLAY_MAP: dict[str, dict[str, str]] = {
    "banana_fresh": {"fruit_category": "Banana", "quality_class": "Fresh"},
    "banana_spoiled": {"fruit_category": "Banana", "quality_class": "Spoiled"},
    "lemon_fresh": {"fruit_category": "Lemon", "quality_class": "Fresh"},
    "lemon_spoiled": {"fruit_category": "Lemon", "quality_class": "Spoiled"},
    "lulo_fresh": {"fruit_category": "Lulo", "quality_class": "Fresh"},
    "lulo_spoiled": {"fruit_category": "Lulo", "quality_class": "Spoiled"},
    "mango_fresh": {"fruit_category": "Mango", "quality_class": "Fresh"},
    "mango_spoiled": {"fruit_category": "Mango", "quality_class": "Spoiled"},
    "orange_fresh": {"fruit_category": "Orange", "quality_class": "Fresh"},
    "orange_spoiled": {"fruit_category": "Orange", "quality_class": "Spoiled"},
    "strawberry_fresh": {"fruit_category": "Strawberry", "quality_class": "Fresh"},
    "strawberry_spoiled": {"fruit_category": "Strawberry", "quality_class": "Spoiled"},
    "tamarillo_fresh": {"fruit_category": "Tamarillo", "quality_class": "Fresh"},
    "tamarillo_spoiled": {"fruit_category": "Tamarillo", "quality_class": "Spoiled"},
    "tomato_fresh": {"fruit_category": "Tomato", "quality_class": "Fresh"},
    "tomato_spoiled": {"fruit_category": "Tomato", "quality_class": "Spoiled"},
}

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SUPPORTED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, integrity, dimension, or quality validation."""


@dataclass(frozen=True)
class ValidatedImageResult:
    """Validated RGB image alongside structural and visual quality diagnostics."""

    image: Image.Image
    original_format: str
    width: int
    height: int
    quality_metrics: dict[str, float]
    quality_warnings: list[str]


def compute_image_quality_metrics(rgb_image: Image.Image) -> dict[str, float]:
    """Compute lightweight brightness, contrast, and sharpness metrics on an RGB image."""
    gray = np.asarray(rgb_image.convert("L"), dtype=np.float32)
    mean_brightness = float(gray.mean())
    contrast_std = float(gray.std())
    # Finite-difference edge energy as a fast, deterministic sharpness proxy
    dx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
    dy = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
    sharpness_score = float((dx + dy) / 2.0)
    return {
        "mean_brightness": round(mean_brightness, 3),
        "contrast_std": round(contrast_std, 3),
        "sharpness_score": round(sharpness_score, 3),
    }


def validate_and_load_image(
    image_bytes: bytes,
    *,
    max_file_bytes: int = 10 * 1024 * 1024,
    min_dimension: int = 64,
    max_aspect_ratio: float = 4.0,
) -> ValidatedImageResult:
    """Decode, verify, and quality-check raw image bytes for CV inference.

    Rejects empty payloads, oversized files, unsupported formats, corrupted images,
    tiny/extreme-aspect images, and blank/unusable frames.
    """
    if not image_bytes:
        raise ImageValidationError("Uploaded image file is empty.")

    if len(image_bytes) > max_file_bytes:
        raise ImageValidationError(
            f"Image file exceeds maximum allowed size ({max_file_bytes // (1024 * 1024)} MB)."
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            img_format = (probe.format or "").upper()
            if img_format not in SUPPORTED_PIL_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{img_format or 'UNKNOWN'}'. "
                    f"Supported formats: {sorted(SUPPORTED_PIL_FORMATS)}."
                )
            probe.verify()

        with Image.open(io.BytesIO(image_bytes)) as decoded:
            oriented = ImageOps.exif_transpose(decoded)
            rgb_image = oriented.convert("RGB")
            rgb_image.load()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image file: {exc}") from exc

    width, height = rgb_image.size
    if width < min_dimension or height < min_dimension:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) are too small; "
            f"minimum required is {min_dimension}x{min_dimension} pixels."
        )

    aspect_ratio = max(width / height, height / width)
    if aspect_ratio > max_aspect_ratio:
        raise ImageValidationError(
            f"Image aspect ratio ({aspect_ratio:.2f}:1) is too extreme; "
            f"maximum supported is {max_aspect_ratio:.1f}:1."
        )

    metrics = compute_image_quality_metrics(rgb_image)
    if metrics["contrast_std"] < 3.0:
        raise ImageValidationError(
            "Image appears nearly blank or uniform (extremely low visual contrast)."
        )
    if metrics["mean_brightness"] < 5.0 or metrics["mean_brightness"] > 250.0:
        raise ImageValidationError(
            f"Image exposure is unusable (mean brightness={metrics['mean_brightness']:.1f}/255)."
        )

    warnings: list[str] = []
    if metrics["mean_brightness"] < 35.0:
        warnings.append("Image is very dark; human review may be needed.")
    elif metrics["mean_brightness"] > 225.0:
        warnings.append("Image is overexposed; human review may be needed.")
    if metrics["sharpness_score"] < 1.5:
        warnings.append("Image appears blurry/low-detail; confidence may be reduced.")

    return ValidatedImageResult(
        image=rgb_image,
        original_format=img_format,
        width=width,
        height=height,
        quality_metrics=metrics,
        quality_warnings=warnings,
    )


def build_train_transform(image_size: int = IMAGE_SIZE) -> Any:
    """Build PyTorch training transforms (augmentation applied strictly to training split)."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.82, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transform(image_size: int = IMAGE_SIZE) -> Any:
    """Build deterministic preprocessing transforms for validation, test, and inference."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
