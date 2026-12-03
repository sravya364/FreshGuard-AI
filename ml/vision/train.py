"""Training, validation calibration, and held-out test evaluation for MobileNetV3-Large."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from ml.vision.model import build_mobilenet_v3_large, save_model_bundle
from ml.vision.preprocessing import (
    CANONICAL_CLASSES,
    CLASS_DISPLAY_MAP,
    IMAGE_SIZE,
    build_eval_transform,
    build_train_transform,
)

DEFAULT_THRESHOLDS = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
VALID_CLASS_WEIGHTING_STRATEGIES = ("inverse", "sqrt_inverse", "none")
PROTECTED_V1_DATA_DIR_NAME = "freshguard_v1"
PROTECTED_V1_ARTIFACT_DIR_NAME = "mobilenet_v3_large_v1"
THRESHOLD_SELECTION_OBJECTIVE = (
    "Select the lowest candidate confidence threshold on the validation set achieving "
    "accepted_accuracy >= 0.9800 (maximizing automated coverage while bounding accepted error rate <= 2.0%); "
    "break ties by higher accepted_coverage, then higher error_capture_rate. If no candidate reaches "
    "0.9800, fall back to the threshold maximizing validation accepted_accuracy (then accepted_coverage)."
)


def is_protected_v1_data_dir(data_dir: Path) -> bool:
    """Return True if data_dir points to the protected v1 dataset directory."""
    norm = data_dir.resolve().as_posix().rstrip("/").lower()
    return norm.endswith(f"/{PROTECTED_V1_DATA_DIR_NAME}") or norm == PROTECTED_V1_DATA_DIR_NAME


def is_protected_v1_artifact_dir(artifact_dir: Path) -> bool:
    """Return True if artifact_dir points to the protected v1 model artifact directory."""
    norm = artifact_dir.resolve().as_posix().rstrip("/").lower()
    return norm.endswith(f"/{PROTECTED_V1_ARTIFACT_DIR_NAME}") or norm == PROTECTED_V1_ARTIFACT_DIR_NAME


def compute_class_weights(
    targets: list[int] | np.ndarray,
    num_classes: int,
    *,
    strategy: str = "inverse",
) -> torch.Tensor:
    """Compute per-class loss weights exclusively from training labels.

    Args:
        targets: Integer training class indices (must never include val/test labels).
        num_classes: Total number of classes.
        strategy: 'inverse' uses N / (K * n_c); 'sqrt_inverse' uses mean-normalized sqrt(N / (K * n_c));
            'none' returns uniform ones.
    """
    if strategy not in VALID_CLASS_WEIGHTING_STRATEGIES:
        raise ValueError(
            f"Unsupported class_weighting strategy '{strategy}'. "
            f"Choose from {VALID_CLASS_WEIGHTING_STRATEGIES}."
        )
    if strategy == "none":
        return torch.ones(num_classes, dtype=torch.float32)

    target_arr = np.asarray(targets, dtype=np.int64)
    if target_arr.size == 0:
        raise ValueError("Cannot compute class weights from an empty target array.")

    counts = np.bincount(target_arr, minlength=num_classes)
    if np.any(counts <= 0):
        missing = [int(idx) for idx, cnt in enumerate(counts) if cnt <= 0]
        raise ValueError(f"Training split has zero samples for class indices: {missing}.")

    raw = float(target_arr.size) / (float(num_classes) * counts.astype(np.float64))
    if strategy == "sqrt_inverse":
        raw = np.sqrt(raw)
        raw = raw / float(raw.mean())
    return torch.tensor(raw, dtype=torch.float32)


def select_recommended_threshold(
    val_threshold_sweep: list[dict[str, Any]],
    *,
    min_accepted_accuracy: float = 0.98,
    fallback_threshold: float = 0.75,
) -> dict[str, Any]:
    """Select the recommended confidence threshold strictly from validation sweep rows."""
    candidates = [row for row in val_threshold_sweep if row.get("accepted_accuracy") is not None]
    if not candidates:
        return {
            "recommended_threshold": fallback_threshold,
            "selection_basis": "fallback_empty_sweep",
            "min_accepted_accuracy_target": min_accepted_accuracy,
            "selection_objective": THRESHOLD_SELECTION_OBJECTIVE,
            "validation_metrics_at_threshold": None,
        }

    meeting_target = [
        row for row in candidates if float(row["accepted_accuracy"]) >= min_accepted_accuracy
    ]
    if meeting_target:
        chosen = min(
            meeting_target,
            key=lambda row: (
                float(row["threshold"]),
                -float(row["accepted_coverage"]),
                -float(row["error_capture_rate"]),
            ),
        )
        basis = "lowest_threshold_meeting_target_accepted_accuracy"
    else:
        chosen = max(
            candidates,
            key=lambda row: (
                float(row["accepted_accuracy"]),
                float(row["accepted_coverage"]),
                -float(row["threshold"]),
            ),
        )
        basis = "best_available_validation_accepted_accuracy"

    return {
        "recommended_threshold": float(chosen["threshold"]),
        "selection_basis": basis,
        "min_accepted_accuracy_target": min_accepted_accuracy,
        "selection_objective": THRESHOLD_SELECTION_OBJECTIVE,
        "validation_metrics_at_threshold": dict(chosen),
    }


def _format_fruit_list(class_names: list[str] | tuple[str, ...]) -> str:
    """Format sorted human-readable fruit categories from canonical class names."""
    fruits = sorted({CLASS_DISPLAY_MAP[name]["fruit_category"] for name in class_names})
    if not fruits:
        return "target produce"
    if len(fruits) == 1:
        return fruits[0]
    if len(fruits) == 2:
        return f"{fruits[0]} and {fruits[1]}"
    return f"{', '.join(fruits[:-1])}, and {fruits[-1]}"


def set_deterministic_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducible CPU training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) on predicted class confidences."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(labels)
    if total == 0:
        return 0.0

    for low, high in zip(bin_edges[:-1], bin_edges[1:], strict=True):
        if high == 1.0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)
        count = int(mask.sum())
        if count == 0:
            continue
        bin_acc = float(accuracies[mask].mean())
        bin_conf = float(confidences[mask].mean())
        ece += (count / total) * abs(bin_acc - bin_conf)
    return round(float(ece), 6)


def fit_temperature_scaling(val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
    """Fit scalar temperature T > 0 by minimizing NLL on validation logits only."""
    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50)
    criterion = nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = criterion(val_logits / temp, val_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted_temp = float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())
    return round(fitted_temp, 4)


def evaluate_confidence_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Evaluate coverage, accepted accuracy, and error capture across confidence thresholds."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = predictions == labels
    total = len(labels)
    total_errors = int((~correct).sum())

    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        accepted_mask = confidences >= threshold
        review_mask = ~accepted_mask
        accepted_count = int(accepted_mask.sum())
        review_count = int(review_mask.sum())
        accepted_errors = int((~correct[accepted_mask]).sum()) if accepted_count > 0 else 0
        flagged_errors = int((~correct[review_mask]).sum()) if review_count > 0 else 0

        accepted_acc = float(correct[accepted_mask].mean()) if accepted_count > 0 else None
        accepted_err_rate = float(accepted_errors / accepted_count) if accepted_count > 0 else None
        error_capture = (
            float(flagged_errors / total_errors) if total_errors > 0 else 1.0
        )

        rows.append(
            {
                "threshold": threshold,
                "total_samples": total,
                "accepted_count": accepted_count,
                "accepted_coverage": round(accepted_count / total, 4) if total else 0.0,
                "human_review_count": review_count,
                "human_review_rate": round(review_count / total, 4) if total else 0.0,
                "accepted_accuracy": round(accepted_acc, 4) if accepted_acc is not None else None,
                "accepted_error_rate": (
                    round(accepted_err_rate, 4) if accepted_err_rate is not None else None
                ),
                "total_model_errors": total_errors,
                "errors_flagged_for_review": flagged_errors,
                "error_capture_rate": round(error_capture, 4),
            }
        )
    return rows


def collect_logits_and_labels(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward pass on a DataLoader and collect raw logits and ground-truth labels."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            all_logits.append(logits.cpu())
            all_labels.append(targets.cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def compute_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute overall, per-class, and confusion matrix metrics from predicted probabilities."""
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(labels, preds))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="macro",
        zero_division=0,
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="weighted",
        zero_division=0,
    )
    label_indices = list(range(len(class_names)))
    per_class = classification_report(
        labels,
        preds,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class_clean = {
        cls_name: {
            "precision": round(float(per_class[cls_name]["precision"]), 4),
            "recall": round(float(per_class[cls_name]["recall"]), 4),
            "f1_score": round(float(per_class[cls_name]["f1-score"]), 4),
            "support": int(per_class[cls_name]["support"]),
        }
        for cls_name in class_names
    }
    cm = confusion_matrix(labels, preds, labels=label_indices).tolist()

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": per_class_clean,
        "confusion_matrix_labels": class_names,
        "confusion_matrix": cm,
    }


def _set_trainable_layers(model: nn.Module, *, unfreeze_last_blocks: int) -> None:
    """Freeze backbone except classifier and optional trailing feature blocks."""
    for param in model.parameters():
        param.requires_grad = False

    if unfreeze_last_blocks > 0:
        features = getattr(model, "features", None)
        if features is not None:
            for block in list(features)[-unfreeze_last_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True

    for param in model.classifier.parameters():
        param.requires_grad = True


def train_and_evaluate(
    *,
    data_dir: Path,
    artifact_dir: Path,
    model_version: str = "mobilenet_v3_large_v2",
    class_weighting: str = "inverse",
    overwrite_artifact_dir: bool = False,
    epochs: int = 8,
    warmup_epochs: int = 2,
    batch_size: int = 32,
    head_lr: float = 1e-3,
    finetune_lr: float = 3e-4,
    weight_decay: float = 1e-4,
    unfreeze_blocks: int = 5,
    initial_threshold: float = 0.75,
    seed: int = 42,
    num_workers: int = 0,
) -> dict[str, Any]:
    """Train MobileNetV3-Large on train, select/calibrate on val, and evaluate once on test."""
    if is_protected_v1_data_dir(data_dir):
        raise ValueError(
            f"Refusing to load protected v1 dataset '{data_dir}'. "
            "Train v2 models exclusively from 'data/processed/freshguard_v2'."
        )
    if is_protected_v1_artifact_dir(artifact_dir):
        raise ValueError(
            f"Refusing to write to protected v1 artifact directory '{artifact_dir}'. "
            "Save v2 artifacts exclusively under 'ml/artifacts/mobilenet_v3_large_v2/'."
        )
    if artifact_dir.exists() and any(artifact_dir.iterdir()) and not overwrite_artifact_dir:
        raise FileExistsError(
            f"Artifact directory '{artifact_dir}' already exists and is non-empty. "
            "Refusing to overwrite without explicit approval (--overwrite)."
        )

    set_deterministic_seed(seed)
    device = torch.device("cpu")
    start_time = time.time()

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"
    for split_path in (train_dir, val_dir, test_dir):
        if not split_path.exists():
            raise FileNotFoundError(f"Prepared split directory not found: '{split_path}'.")

    train_ds = ImageFolder(train_dir, transform=build_train_transform(IMAGE_SIZE))
    val_ds = ImageFolder(val_dir, transform=build_eval_transform(IMAGE_SIZE))
    test_ds = ImageFolder(test_dir, transform=build_eval_transform(IMAGE_SIZE))

    expected_classes = sorted(CANONICAL_CLASSES)
    if train_ds.classes != expected_classes or val_ds.classes != expected_classes or test_ds.classes != expected_classes:
        raise RuntimeError(
            f"Unexpected classes. Expected {expected_classes}, got "
            f"train={train_ds.classes}, val={val_ds.classes}, test={test_ds.classes}."
        )

    class_names = train_ds.classes
    # Compute class weights strictly from training split labels (never val or test)
    train_class_weights = compute_class_weights(
        train_ds.targets,
        len(class_names),
        strategy=class_weighting,
    )
    train_class_weights_map = {
        cls_name: round(float(weight), 6)
        for cls_name, weight in zip(class_names, train_class_weights.tolist(), strict=True)
    }

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = build_mobilenet_v3_large(num_classes=len(class_names), pretrained=True).to(device)
    train_criterion = (
        nn.CrossEntropyLoss(weight=train_class_weights.to(device))
        if class_weighting != "none"
        else nn.CrossEntropyLoss()
    )
    eval_criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    history: list[dict[str, Any]] = []

    optimizer: torch.optim.Optimizer | None = None
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        if epoch == 1:
            _set_trainable_layers(model, unfreeze_last_blocks=0)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=head_lr,
                weight_decay=weight_decay,
            )
            scheduler = None
        elif epoch == warmup_epochs + 1:
            _set_trainable_layers(model, unfreeze_last_blocks=unfreeze_blocks)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=finetune_lr,
                weight_decay=weight_decay,
            )
            remaining_epochs = max(1, epochs - warmup_epochs)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=remaining_epochs,
            )

        assert optimizer is not None
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = train_criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            preds = logits.argmax(dim=1)
            train_correct += int((preds == targets).sum().item())
            train_total += images.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # Validation evaluation for checkpoint selection (unweighted NLL)
        val_logits, val_targets = collect_logits_and_labels(model, val_loader, device)
        val_loss = float(eval_criterion(val_logits, val_targets).item())
        val_probs = torch.softmax(val_logits, dim=1).numpy()
        val_metrics = compute_classification_metrics(val_probs, val_targets.numpy(), class_names)

        is_best = (val_metrics["macro_f1"] > best_val_f1) or (
            val_metrics["macro_f1"] == best_val_f1 and val_loss < best_val_loss
        )
        if is_best:
            best_val_f1 = val_metrics["macro_f1"]
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

        epoch_record = {
            "epoch": epoch,
            "phase": "head_warmup" if epoch <= warmup_epochs else "partial_finetune",
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "is_best_checkpoint": is_best,
            "elapsed_seconds": round(time.time() - epoch_start, 2),
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{epochs} [{epoch_record['phase']}] "
            f"train_loss={epoch_record['train_loss']:.4f} train_acc={epoch_record['train_accuracy']:.4f} "
            f"val_loss={epoch_record['val_loss']:.4f} val_acc={epoch_record['val_accuracy']:.4f} "
            f"val_macro_f1={epoch_record['val_macro_f1']:.4f} "
            f"{'*BEST*' if is_best else ''} ({epoch_record['elapsed_seconds']}s)",
            flush=True,
        )

    # Restore best validation checkpoint before calibration and final test evaluation
    model.load_state_dict(best_state_dict)
    model.eval()

    # Step 1: Validation calibration & threshold selection (val data only, unweighted)
    val_logits, val_targets = collect_logits_and_labels(model, val_loader, device)
    val_labels_np = val_targets.numpy()
    val_probs_raw = torch.softmax(val_logits, dim=1).numpy()
    val_ece_raw = compute_ece(val_probs_raw, val_labels_np)

    fitted_temperature = fit_temperature_scaling(val_logits, val_targets)
    val_probs_cal = torch.softmax(val_logits / fitted_temperature, dim=1).numpy()
    val_ece_cal = compute_ece(val_probs_cal, val_labels_np)

    # Prefer calibrated probabilities if temperature scaling improves or maintains ECE
    if val_ece_cal <= val_ece_raw:
        active_temperature = fitted_temperature
        val_probs_final = val_probs_cal
    else:
        active_temperature = 1.0
        val_probs_final = val_probs_raw

    val_metrics_final = compute_classification_metrics(val_probs_final, val_labels_np, class_names)
    val_threshold_sweep = evaluate_confidence_thresholds(val_probs_final, val_labels_np)
    val_threshold_selection = select_recommended_threshold(
        val_threshold_sweep,
        fallback_threshold=initial_threshold,
    )
    val_recommended_threshold = float(val_threshold_selection["recommended_threshold"])

    # Step 2: Held-out test evaluation (performed ONCE after selection & calibration)
    test_logits, test_targets = collect_logits_and_labels(model, test_loader, device)
    test_labels_np = test_targets.numpy()
    test_probs_raw = torch.softmax(test_logits, dim=1).numpy()
    test_probs_final = torch.softmax(test_logits / active_temperature, dim=1).numpy()

    test_ece_raw = compute_ece(test_probs_raw, test_labels_np)
    test_ece_cal = compute_ece(test_probs_final, test_labels_np)
    test_metrics_final = compute_classification_metrics(test_probs_final, test_labels_np, class_names)
    eval_thresholds = (
        (initial_threshold,)
        if val_recommended_threshold == initial_threshold
        else tuple(sorted({initial_threshold, val_recommended_threshold}))
    )
    test_threshold_rows = evaluate_confidence_thresholds(
        test_probs_final,
        test_labels_np,
        thresholds=eval_thresholds,
    )
    test_by_threshold = {row["threshold"]: row for row in test_threshold_rows}

    training_config = {
        "architecture": "mobilenet_v3_large",
        "model_version": model_version,
        "pretrained_weights": "MobileNet_V3_Large_Weights.DEFAULT",
        "device": "cpu",
        "data_dir": str(data_dir),
        "artifact_dir": str(artifact_dir),
        "class_names": class_names,
        "num_classes": len(class_names),
        "class_weighting_strategy": class_weighting,
        "train_class_weights": train_class_weights_map,
        "image_size": IMAGE_SIZE,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "unfreeze_last_blocks": unfreeze_blocks,
        "batch_size": batch_size,
        "head_lr": head_lr,
        "finetune_lr": finetune_lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "initial_confidence_threshold": initial_threshold,
        "validation_recommended_threshold": val_recommended_threshold,
        "threshold_selection_objective": THRESHOLD_SELECTION_OBJECTIVE,
        "fitted_temperature_on_val": fitted_temperature,
        "active_temperature": active_temperature,
        "best_epoch": best_epoch,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    fruit_scope_list = _format_fruit_list(class_names)
    evaluation_report = {
        "model_version": model_version,
        "best_epoch": best_epoch,
        "training_duration_seconds": round(time.time() - start_time, 2),
        "class_weighting_strategy": class_weighting,
        "train_class_weights": train_class_weights_map,
        "training_history": history,
        "validation_metrics": {
            **val_metrics_final,
            "ece_before_temperature_scaling": val_ece_raw,
            "ece_after_temperature_scaling": val_ece_cal,
            "fitted_temperature": fitted_temperature,
            "active_temperature": active_temperature,
        },
        "validation_threshold_sweep": val_threshold_sweep,
        "validation_threshold_selection": val_threshold_selection,
        "held_out_test_metrics": {
            **test_metrics_final,
            "ece_raw": test_ece_raw,
            "ece_calibrated": test_ece_cal,
            "trust_threshold_evaluation": test_by_threshold[initial_threshold],
            "recommended_threshold_evaluation": test_by_threshold[val_recommended_threshold],
        },
        "scope_limitation": (
            f"Model classifies visible RGB appearance into Fresh/Spoiled across {fruit_scope_list} "
            "only. It cannot detect internal spoilage or certify food safety."
        ),
    }

    save_model_bundle(
        artifact_dir,
        model=model,
        class_names=class_names,
        temperature=active_temperature,
        training_config=training_config,
        evaluation_report=evaluation_report,
        model_version=model_version,
    )
    return evaluation_report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase 2B model training and held-out evaluation."""
    parser = argparse.ArgumentParser(description="Train & evaluate MobileNetV3-Large for FreshGuard AI")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed/freshguard_v2"),
        help="Prepared split directory containing train/, val/, and test/ (default: data/processed/freshguard_v2)",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("ml/artifacts/mobilenet_v3_large_v2"),
        help="Directory to save model.pt, class_mapping.json, training_config.json, evaluation_report.json",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="mobilenet_v3_large_v2",
        help="Model version string saved in checkpoint and evaluation metadata",
    )
    parser.add_argument(
        "--class-weighting",
        choices=list(VALID_CLASS_WEIGHTING_STRATEGIES),
        default="inverse",
        help="Training-only CrossEntropyLoss class weighting strategy (default: inverse)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing non-empty non-v1 artifact directory",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=3e-4)
    parser.add_argument("--unfreeze-blocks", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    try:
        report = train_and_evaluate(
            data_dir=args.data_dir,
            artifact_dir=args.artifact_dir,
            model_version=args.model_version,
            class_weighting=args.class_weighting,
            overwrite_artifact_dir=args.overwrite,
            epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            batch_size=args.batch_size,
            head_lr=args.head_lr,
            finetune_lr=args.finetune_lr,
            unfreeze_blocks=args.unfreeze_blocks,
            initial_threshold=args.threshold,
            seed=args.seed,
        )
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        import sys

        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report["held_out_test_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
