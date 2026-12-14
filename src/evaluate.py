import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.transforms import CLASSES


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device | str,
    class_names: list[str] = CLASSES,
) -> dict[str, Any]:
    """Run unified evaluation on a DataLoader and return metrics, predictions, and timing."""
    model.eval()
    criterion = nn.CrossEntropyLoss()

    y_true: list[int] = []
    y_pred: list[int] = []
    y_probs_chunks: list[np.ndarray] = []

    total_loss = 0.0
    total_samples = 0
    total_forward_sec = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(images)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        total_forward_sec += time.perf_counter() - t0

        loss = criterion(logits, labels)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        y_probs_chunks.append(probs.cpu().numpy())

    y_true_arr = np.array(y_true, dtype=int)
    y_pred_arr = np.array(y_pred, dtype=int)
    y_probs_arr = np.concatenate(y_probs_chunks, axis=0) if y_probs_chunks else np.empty((0, len(class_names)))

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(len(class_names))))
    param_counts = count_parameters(model)

    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in class_names
    }

    return {
        "loss": round(total_loss / max(total_samples, 1), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "macro_f1": round(float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)), 4),
        "avg_inference_ms_per_image": round((total_forward_sec / max(total_samples, 1)) * 1000.0, 3),
        "num_parameters": param_counts["total"],
        "trainable_parameters": param_counts["trainable"],
        "num_samples": total_samples,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
        "y_probs": y_probs_arr,
    }


def save_metrics_report(
    eval_result: dict[str, Any],
    out_path: str | Path,
    model_name: str,
    checkpoint_path: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist serializable evaluation metrics to JSON for cross-model comparison."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_name": model_name,
        "test_loss": eval_result["loss"],
        "test_accuracy": eval_result["accuracy"],
        "test_macro_f1": eval_result["macro_f1"],
        "test_weighted_f1": eval_result["weighted_f1"],
        "avg_inference_ms_per_image": eval_result["avg_inference_ms_per_image"],
        "num_parameters": eval_result["num_parameters"],
        "trainable_parameters": eval_result["trainable_parameters"],
        "num_test_samples": eval_result["num_samples"],
        "per_class": eval_result["per_class"],
        "confusion_matrix": eval_result["confusion_matrix"],
    }

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        size_mb = Path(checkpoint_path).stat().st_size / (1024 * 1024)
        payload["checkpoint_size_mb"] = round(size_mb, 2)

    if extra:
        payload.update(extra)

    with out_file.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return out_file


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str] = CLASSES,
    title: str = "Confusion Matrix (Test Set)",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot a confusion matrix with raw counts and row-normalized percentages."""
    cm_arr = np.asarray(cm, dtype=int)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, np.maximum(row_sums, 1))

    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.5))

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Передбачений клас (Predicted)")
    ax.set_ylabel("Справжній клас (True)")
    ax.set_title(title)

    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}\n({cm_norm[i, j] * 100:.0f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
            )

    return ax
