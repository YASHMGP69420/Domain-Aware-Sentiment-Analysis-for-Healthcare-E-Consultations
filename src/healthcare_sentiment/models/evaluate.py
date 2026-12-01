"""Clinical evaluation metrics and ROC-AUC / confusion matrix plotters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    y_prob: np.ndarray,
    label_names: list[str],
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, Macro/Weighted F1, and per-class & macro ROC-AUC."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    y_prob_arr = np.asarray(y_prob)
    num_classes = len(label_names)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )

    per_class_roc_auc: dict[str, float | None] = {}
    present_classes = set(np.unique(y_true_arr).tolist())

    if num_classes == 2:
        if len(present_classes) == 2:
            auc_val = float(roc_auc_score(y_true_arr, y_prob_arr[:, 1]))
            per_class_roc_auc[label_names[0]] = auc_val
            per_class_roc_auc[label_names[1]] = auc_val
            roc_auc_macro: float | None = auc_val
        else:
            for name in label_names:
                per_class_roc_auc[name] = None
            roc_auc_macro = None
    else:
        valid_aucs: list[float] = []
        for idx, name in enumerate(label_names):
            binary_true = (y_true_arr == idx).astype(int)
            if len(np.unique(binary_true)) == 2:
                val = float(roc_auc_score(binary_true, y_prob_arr[:, idx]))
                per_class_roc_auc[name] = val
                valid_aucs.append(val)
            else:
                per_class_roc_auc[name] = None
        roc_auc_macro = float(np.mean(valid_aucs)) if valid_aucs else None

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(num_classes))).tolist()

    return {
        "accuracy": acc,
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "macro_f1": float(f1_macro),
        "weighted_f1": float(f1_weighted),
        "roc_auc_macro": roc_auc_macro,
        "per_class_roc_auc": per_class_roc_auc,
        "confusion_matrix": cm,
        "label_names": label_names,
    }


def plot_roc_curves(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray,
    label_names: list[str],
    output_path: str | Path,
) -> Path:
    """Plot per-class ROC curves and save to output_path."""
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    for idx, name in enumerate(label_names):
        binary_true = (y_true_arr == idx).astype(int)
        if len(np.unique(binary_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(binary_true, y_prob_arr[:, idx])
        roc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-AUC Curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confusion_matrix(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    label_names: list[str],
    output_path: str | Path,
) -> Path:
    """Plot annotated confusion matrix heatmap and save to output_path."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(len(label_names))))
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def evaluate_and_save(
    trainer: Any,
    val_dataset: Any,
    label_names: list[str],
    report_dir: str | Path,
) -> dict[str, Any]:
    """Run trainer.predict(val_dataset) and save metrics, plots, and training history."""
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_output = trainer.predict(val_dataset)
    logits = np.asarray(pred_output.predictions)
    y_true = np.asarray(pred_output.label_ids)
    y_prob = _softmax(logits)
    y_pred = np.argmax(y_prob, axis=-1)

    metrics = compute_classification_metrics(y_true, y_pred, y_prob, label_names)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    history = getattr(getattr(trainer, "state", None), "log_history", [])
    (out_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    plot_roc_curves(y_true, y_prob, label_names, out_dir / "roc_curve.png")
    plot_confusion_matrix(y_true, y_pred, label_names, out_dir / "confusion_matrix.png")
    return metrics
