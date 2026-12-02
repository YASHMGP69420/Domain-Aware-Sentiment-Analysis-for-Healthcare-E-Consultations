"""Multi-model 3-class benchmark comparison (BioBERT, Bio_ClinicalBERT, RoBERTa-base)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import auc, roc_curve
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments

from healthcare_sentiment.config import TrainConfig, set_seed
from healthcare_sentiment.models.biobert import get_label_maps, load_tokenized_splits
from healthcare_sentiment.models.evaluate import _softmax, compute_classification_metrics
from healthcare_sentiment.models.trainer import (
    WeightedTrainer,
    _compute_eval_metrics,
    detect_device_and_precision,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BENCHMARK_MODELS: dict[str, dict[str, Any]] = {
    "biobert": {
        "model_id": "dmis-lab/biobert-base-cased-v1.1",
        "display_name": "BioBERT",
        "do_lower_case": False,
    },
    "bio_clinicalbert": {
        "model_id": "emilyalsentzer/Bio_ClinicalBERT",
        "display_name": "Bio_ClinicalBERT",
        "do_lower_case": False,
    },
    "roberta_base": {
        "model_id": "FacebookAI/roberta-base",
        "display_name": "RoBERTa-base",
        "do_lower_case": None,
    },
}


def plot_overlaid_roc_curves(
    model_results: dict[str, dict[str, Any]],
    label_names: list[str],
    output_path: str | Path,
) -> Path:
    """Plot overlaid macro-average ROC-AUC curves for all benchmarked models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    mean_fpr = np.linspace(0.0, 1.0, 100)
    fig, ax = plt.subplots(figsize=(7, 5))

    for slug, res in model_results.items():
        y_true = np.asarray(res["y_true"])
        y_prob = np.asarray(res["y_prob"])
        tprs: list[np.ndarray] = []

        for idx in range(len(label_names)):
            binary_true = (y_true == idx).astype(int)
            if len(np.unique(binary_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(binary_true, y_prob[:, idx])
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)

        if not tprs:
            continue

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        macro_auc = auc(mean_fpr, mean_tpr)
        display_name = res.get("display_name", slug)
        ax.plot(mean_fpr, mean_tpr, lw=2, label=f"{display_name} (Macro AUC = {macro_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Overlaid Macro-Average ROC-AUC Curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_side_by_side_confusion_matrices(
    model_results: dict[str, dict[str, Any]],
    label_names: list[str],
    output_path: str | Path,
) -> Path:
    """Plot side-by-side 1xN confusion matrix heatmaps for all benchmarked models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    num_models = max(1, len(model_results))
    fig, axes = plt.subplots(1, num_models, figsize=(5 * num_models, 4.5))
    if num_models == 1:
        axes = [axes]

    for ax, (slug, res) in zip(axes, model_results.items(), strict=True):
        metrics = res["metrics"]
        cm = np.asarray(metrics["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=label_names,
            yticklabels=label_names,
            ax=ax,
            cbar=False,
        )
        display_name = res.get("display_name", slug)
        acc = metrics["accuracy"]
        f1 = metrics["macro_f1"]
        ax.set_title(f"{display_name}\nAcc={acc:.3f} | F1={f1:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run_benchmark(
    dataset_name: str,
    config: TrainConfig,
    models: list[str] | None = None,
    fast_dev: bool = False,
    epochs: int | None = None,
) -> dict[str, Any]:
    """Run side-by-side 3-class benchmark on identical splits and export comparative artifacts."""
    selected_models = models or list(BENCHMARK_MODELS.keys())
    for slug in selected_models:
        if slug not in BENCHMARK_MODELS:
            raise ValueError(
                f"Unknown benchmark model '{slug}'. Valid options: {list(BENCHMARK_MODELS.keys())}"
            )

    reports_dir = Path(config.reports_dir) / f"{dataset_name}_benchmark"
    reports_dir.mkdir(parents=True, exist_ok=True)

    _, fp16, bf16 = detect_device_and_precision()
    model_results: dict[str, dict[str, Any]] = {}
    label_names: list[str] = []

    for slug in selected_models:
        spec = BENCHMARK_MODELS[slug]
        model_id = spec["model_id"]
        do_lower = spec["do_lower_case"]

        run_cfg = replace(
            config,
            model_name=model_id,
            do_lower_case=bool(do_lower) if do_lower is not None else False,
        )
        set_seed(run_cfg.seed)

        if do_lower is not None:
            try:
                tok = AutoTokenizer.from_pretrained(model_id, do_lower_case=do_lower)
            except ValueError:
                from transformers import BertTokenizer

                tok = BertTokenizer.from_pretrained(model_id, do_lower_case=do_lower)
        else:
            tok = AutoTokenizer.from_pretrained(model_id)

        train_ds, val_ds, class_weights, label_names = load_tokenized_splits(
            run_cfg.processed_dir, dataset_name, tok, max_length=run_cfg.max_length
        )

        max_steps = -1
        if fast_dev:
            train_ds = train_ds.select(range(min(32, len(train_ds))))
            val_ds = val_ds.select(range(min(16, len(val_ds))))
            max_steps = 2

        id2label, label2id = get_label_maps(len(label_names))
        try:
            mdl = AutoModelForSequenceClassification.from_pretrained(
                model_id,
                num_labels=len(label_names),
                id2label=id2label,
                label2id=label2id,
                dtype=torch.float32,
            )
        except ValueError:
            from transformers import BertForSequenceClassification

            mdl = BertForSequenceClassification.from_pretrained(
                model_id,
                num_labels=len(label_names),
                id2label=id2label,
                label2id=label2id,
                dtype=torch.float32,
            )

        model_out_dir = Path(run_cfg.output_dir) / f"{dataset_name}_{slug}"
        model_out_dir.mkdir(parents=True, exist_ok=True)

        num_epochs = float(epochs if epochs is not None else run_cfg.epochs)
        training_args = TrainingArguments(
            output_dir=str(model_out_dir),
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model=run_cfg.metric_for_best_model,
            greater_is_better=True,
            learning_rate=run_cfg.learning_rate,
            per_device_train_batch_size=run_cfg.batch_size,
            per_device_eval_batch_size=run_cfg.batch_size,
            num_train_epochs=num_epochs,
            max_steps=max_steps,
            weight_decay=run_cfg.weight_decay,
            optim="adamw_torch",
            fp16=fp16,
            bf16=bf16,
            save_total_limit=1,
            report_to="none",
            seed=run_cfg.seed,
        )

        trainer = WeightedTrainer(
            model=mdl,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tok,
            compute_metrics=_compute_eval_metrics,
            class_weights=class_weights,
        )
        trainer.train()
        trainer.save_model(str(model_out_dir))

        pred_output = trainer.predict(val_ds)
        logits = pred_output.predictions
        y_prob = _softmax(logits)
        y_pred = np.argmax(logits, axis=-1)
        y_true = np.asarray(val_ds["label"])

        metrics = compute_classification_metrics(y_true, y_pred, y_prob, label_names)
        model_results[slug] = {
            "model_id": model_id,
            "display_name": spec["display_name"],
            "y_true": y_true,
            "y_prob": y_prob,
            "metrics": metrics,
            "checkpoint_dir": str(model_out_dir),
        }

    metrics_payload = {
        "dataset": dataset_name,
        "models": {
            slug: {
                "model_id": res["model_id"],
                "display_name": res["display_name"],
                "checkpoint_dir": res["checkpoint_dir"],
                **res["metrics"],
            }
            for slug, res in model_results.items()
        },
    }
    metrics_path = reports_dir / "benchmark_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)

    roc_path = plot_overlaid_roc_curves(
        model_results, label_names, reports_dir / "overlaid_roc_auc.png"
    )
    cm_path = plot_side_by_side_confusion_matrices(
        model_results, label_names, reports_dir / "confusion_matrices.png"
    )

    return {
        "metrics_path": str(metrics_path),
        "roc_path": str(roc_path),
        "cm_path": str(cm_path),
        "models": metrics_payload["models"],
    }
