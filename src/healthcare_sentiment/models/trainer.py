"""WeightedTrainer, device/precision detection, and BioBERT fine-tuning loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from transformers import Trainer, TrainingArguments

from healthcare_sentiment.config import TrainConfig, set_seed
from healthcare_sentiment.models.biobert import (
    load_biobert_model,
    load_biobert_tokenizer,
    load_tokenized_splits,
)


def detect_device_and_precision() -> tuple[str, bool, bool]:
    """Detect compute device and safe mixed-precision flags (device, fp16, bf16)."""
    if torch.cuda.is_available():
        bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        return "cuda", (not bf16_supported), bf16_supported
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", False, False
    return "cpu", False, False


class WeightedTrainer(Trainer):
    """HuggingFace Trainer with optional class-weighted CrossEntropyLoss."""

    def __init__(self, *args: Any, class_weights: list[float] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs.get("labels")
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.get("logits")

        if self.class_weights is not None and labels is not None:
            weight_tensor = torch.tensor(
                self.class_weights, dtype=logits.dtype, device=logits.device
            )
            loss_fct = nn.CrossEntropyLoss(weight=weight_tensor)
        else:
            loss_fct = nn.CrossEntropyLoss()

        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def _compute_eval_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    """Compute accuracy and macro_f1 for Trainer checkpoint selection."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def train_biobert(
    dataset_name: str,
    config: TrainConfig,
    *,
    fast_dev: bool = False,
    max_steps: int = -1,
    epochs: int | None = None,
    unweighted: bool = False,
    tokenizer: Any | None = None,
    model: Any | None = None,
) -> tuple[WeightedTrainer, Any, Any, list[str]]:
    """Fine-tune BioBERT on processed splits and save best checkpoint by macro_f1."""
    set_seed(config.seed)
    tok = tokenizer or load_biobert_tokenizer(
        config.model_name, do_lower_case=config.do_lower_case
    )
    train_ds, val_ds, class_weights, label_names = load_tokenized_splits(
        config.processed_dir, dataset_name, tok, max_length=config.max_length
    )

    if fast_dev:
        train_ds = train_ds.select(range(min(32, len(train_ds))))
        val_ds = val_ds.select(range(min(16, len(val_ds))))
        if max_steps <= 0:
            max_steps = 2

    mdl = model or load_biobert_model(
        config.model_name, num_labels=len(label_names), dtype=torch.float32
    )
    _, fp16, bf16 = detect_device_and_precision()

    model_out_dir = Path(config.output_dir) / f"{dataset_name}_biobert"
    model_out_dir.mkdir(parents=True, exist_ok=True)

    num_epochs = float(epochs if epochs is not None else config.epochs)
    training_args = TrainingArguments(
        output_dir=str(model_out_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=True,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        weight_decay=config.weight_decay,
        optim="adamw_torch",
        fp16=fp16,
        bf16=bf16,
        save_total_limit=2,
        logging_steps=10,
        report_to="none",
        seed=config.seed,
    )

    active_weights = None if unweighted else class_weights
    trainer = WeightedTrainer(
        model=mdl,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        compute_metrics=_compute_eval_metrics,
        class_weights=active_weights,
    )

    train_result = trainer.train()
    trainer.save_model(str(model_out_dir))
    tok.save_pretrained(str(model_out_dir))
    return trainer, train_result, val_ds, label_names
