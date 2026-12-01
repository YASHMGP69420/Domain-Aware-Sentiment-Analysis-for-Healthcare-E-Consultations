"""Checkpoint-based sentiment inference API for single-text and batch predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from healthcare_sentiment.models.biobert import get_label_maps


def _resolve_device(device: str | None = None) -> torch.device:
    """Resolve explicit device or auto-detect CUDA, MPS, or CPU."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SentimentPredictor:
    """Reusable checkpoint-based sentiment predictor for clinical text."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        max_length: int = 128,
        device: str | None = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.max_length = max_length
        self.device = _resolve_device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.checkpoint_dir),
            do_lower_case=False,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.checkpoint_dir),
            dtype=torch.float32,
        )
        self.model.eval()
        self.model.to(self.device)

        raw_id2label = getattr(self.model.config, "id2label", None)
        if raw_id2label:
            self.id2label: dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}
        else:
            self.id2label, _ = get_label_maps(int(self.model.config.num_labels))

    def predict(self, text: str) -> dict[str, Any]:
        """Predict sentiment label, confidence, and class probabilities for a single text."""
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[dict[str, Any]]:
        """Predict sentiment for a list of texts in memory-bounded batches."""
        if not texts:
            return []

        results: list[dict[str, Any]] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            encoded = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                logits = self.model(**encoded).logits
                probs_batch = torch.softmax(logits, dim=-1).cpu().tolist()

            for row_probs in probs_batch:
                label_id = max(range(len(row_probs)), key=lambda i: row_probs[i])
                label = self.id2label.get(label_id, str(label_id))
                probabilities = {
                    self.id2label.get(i, str(i)): float(prob)
                    for i, prob in enumerate(row_probs)
                }
                results.append(
                    {
                        "label": label,
                        "label_id": int(label_id),
                        "confidence": float(row_probs[label_id]),
                        "probabilities": probabilities,
                    }
                )

        return results
