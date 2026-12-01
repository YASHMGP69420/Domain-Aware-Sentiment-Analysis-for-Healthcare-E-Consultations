"""SHAP token-level explainability for BioBERT sentiment predictions."""

from __future__ import annotations

from typing import Any

import shap
from transformers import pipeline

from healthcare_sentiment.models.predict import SentimentPredictor

DEFAULT_SPECIAL_TOKENS: set[str] = {"[CLS]", "[SEP]", "[PAD]"}


def merge_wordpiece_attributions(
    tokens: list[str],
    values: list[float],
    special_tokens: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Merge WordPiece `##` subword tokens into whole words by summing additive SHAP values."""
    ignored = DEFAULT_SPECIAL_TOKENS if special_tokens is None else special_tokens
    merged: list[dict[str, Any]] = []

    for token, val in zip(tokens, values):
        tok_str = str(token)
        if tok_str in ignored or not tok_str.strip():
            continue
        if tok_str.startswith("##") and merged:
            merged[-1]["word"] += tok_str[2:]
            merged[-1]["score"] += float(val)
        else:
            merged.append({"word": tok_str, "score": float(val)})

    return merged


class SentimentExplainer:
    """Token-level SHAP PartitionExplainer wrapper for SentimentPredictor."""

    def __init__(
        self,
        predictor: SentimentPredictor,
        default_cpu_max_evals: int = 150,
        batch_size: int = 16,
    ) -> None:
        if default_cpu_max_evals <= 0:
            raise ValueError("default_cpu_max_evals must be > 0")

        self.predictor = predictor
        self.default_cpu_max_evals = default_cpu_max_evals
        self.pipe = pipeline(
            "text-classification",
            model=predictor.model,
            tokenizer=predictor.tokenizer,
            top_k=None,
            truncation=True,
            max_length=predictor.max_length,
            device=predictor.device,
            batch_size=batch_size,
        )
        self.explainer = shap.Explainer(self.pipe)

    def resolve_max_evals(self, max_evals: int | None = None) -> int:
        """Resolve effective max_evals, capping on CPU for responsive local execution."""
        if max_evals is not None and max_evals <= 0:
            raise ValueError("max_evals must be > 0")

        if self.predictor.device.type == "cpu":
            if max_evals is not None:
                return min(max_evals, self.default_cpu_max_evals)
            return self.default_cpu_max_evals

        return max_evals if max_evals is not None else 500

    def explain(self, text: str, max_evals: int | None = None) -> dict[str, Any]:
        """Generate prediction, merged word-level SHAP attributions, and HTML visualization."""
        if not text or not text.strip():
            raise ValueError("Input text must be non-empty.")

        effective_max_evals = self.resolve_max_evals(max_evals)
        pred = self.predictor.predict(text)
        shap_values = self.explainer([text], max_evals=effective_max_evals)
        exp = shap_values[0]

        raw_values = exp.values
        if getattr(raw_values, "ndim", 1) == 2:
            token_values = [float(v) for v in raw_values[:, pred["label_id"]]]
        else:
            token_values = [float(v) for v in raw_values]

        tokens = [str(t) for t in exp.data]
        special_tokens = set(
            getattr(self.predictor.tokenizer, "all_special_tokens", DEFAULT_SPECIAL_TOKENS)
        )
        word_attributions = merge_wordpiece_attributions(
            tokens,
            token_values,
            special_tokens=special_tokens,
        )
        html = shap.plots.text(exp, display=False)

        return {
            "text": text,
            "label": pred["label"],
            "label_id": pred["label_id"],
            "confidence": pred["confidence"],
            "probabilities": pred["probabilities"],
            "word_attributions": word_attributions,
            "html": html,
            "max_evals_used": effective_max_evals,
        }
