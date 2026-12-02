"""SHAP token-level explainability for BioBERT sentiment predictions."""

from __future__ import annotations

import html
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
    """Merge WordPiece `##` and `shap.maskers.Text` decoded subwords into whole words."""
    ignored = DEFAULT_SPECIAL_TOKENS if special_tokens is None else special_tokens
    merged: list[dict[str, Any]] = []
    has_whitespace_boundaries = any(
        str(t).strip() and str(t)[-1].isspace()
        for t in tokens
        if str(t) not in ignored
    )
    prev_had_trailing_space = True

    for token, val in zip(tokens, values):
        tok_str = str(token)
        if tok_str in ignored or not tok_str.strip():
            if merged and tok_str not in ignored:
                prev_had_trailing_space = True
            continue

        has_trailing_space = tok_str[-1].isspace()
        clean = tok_str.strip()
        is_wordpiece_cont = clean.startswith("##")
        piece = clean[2:] if is_wordpiece_cont else clean

        if merged and (
            is_wordpiece_cont
            or (has_whitespace_boundaries and not prev_had_trailing_space)
        ):
            merged[-1]["word"] += piece
            merged[-1]["score"] += float(val)
        else:
            merged.append({"word": piece, "score": float(val)})

        prev_had_trailing_space = has_trailing_space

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
        html_plot = shap.plots.text(exp, display=False)

        return {
            "text": text,
            "label": pred["label"],
            "label_id": pred["label_id"],
            "confidence": pred["confidence"],
            "probabilities": pred["probabilities"],
            "word_attributions": word_attributions,
            "html": html_plot,
            "max_evals_used": effective_max_evals,
        }


def _is_meaningful_word(word: str) -> bool:
    return any(ch.isalnum() for ch in word)


def _meaningful_threshold(
    word_attributions: list[dict[str, Any]],
    min_abs_score: float,
) -> float:
    """Compute a noise-filtering threshold so near-zero/neutral tokens stay unhighlighted."""
    scores = [
        abs(float(item.get("score", 0.0)))
        for item in word_attributions
        if _is_meaningful_word(str(item.get("word", "")))
    ]
    if not scores:
        return min_abs_score
    return max(min_abs_score, 0.08 * max(scores))


def _format_word_list(words: list[str], conjunction: str = "and") -> str:
    quoted = [f"'{w}'" for w in words]
    if len(quoted) == 1:
        return quoted[0]
    if len(quoted) == 2:
        return f"{quoted[0]} {conjunction} {quoted[1]}"
    return f"{', '.join(quoted[:-1])}, {conjunction} {quoted[-1]}"


def get_top_word_attributions(
    word_attributions: list[dict[str, Any]],
    max_words: int = 8,
    min_abs_score: float = 0.01,
) -> list[dict[str, Any]]:
    """Filter out punctuation and near-zero noise, returning top contributing words."""
    if max_words <= 0:
        return []
    threshold = _meaningful_threshold(word_attributions, min_abs_score)
    filtered = [
        {"word": str(item.get("word", "")), "score": float(item.get("score", 0.0))}
        for item in word_attributions
        if _is_meaningful_word(str(item.get("word", "")))
        and abs(float(item.get("score", 0.0))) >= threshold
    ]
    filtered.sort(key=lambda item: abs(item["score"]), reverse=True)
    return filtered[:max_words]


_DEFAULT_SUMMARY_TEMPLATES: dict[str, str] = {
    "no_dominant": (
        "Why this was rated {label}: no single word dominated; "
        "the prediction reflects the overall phrasing."
    ),
    "both": "Why this was rated {label}: driven by {supporting} (partially offset by {opposing}).",
    "supporting_only": "Why this was rated {label}: driven by {supporting}.",
    "opposing_only": (
        "Why this was rated {label}: overall phrasing leaned {label} "
        "despite {opposing} pushing against it."
    ),
}

_DEFAULT_LEGEND_LABELS: dict[str, str] = {
    "supports": "Supports {label}",
    "opposes": "Opposes {label}",
    "neutral": "Neutral / low impact",
    "no_tokens": "No tokens available.",
}


def summarize_word_attributions(
    word_attributions: list[dict[str, Any]],
    label: str,
    top_k: int = 3,
    min_abs_score: float = 0.01,
    templates: dict[str, str] | None = None,
    conjunction: str = "and",
) -> str:
    """Build a 1-line plain-language takeaway explaining why the text received its label."""
    active_templates = {**_DEFAULT_SUMMARY_TEMPLATES, **(templates or {})}
    threshold = _meaningful_threshold(word_attributions, min_abs_score)
    meaningful = [
        {"word": str(item.get("word", "")), "score": float(item.get("score", 0.0))}
        for item in word_attributions
        if _is_meaningful_word(str(item.get("word", "")))
        and abs(float(item.get("score", 0.0))) >= threshold
    ]
    if not meaningful:
        return active_templates["no_dominant"].format(label=label)

    supporting = sorted(
        (item for item in meaningful if item["score"] > 0),
        key=lambda item: item["score"],
        reverse=True,
    )[:top_k]
    opposing = sorted(
        (item for item in meaningful if item["score"] < 0),
        key=lambda item: abs(item["score"]),
        reverse=True,
    )[:2]

    if supporting and opposing:
        sup_text = _format_word_list([item["word"] for item in supporting], conjunction=conjunction)
        opp_text = _format_word_list([item["word"] for item in opposing], conjunction=conjunction)
        return active_templates["both"].format(
            label=label, supporting=sup_text, opposing=opp_text
        )
    if supporting:
        sup_text = _format_word_list([item["word"] for item in supporting], conjunction=conjunction)
        return active_templates["supporting_only"].format(label=label, supporting=sup_text)
    opp_text = _format_word_list([item["word"] for item in opposing], conjunction=conjunction)
    return active_templates["opposing_only"].format(label=label, opposing=opp_text)


def render_highlighted_words_html(
    word_attributions: list[dict[str, Any]],
    label: str,
    min_abs_score: float = 0.01,
    legend_labels: dict[str, str] | None = None,
) -> str:
    """Render XSS-safe inline whole-word highlights with a concise Supports/Opposes legend."""
    active_legend = {**_DEFAULT_LEGEND_LABELS, **(legend_labels or {})}
    raw_label = str(label)
    supports_text = html.escape(active_legend["supports"].format(label=raw_label), quote=True)
    opposes_text = html.escape(active_legend["opposes"].format(label=raw_label), quote=True)
    neutral_text = html.escape(active_legend["neutral"], quote=True)
    no_tokens_text = html.escape(active_legend["no_tokens"], quote=True)
    threshold = _meaningful_threshold(word_attributions, min_abs_score)
    max_abs = max(
        (
            abs(float(item.get("score", 0.0)))
            for item in word_attributions
            if _is_meaningful_word(str(item.get("word", "")))
        ),
        default=0.0,
    )

    token_spans: list[str] = []
    for item in word_attributions:
        raw_word = str(item.get("word", ""))
        score = float(item.get("score", 0.0))
        safe_word = html.escape(raw_word, quote=True)
        safe_title = html.escape(f"score: {score:+.3f}", quote=True)

        if not _is_meaningful_word(raw_word) or abs(score) < threshold or max_abs <= 0.0:
            token_spans.append(
                f'<span class="shap-token-neutral" title="{safe_title}">{safe_word}</span>'
            )
            continue

        intensity = min(1.0, abs(score) / max_abs)
        alpha = 0.16 + 0.34 * intensity
        if score > 0:
            style = (
                f"background-color: rgba(20, 184, 166, {alpha:.2f}); "
                "border: 1px solid rgba(20, 184, 166, 0.55); "
                "color: #CCFBF1; padding: 2px 6px; border-radius: 4px; "
                "display: inline-block; margin: 2px 3px 2px 0; font-weight: 500;"
            )
        else:
            style = (
                f"background-color: rgba(239, 68, 68, {alpha:.2f}); "
                "border: 1px solid rgba(239, 68, 68, 0.55); "
                "color: #FEE2E2; padding: 2px 6px; border-radius: 4px; "
                "display: inline-block; margin: 2px 3px 2px 0; font-weight: 500;"
            )
        token_spans.append(f'<span style="{style}" title="{safe_title}">{safe_word}</span>')

    legend_html = (
        '<div class="shap-legend">'
        '<span class="shap-legend-item">'
        '<span class="shap-legend-swatch" style="background-color: #14B8A6;"></span>'
        f"{supports_text}"
        "</span>"
        '<span class="shap-legend-item">'
        '<span class="shap-legend-swatch" style="background-color: #EF4444;"></span>'
        f"{opposes_text}"
        "</span>"
        '<span class="shap-legend-item">'
        '<span class="shap-legend-swatch" style="background-color: #475569;"></span>'
        f"{neutral_text}"
        "</span>"
        "</div>"
    )
    tokens_html = " ".join(token_spans) if token_spans else f"<span>{no_tokens_text}</span>"
    return (
        f'<div class="shap-highlight-box">{legend_html}'
        f'<div class="shap-tokens">{tokens_html}</div></div>'
    )
