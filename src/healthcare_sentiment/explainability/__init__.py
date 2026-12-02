"""Explainability package for token-level SHAP attributions."""

from healthcare_sentiment.explainability.shap_explainer import (
    SentimentExplainer,
    get_top_word_attributions,
    merge_wordpiece_attributions,
    render_highlighted_words_html,
    summarize_word_attributions,
)

__all__ = [
    "SentimentExplainer",
    "get_top_word_attributions",
    "merge_wordpiece_attributions",
    "render_highlighted_words_html",
    "summarize_word_attributions",
]
