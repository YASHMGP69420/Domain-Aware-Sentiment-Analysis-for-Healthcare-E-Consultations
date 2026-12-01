"""Unit tests for transformer-safe text preprocessing and pre-split deduplication."""

from __future__ import annotations

import pandas as pd

from healthcare_sentiment.data.preprocessing import (
    LABEL_MAP,
    clean_text,
    deduplicate_df,
    map_uci_rating_to_sentiment,
    preprocess_dataframe,
)


def test_clean_text_unescapes_html_and_strips_br_tags() -> None:
    raw = "It&#039;s &quot;effective&quot; &amp; safe.<br />No side effects.<br/>"
    cleaned = clean_text(raw)
    assert cleaned == "It's \"effective\" & safe. No side effects."


def test_clean_text_preserves_medical_casing_and_negations() -> None:
    raw = "Patient denies chest pain; CD4 count and IV 500 mg dose not changed."
    cleaned = clean_text(raw)
    assert "CD4" in cleaned
    assert "IV" in cleaned
    assert "mg" in cleaned
    assert "denies" in cleaned
    assert "not" in cleaned


def test_clean_text_handles_non_string_gracefully() -> None:
    assert clean_text(None) == ""  # type: ignore[arg-type]
    assert clean_text(123) == ""  # type: ignore[arg-type]


def test_map_uci_rating_to_sentiment() -> None:
    assert LABEL_MAP == {"Negative": 0, "Neutral": 1, "Positive": 2}
    for rating in (1, 2, 3, 4):
        assert map_uci_rating_to_sentiment(rating) == 0
    for rating in (5, 6):
        assert map_uci_rating_to_sentiment(rating) == 1
    for rating in (7, 8, 9, 10):
        assert map_uci_rating_to_sentiment(rating) == 2


def test_preprocess_dataframe_deduplicates_and_drops_empty(
    synthetic_reviews_df: pd.DataFrame,
) -> None:
    processed = preprocess_dataframe(
        synthetic_reviews_df,
        text_col="text",
        label_col="sentiment_label",
    )
    # Row 1 and Row 2 normalize to the exact same clean_text; rows 5 and 6 are empty/null
    assert len(processed) == 3
    assert processed["clean_text"].is_unique
    assert set(processed["label"].tolist()) == {0, 1, 2}


def test_deduplicate_df_drops_exact_duplicates() -> None:
    df = pd.DataFrame({"clean_text": ["same text", "same text", "other text", ""]})
    deduped = deduplicate_df(df, text_col="clean_text")
    assert len(deduped) == 2
    assert deduped["clean_text"].tolist() == ["same text", "other text"]
