"""Unit tests for the offline multilingual sample_consultations.csv dataset."""

from __future__ import annotations

import re

from healthcare_sentiment.data.loaders import SAMPLE_COLUMNS, load_sample_consultations

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_ODIA_RE = re.compile(r"[\u0B00-\u0B7F]")


def test_sample_dataset_schema_and_row_count() -> None:
    df = load_sample_consultations("data/sample/sample_consultations.csv")
    assert 36 <= len(df) <= 45
    assert tuple(df.columns) == SAMPLE_COLUMNS
    assert df["text"].notna().all()
    assert df["text"].is_unique


def test_sample_dataset_languages_scripts_and_labels() -> None:
    df = load_sample_consultations("data/sample/sample_consultations.csv")

    assert set(df["language"].unique()) == {"en", "hi", "or"}
    assert set(df["sentiment_label"].unique()) == {"Negative", "Neutral", "Positive"}
    assert set(df["urgency_label"].unique()) == {"Critical", "Non-Critical"}

    hi_texts = df.loc[df["language"] == "hi", "text"]
    or_texts = df.loc[df["language"] == "or", "text"]
    assert all(_DEVANAGARI_RE.search(t) for t in hi_texts)
    assert all(_ODIA_RE.search(t) for t in or_texts)
