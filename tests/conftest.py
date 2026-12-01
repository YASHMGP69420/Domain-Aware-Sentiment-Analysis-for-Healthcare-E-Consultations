"""Shared pytest fixtures for healthcare_sentiment tests."""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def synthetic_reviews_df() -> pd.DataFrame:
    """Synthetic DataFrame with HTML entities, <br /> tags, acronyms, negations, and duplicates."""
    return pd.DataFrame(
        [
            {
                "id": 1,
                "text": "I&#039;m doing great!<br />CD4 count improved &amp; IV therapy worked.",
                "sentiment_label": "Positive",
            },
            {
                "id": 2,
                "text": "I'm doing great! CD4 count improved & IV therapy worked.",
                "sentiment_label": "Positive",
            },
            {
                "id": 3,
                "text": "Patient denies chest pain, &quot;no fever&quot; or nausea.<br/>",
                "sentiment_label": "Neutral",
            },
            {
                "id": 4,
                "text": "Medication is not helping at all; severe headache persists.",
                "sentiment_label": "Negative",
            },
            {
                "id": 5,
                "text": "   ",
                "sentiment_label": "Neutral",
            },
            {
                "id": 6,
                "text": None,
                "sentiment_label": "Negative",
            },
        ]
    )


@pytest.fixture
def balanced_split_df() -> pd.DataFrame:
    """Synthetic cleaned DataFrame suitable for deterministic stratified 80/20 split tests."""
    rows = []
    for idx in range(30):
        label = idx % 3
        rows.append(
            {
                "id": idx + 1,
                "clean_text": f"Unique clinical consultation note number {idx} for class {label}",
                "label": label,
            }
        )
    return pd.DataFrame(rows)
