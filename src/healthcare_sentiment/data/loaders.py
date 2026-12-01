"""Dataset loaders for offline sample consultations and remote clinical corpora."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SAMPLE_COLUMNS: tuple[str, ...] = (
    "id",
    "text",
    "language",
    "sentiment_label",
    "urgency_label",
    "condition",
    "notes",
)


def load_sample_consultations(
    path: str | Path = "data/sample/sample_consultations.csv",
) -> pd.DataFrame:
    """Load the offline EN/HI/OR sample e-consultations CSV with UTF-8 encoding."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Sample dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    missing = [col for col in SAMPLE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Sample dataset missing required columns: {missing}")

    lang_counts = df["language"].value_counts().to_dict()
    sent_counts = df["sentiment_label"].value_counts().to_dict()
    logger.info(
        "Loaded sample consultations: rows=%d columns=%s languages=%s sentiments=%s",
        len(df),
        list(df.columns),
        lang_counts,
        sent_counts,
    )
    return df
