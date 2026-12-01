"""Transformer-safe text cleaning, rating mapping, and pre-split deduplication."""

from __future__ import annotations

import html
import re

import pandas as pd

LABEL_MAP: dict[str, int] = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2,
}
ID_TO_LABEL: dict[int, str] = {v: k for k, v in LABEL_MAP.items()}

_BR_TAG_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Unescape HTML entities and normalize whitespace while preserving casing and negations.

    Note: HTML unescaping is strictly for text normalization; outputs must never be rendered
    as raw HTML.
    """
    if not isinstance(text, str):
        return ""
    unescaped = html.unescape(text)
    no_br = _BR_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", no_br).strip()


def map_uci_rating_to_sentiment(rating: float | int) -> int:
    """Map 1-10 UCI Drug Review rating to 0 (Negative), 1 (Neutral), 2 (Positive)."""
    value = float(rating)
    if value <= 4.0:
        return 0
    if value <= 6.0:
        return 1
    return 2


def deduplicate_df(df: pd.DataFrame, text_col: str = "clean_text") -> pd.DataFrame:
    """Drop empty/null text rows and exact duplicates on text_col before splitting."""
    out = df.copy()
    normalized = out[text_col].fillna("").astype(str).str.strip()
    out = out.loc[normalized != ""].copy()
    out = out.drop_duplicates(subset=[text_col], keep="first").reset_index(drop=True)
    return out


def preprocess_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str | None = "sentiment_label",
) -> pd.DataFrame:
    """Clean text, map string sentiment labels to integers, and deduplicate pre-split."""
    if text_col not in df.columns:
        raise ValueError(f"Missing required text column: {text_col}")

    out = df.copy()
    out["clean_text"] = out[text_col].fillna("").astype(str).map(clean_text)

    if label_col is not None and label_col in out.columns:
        series = out[label_col]
        if pd.api.types.is_numeric_dtype(series):
            out["label"] = series.astype(int)
        else:
            mapped = series.astype(str).str.strip().map(LABEL_MAP)
            if mapped.isna().any():
                unknown = sorted(set(series[mapped.isna()].astype(str).tolist()))
                raise ValueError(f"Unknown sentiment labels encountered: {unknown}")
            out["label"] = mapped.astype(int)

    return deduplicate_df(out, text_col="clean_text")
