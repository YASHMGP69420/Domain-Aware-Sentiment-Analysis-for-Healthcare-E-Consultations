"""Data ingestion, preprocessing, and deterministic splitting utilities."""

from healthcare_sentiment.data.loaders import load_sample_consultations
from healthcare_sentiment.data.preprocessing import (
    ID_TO_LABEL,
    LABEL_MAP,
    clean_text,
    deduplicate_df,
    map_uci_rating_to_sentiment,
    preprocess_dataframe,
)
from healthcare_sentiment.data.splits import (
    compute_balanced_class_weights,
    save_processed,
    stratified_split,
)

__all__ = [
    "ID_TO_LABEL",
    "LABEL_MAP",
    "clean_text",
    "compute_balanced_class_weights",
    "deduplicate_df",
    "load_sample_consultations",
    "map_uci_rating_to_sentiment",
    "preprocess_dataframe",
    "save_processed",
    "stratified_split",
]
