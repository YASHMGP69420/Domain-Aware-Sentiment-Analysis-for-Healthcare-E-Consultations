"""Data ingestion, preprocessing, and deterministic splitting utilities."""

from healthcare_sentiment.data.loaders import (
    load_cleveland_clinic,
    load_sample_consultations,
    load_uci_drug_review,
)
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
    "load_cleveland_clinic",
    "load_sample_consultations",
    "load_uci_drug_review",
    "map_uci_rating_to_sentiment",
    "preprocess_dataframe",
    "save_processed",
    "stratified_split",
]
