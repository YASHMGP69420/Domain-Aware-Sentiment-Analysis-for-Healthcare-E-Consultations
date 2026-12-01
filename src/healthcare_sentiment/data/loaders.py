"""Dataset loaders for offline sample consultations and remote clinical corpora."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from healthcare_sentiment.config import DataConfig
from healthcare_sentiment.data.preprocessing import (
    map_uci_rating_to_sentiment,
    preprocess_dataframe,
)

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

TEXT_COLUMN_ALIASES: tuple[str, ...] = (
    "text",
    "clean_text",
    "review",
    "feedback",
    "comment",
    "comments",
    "patient_feedback",
)

LABEL_COLUMN_ALIASES: tuple[str, ...] = (
    "label",
    "sentiment_label",
    "sentiment",
    "rating",
    "score",
    "polarity",
)


def _read_tabular_file(path: Path) -> pd.DataFrame:
    """Read CSV, TSV, or Parquet file with explicit UTF-8 encoding for text formats."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t", encoding="utf-8")
    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8")
    raise ValueError(f"Unsupported dataset file extension '{suffix}' for {path}")


def _resolve_text_and_label_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Resolve text and label/rating column names from common clinical dataset aliases."""
    lower_to_actual = {col.lower().strip(): col for col in df.columns}

    text_col = next(
        (lower_to_actual[alias] for alias in TEXT_COLUMN_ALIASES if alias in lower_to_actual),
        None,
    )
    label_col = next(
        (lower_to_actual[alias] for alias in LABEL_COLUMN_ALIASES if alias in lower_to_actual),
        None,
    )

    if text_col is None or label_col is None:
        raise ValueError(
            "Unable to resolve required text/label columns from schema "
            f"{list(df.columns)} (text_col={text_col}, label_col={label_col})"
        )
    return text_col, label_col


def _normalize_binary_labels(series: pd.Series) -> pd.Series:
    """Normalize binary sentiment labels (0=Negative, 1=Positive) with strict validation."""
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.isna().any():
            raise ValueError("Numeric binary label column contains NaN/non-numeric values.")
        unique_vals = set(numeric.unique().tolist())
        if unique_vals.issubset({0, 1}):
            return numeric.astype(int)
        if unique_vals.issubset({1, 2, 3, 4, 5}):
            return (numeric >= 4).astype(int)
        if numeric.min() >= 1 and numeric.max() <= 10:
            return (numeric >= 7).astype(int)
        raise ValueError(f"Unsupported numeric binary label values: {sorted(unique_vals)}")

    binary_map = {
        "negative": 0,
        "neg": 0,
        "0": 0,
        "false": 0,
        "dissatisfied": 0,
        "positive": 1,
        "pos": 1,
        "1": 1,
        "true": 1,
        "satisfied": 1,
    }
    normalized = series.astype(str).str.strip().str.lower()
    mapped = normalized.map(binary_map)
    if mapped.isna().any():
        unknown = sorted(set(series[mapped.isna()].astype(str).tolist()))
        raise ValueError(f"Unknown binary sentiment labels encountered: {unknown}")
    return mapped.astype(int)


def _find_local_uci_files(raw_dir: Path) -> list[Path]:
    """Locate cached UCI Drug Review TSV/CSV/Parquet files in raw_dir."""
    candidates = [
        raw_dir / "drugsComTrain_raw.tsv",
        raw_dir / "drugsComTest_raw.tsv",
        raw_dir / "uci_drug_review.parquet",
        raw_dir / "uci_drug_review.csv",
        raw_dir / "uci_drug_review.tsv",
    ]
    return [path for path in candidates if path.exists()]


def _download_kaggle_tabular(slug: str) -> pd.DataFrame:
    """Download a Kaggle dataset via kagglehub and load all CSV/TSV/Parquet files."""
    import kagglehub

    dataset_dir = Path(kagglehub.dataset_download(slug))
    files = sorted(
        p
        for p in dataset_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".tsv", ".csv", ".parquet"}
    )
    if not files:
        raise FileNotFoundError(f"No CSV/TSV/Parquet files found in Kaggle dataset {slug}")
    frames = [_read_tabular_file(file_path) for file_path in files]
    return pd.concat(frames, ignore_index=True)


def _download_hf_uci_drug_review() -> pd.DataFrame:
    """Fallback loader for UCI Drug Review via HuggingFace datasets."""
    from datasets import load_dataset

    ds = load_dataset("Reboot/uci-drug-review")
    frames = [ds[split].to_pandas() for split in ds.keys()]
    return pd.concat(frames, ignore_index=True)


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


def load_uci_drug_review(
    cfg: DataConfig | None = None,
    *,
    full: bool = False,
    offline: bool = False,
    local_path: str | Path | None = None,
    raw_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load UCI Drug Review (3-class: 1-4 Neg, 5-6 Neu, 7-10 Pos) with 24K stratified default."""
    config = cfg or DataConfig()
    is_sample_fallback = False

    if raw_df is not None:
        df = raw_df.copy()
    elif local_path is not None:
        df = _read_tabular_file(Path(local_path))
    else:
        local_files = _find_local_uci_files(Path(config.raw_dir))
        if local_files:
            df = pd.concat([_read_tabular_file(p) for p in local_files], ignore_index=True)
        elif offline:
            logger.warning(
                "Offline mode enabled and no local UCI Drug Review files found in %s; "
                "falling back to sample consultations.",
                config.raw_dir,
            )
            df = load_sample_consultations(config.sample_path)
            is_sample_fallback = True
        else:
            try:
                df = _download_kaggle_tabular(config.uci_kaggle_slug)
            except Exception as kaggle_exc:
                logger.warning(
                    "KaggleHub download failed for uci_drug_review (%s); trying HuggingFace.",
                    type(kaggle_exc).__name__,
                )
                try:
                    df = _download_hf_uci_drug_review()
                except Exception as hf_exc:
                    logger.warning(
                        "HuggingFace download failed for uci_drug_review (%s); "
                        "falling back to sample consultations.",
                        type(hf_exc).__name__,
                    )
                    df = load_sample_consultations(config.sample_path)
                    is_sample_fallback = True

    text_col, label_col = _resolve_text_and_label_columns(df)

    if not is_sample_fallback and label_col.lower() == "rating":
        ratings = pd.to_numeric(df[label_col], errors="coerce")
        if ratings.isna().any() or (ratings < 1).any() or (ratings > 10).any():
            raise ValueError("UCI Drug Review 'rating' values must be numeric within [1, 10].")
        df = df.copy()
        df["label"] = ratings.map(map_uci_rating_to_sentiment).astype(int)
        effective_label_col = "label"
    else:
        effective_label_col = label_col

    if text_col != "text":
        df = df.copy()
        df["text"] = df[text_col]

    clean_df = preprocess_dataframe(df, text_col="text", label_col=effective_label_col)

    if not full and len(clean_df) > config.uci_subset_size:
        subset_df, _ = train_test_split(
            clean_df,
            train_size=config.uci_subset_size,
            stratify=clean_df["label"],
            random_state=config.seed,
        )
        clean_df = subset_df.reset_index(drop=True)

    logger.info(
        "Prepared uci_drug_review: rows=%d full=%s class_counts=%s",
        len(clean_df),
        full,
        clean_df["label"].value_counts().sort_index().to_dict(),
    )
    return clean_df


def load_cleveland_clinic(
    cfg: DataConfig | None = None,
    *,
    offline: bool = False,
    local_path: str | Path | None = None,
    raw_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load Cleveland Clinic binary feedback (0=Negative, 1=Positive) with offline fallback."""
    config = cfg or DataConfig()
    is_sample_fallback = False

    if raw_df is not None:
        df = raw_df.copy()
    elif local_path is not None:
        df = _read_tabular_file(Path(local_path))
    else:
        local_candidates = [
            Path(config.raw_dir) / "cleveland_clinic.parquet",
            Path(config.raw_dir) / "cleveland_clinic.csv",
            Path(config.raw_dir) / "cleveland_clinic.tsv",
        ]
        existing_local = next((p for p in local_candidates if p.exists()), None)
        if existing_local is not None:
            df = _read_tabular_file(existing_local)
        elif not offline and config.cleveland_kaggle_slug:
            try:
                df = _download_kaggle_tabular(config.cleveland_kaggle_slug)
            except Exception as exc:
                logger.warning(
                    "KaggleHub download failed for cleveland_clinic (%s); "
                    "falling back to binary sample consultations.",
                    type(exc).__name__,
                )
                df = load_sample_consultations(config.sample_path)
                is_sample_fallback = True
        else:
            logger.warning(
                "No local Cleveland Clinic file or Kaggle slug available (offline=%s); "
                "falling back to binary sample consultations.",
                offline,
            )
            df = load_sample_consultations(config.sample_path)
            is_sample_fallback = True

    text_col, label_col = _resolve_text_and_label_columns(df)
    work_df = df.copy()
    if text_col != "text":
        work_df["text"] = work_df[text_col]

    if is_sample_fallback or (
        not pd.api.types.is_numeric_dtype(work_df[label_col])
        and work_df[label_col].astype(str).str.strip().str.lower().eq("neutral").any()
    ):
        work_df = work_df.loc[
            work_df[label_col].astype(str).str.strip().str.lower() != "neutral"
        ].copy()

    work_df["label"] = _normalize_binary_labels(work_df[label_col])
    clean_df = preprocess_dataframe(work_df, text_col="text", label_col="label")

    logger.info(
        "Prepared cleveland_clinic: rows=%d class_counts=%s",
        len(clean_df),
        clean_df["label"].value_counts().sort_index().to_dict(),
    )
    return clean_df
