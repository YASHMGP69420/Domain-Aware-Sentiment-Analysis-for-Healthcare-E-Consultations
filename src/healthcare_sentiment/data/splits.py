"""Deterministic stratified splitting, y_train-only class weights, and artifact export."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

logger = logging.getLogger(__name__)


def stratified_split(
    df: pd.DataFrame,
    label_col: str = "label",
    val_size: float = 0.2,
    seed: int = 42,
    text_col: str = "clean_text",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform deterministic stratified train/val split and assert zero text overlap."""
    if label_col not in df.columns:
        raise ValueError(f"Missing label column for stratification: {label_col}")
    if text_col not in df.columns:
        raise ValueError(f"Missing text column for overlap check: {text_col}")

    train_df, val_df = train_test_split(
        df,
        test_size=val_size,
        stratify=df[label_col],
        random_state=seed,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    train_texts = set(train_df[text_col].astype(str))
    val_texts = set(val_df[text_col].astype(str))
    if not train_texts.isdisjoint(val_texts):
        overlap_count = len(train_texts & val_texts)
        raise AssertionError(
            f"Data leakage detected: {overlap_count} overlapping texts between train and val"
        )

    logger.info(
        "Stratified split complete: train_rows=%d val_rows=%d seed=%d",
        len(train_df),
        len(val_df),
        seed,
    )
    return train_df, val_df


def compute_balanced_class_weights(y_train: pd.Series | np.ndarray) -> dict[int, float]:
    """Compute balanced class weights strictly from y_train labels."""
    y_arr = np.asarray(y_train, dtype=int)
    if y_arr.size == 0:
        raise ValueError("Cannot compute class weights on empty y_train")
    classes = np.sort(np.unique(y_arr))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def save_processed(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    class_weights: dict[int, float],
    output_dir: str | Path,
    dataset_name: str = "sample",
    seed: int = 42,
) -> Path:
    """Persist train/val Parquet & CSV splits, class_weights.json, and metadata.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_parquet(out_dir / "train.parquet", index=False)
    val_df.to_parquet(out_dir / "val.parquet", index=False)
    train_df.to_csv(out_dir / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(out_dir / "val.csv", index=False, encoding="utf-8")

    weights_payload = {str(k): v for k, v in sorted(class_weights.items())}
    with (out_dir / "class_weights.json").open("w", encoding="utf-8") as handle:
        json.dump(weights_payload, handle, indent=2)

    train_counts = {
        str(k): int(v) for k, v in train_df["label"].value_counts().sort_index().items()
    }
    val_counts = {
        str(k): int(v) for k, v in val_df["label"].value_counts().sort_index().items()
    }
    metadata = {
        "dataset": dataset_name,
        "seed": seed,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "columns": list(train_df.columns),
        "train_class_counts": train_counts,
        "val_class_counts": val_counts,
    }
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    logger.info(
        "Saved processed splits to %s: train_rows=%d val_rows=%d",
        out_dir,
        len(train_df),
        len(val_df),
    )
    return out_dir
