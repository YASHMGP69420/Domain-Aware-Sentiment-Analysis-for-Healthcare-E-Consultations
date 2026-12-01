"""Unit tests for deterministic stratified splits and y_train-only class weights."""

from __future__ import annotations

import json

import pandas as pd

from healthcare_sentiment.data.splits import (
    compute_balanced_class_weights,
    save_processed,
    stratified_split,
)


def test_stratified_split_is_deterministic_and_disjoint(
    balanced_split_df: pd.DataFrame,
) -> None:
    train_a, val_a = stratified_split(balanced_split_df, val_size=0.2, seed=42)
    train_b, val_b = stratified_split(balanced_split_df, val_size=0.2, seed=42)

    assert len(train_a) == 24
    assert len(val_a) == 6
    assert train_a["id"].tolist() == train_b["id"].tolist()
    assert val_a["id"].tolist() == val_b["id"].tolist()
    assert set(train_a["clean_text"]).isdisjoint(set(val_a["clean_text"]))


def test_compute_balanced_class_weights_uses_y_train_only() -> None:
    y_train = pd.Series([0, 0, 1, 2, 2, 2])
    weights = compute_balanced_class_weights(y_train)

    assert set(weights.keys()) == {0, 1, 2}
    # Total samples = 6, classes = 3 -> N / (K * n_c)
    assert abs(weights[0] - (6 / (3 * 2))) < 1e-9
    assert abs(weights[1] - (6 / (3 * 1))) < 1e-9
    assert abs(weights[2] - (6 / (3 * 3))) < 1e-9


def test_save_processed_writes_parquet_csv_weights_and_metadata(
    tmp_path,
    balanced_split_df: pd.DataFrame,
) -> None:
    train_df, val_df = stratified_split(balanced_split_df, val_size=0.2, seed=42)
    weights = compute_balanced_class_weights(train_df["label"])

    out_dir = save_processed(
        train_df=train_df,
        val_df=val_df,
        class_weights=weights,
        output_dir=tmp_path / "sample",
        dataset_name="sample",
        seed=42,
    )

    for fname in (
        "train.parquet",
        "val.parquet",
        "train.csv",
        "val.csv",
        "class_weights.json",
        "metadata.json",
    ):
        assert (out_dir / fname).exists(), f"Missing output artifact: {fname}"

    loaded_weights = json.loads((out_dir / "class_weights.json").read_text(encoding="utf-8"))
    assert set(loaded_weights.keys()) == {"0", "1", "2"}

    loaded_meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert loaded_meta["train_rows"] == len(train_df)
    assert loaded_meta["val_rows"] == len(val_df)
    assert loaded_meta["seed"] == 42
