"""BioBERT tokenizer/model factory, label maps, and Parquet dataset tokenization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def get_label_maps(num_labels: int) -> tuple[dict[int, str], dict[str, int]]:
    """Return (id2label, label2id) mappings for binary or 3-class sentiment."""
    if num_labels == 2:
        id2label = {0: "Negative", 1: "Positive"}
    elif num_labels == 3:
        id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}
    else:
        raise ValueError(f"Unsupported num_labels={num_labels}; expected 2 or 3.")
    label2id = {label: idx for idx, label in id2label.items()}
    return id2label, label2id


def load_biobert_tokenizer(
    model_name: str = "dmis-lab/biobert-base-cased-v1.1",
    do_lower_case: bool = False,
) -> Any:
    """Load cased BioBERT WordPiece tokenizer with explicit do_lower_case=False."""
    try:
        return AutoTokenizer.from_pretrained(model_name, do_lower_case=do_lower_case)
    except ValueError:
        from transformers import BertTokenizer

        return BertTokenizer.from_pretrained(model_name, do_lower_case=do_lower_case)


def load_biobert_model(
    model_name: str = "dmis-lab/biobert-base-cased-v1.1",
    num_labels: int = 3,
    dtype: torch.dtype = torch.float32,
) -> Any:
    """Load sequence classification model with explicit label maps and float32 dtype."""
    id2label, label2id = get_label_maps(num_labels)
    try:
        return AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            dtype=dtype,
        )
    except ValueError:
        from transformers import BertForSequenceClassification

        return BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            dtype=dtype,
        )


def load_tokenized_splits(
    processed_dir: str | Path,
    dataset_name: str,
    tokenizer: Any,
    max_length: int = 128,
) -> tuple[Dataset, Dataset, list[float] | None, list[str]]:
    """Load train/val Parquet splits, class_weights.json, and metadata.json."""
    dataset_dir = Path(processed_dir) / dataset_name
    train_path = dataset_dir / "train.parquet"
    val_path = dataset_dir / "val.parquet"
    meta_path = dataset_dir / "metadata.json"
    weights_path = dataset_dir / "class_weights.json"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Missing train/val Parquet splits in {dataset_dir}. "
            "Run scripts/prepare_data.py first."
        )

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    num_labels = int(max(train_df["label"].max(), val_df["label"].max()) + 1)
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        num_labels = int(meta.get("num_labels", num_labels))

    id2label, _ = get_label_maps(num_labels)
    label_names = [id2label[i] for i in range(num_labels)]

    class_weights: list[float] | None = None
    if weights_path.exists():
        with weights_path.open("r", encoding="utf-8") as handle:
            raw_weights = json.load(handle)
        class_weights = [float(raw_weights[str(i)]) for i in range(num_labels)]

    def _tokenize(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False)
    val_ds = Dataset.from_pandas(val_df[["text", "label"]], preserve_index=False)

    train_ds = train_ds.map(_tokenize, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(_tokenize, batched=True, remove_columns=["text"])

    return train_ds, val_ds, class_weights, label_names
