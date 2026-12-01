"""Offline unit tests for BioBERT factory, WeightedTrainer, and TrainConfig."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from healthcare_sentiment.config import TrainConfig, load_train_config
from healthcare_sentiment.models.biobert import get_label_maps, load_tokenized_splits
from healthcare_sentiment.models.trainer import (
    WeightedTrainer,
    detect_device_and_precision,
    train_biobert,
)


def _create_dummy_tokenizer_and_model(tmp_path: Path, num_labels: int = 3):
    vocab_tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "patient",
        "medication",
        "worked",
        "well",
        "pain",
        "severe",
        "okay",
    ]
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=False)

    id2label, label2id = get_label_maps(num_labels)
    cfg = BertConfig(
        vocab_size=len(vocab_tokens),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model = BertForSequenceClassification(cfg)
    return tokenizer, model


def _create_dummy_processed_dataset(processed_dir: Path, name: str = "dummy", num_labels: int = 3):
    ds_dir = processed_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    texts = [
        "patient medication worked well",
        "pain severe",
        "okay",
        "patient medication worked well",
        "pain severe",
        "okay",
    ]
    labels = [i % num_labels for i in range(len(texts))]
    df = pd.DataFrame({"text": texts, "label": labels})
    df.to_parquet(ds_dir / "train.parquet", index=False)
    df.to_parquet(ds_dir / "val.parquet", index=False)
    (ds_dir / "metadata.json").write_text(
        json.dumps({"num_labels": num_labels}), encoding="utf-8"
    )
    weights = {str(i): 1.0 + 0.5 * i for i in range(num_labels)}
    (ds_dir / "class_weights.json").write_text(json.dumps(weights), encoding="utf-8")


def test_load_train_config_defaults():
    cfg = load_train_config("configs/base.yaml")
    assert isinstance(cfg, TrainConfig)
    assert cfg.learning_rate == 2e-5
    assert cfg.batch_size == 16
    assert cfg.epochs == 3
    assert cfg.do_lower_case is False
    assert cfg.max_length == 128


def test_get_label_maps_and_device_detection():
    id2_2, lab2_2 = get_label_maps(2)
    assert id2_2 == {0: "Negative", 1: "Positive"}
    assert lab2_2 == {"Negative": 0, "Positive": 1}

    id2_3, _ = get_label_maps(3)
    assert id2_3 == {0: "Negative", 1: "Neutral", 2: "Positive"}

    device, fp16, bf16 = detect_device_and_precision()
    assert device in {"cuda", "mps", "cpu"}
    assert isinstance(fp16, bool)
    assert isinstance(bf16, bool)


def test_load_tokenized_splits_and_train_biobert_offline(tmp_path: Path):
    processed_dir = tmp_path / "processed"
    _create_dummy_processed_dataset(processed_dir, name="dummy", num_labels=3)
    tokenizer, model = _create_dummy_tokenizer_and_model(tmp_path, num_labels=3)

    train_ds, val_ds, class_weights, label_names = load_tokenized_splits(
        processed_dir, "dummy", tokenizer, max_length=16
    )
    assert len(train_ds) == 6
    assert len(val_ds) == 6
    assert class_weights == [1.0, 1.5, 2.0]
    assert label_names == ["Negative", "Neutral", "Positive"]

    cfg = TrainConfig(
        processed_dir=str(processed_dir),
        output_dir=str(tmp_path / "models"),
        reports_dir=str(tmp_path / "reports"),
        batch_size=2,
        epochs=1,
        max_length=16,
    )
    trainer, _res, returned_val, returned_labels = train_biobert(
        "dummy",
        cfg,
        fast_dev=True,
        max_steps=2,
        tokenizer=tokenizer,
        model=model,
    )
    assert isinstance(trainer, WeightedTrainer)
    assert len(returned_val) == 6
    assert returned_labels == ["Negative", "Neutral", "Positive"]
    assert (tmp_path / "models" / "dummy_biobert" / "config.json").exists()
    assert isinstance(torch.tensor(1.0), torch.Tensor)
