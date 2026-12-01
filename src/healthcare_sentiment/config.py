"""Configuration loading and deterministic seeding utilities."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class DataConfig:
    """Configuration for reproducible data loading, preprocessing, and splitting."""

    seed: int = 42
    model_name: str = "dmis-lab/biobert-base-cased-v1.1"
    max_length: int = 128
    do_lower_case: bool = False
    val_size: float = 0.2
    uci_subset_size: int = 24000
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    sample_path: str = "data/sample/sample_consultations.csv"
    uci_kaggle_slug: str = "jessicali9530/kuc-hackathon-winter-2018"
    cleveland_kaggle_slug: str = ""


def load_config(path: str | Path = "configs/base.yaml") -> DataConfig:
    """Load YAML configuration safely using yaml.safe_load()."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config file {config_path}")

    model_cfg = raw.get("model", {}) or {}
    data_cfg = raw.get("data", {}) or {}

    return DataConfig(
        seed=int(raw.get("seed", 42)),
        model_name=str(model_cfg.get("name", "dmis-lab/biobert-base-cased-v1.1")),
        max_length=int(model_cfg.get("max_length", 128)),
        do_lower_case=bool(model_cfg.get("do_lower_case", False)),
        val_size=float(data_cfg.get("val_size", 0.2)),
        uci_subset_size=int(data_cfg.get("uci_subset_size", 24000)),
        raw_dir=str(data_cfg.get("raw_dir", "data/raw")),
        processed_dir=str(data_cfg.get("processed_dir", "data/processed")),
        sample_path=str(data_cfg.get("sample_path", "data/sample/sample_consultations.csv")),
        uci_kaggle_slug=str(
            data_cfg.get("uci_kaggle_slug", "jessicali9530/kuc-hackathon-winter-2018")
        ),
        cleveland_kaggle_slug=str(data_cfg.get("cleveland_kaggle_slug", "")),
    )


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for BioBERT fine-tuning and evaluation."""

    seed: int = 42
    model_name: str = "dmis-lab/biobert-base-cased-v1.1"
    max_length: int = 128
    do_lower_case: bool = False
    processed_dir: str = "data/processed"
    learning_rate: float = 2e-5
    batch_size: int = 16
    epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    metric_for_best_model: str = "macro_f1"
    output_dir: str = "artifacts/models"
    reports_dir: str = "artifacts/reports"


def load_train_config(path: str | Path = "configs/base.yaml") -> TrainConfig:
    """Load training configuration safely using yaml.safe_load()."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config file {config_path}")

    model_cfg = raw.get("model", {}) or {}
    data_cfg = raw.get("data", {}) or {}
    train_cfg = raw.get("training", {}) or {}

    return TrainConfig(
        seed=int(raw.get("seed", 42)),
        model_name=str(model_cfg.get("name", "dmis-lab/biobert-base-cased-v1.1")),
        max_length=int(model_cfg.get("max_length", 128)),
        do_lower_case=bool(model_cfg.get("do_lower_case", False)),
        processed_dir=str(data_cfg.get("processed_dir", "data/processed")),
        learning_rate=float(train_cfg.get("learning_rate", 2e-5)),
        batch_size=int(train_cfg.get("batch_size", 16)),
        epochs=int(train_cfg.get("epochs", 3)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.1)),
        metric_for_best_model=str(train_cfg.get("metric_for_best_model", "macro_f1")),
        output_dir=str(train_cfg.get("output_dir", "artifacts/models")),
        reports_dir=str(train_cfg.get("reports_dir", "artifacts/reports")),
    )


def set_seed(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
