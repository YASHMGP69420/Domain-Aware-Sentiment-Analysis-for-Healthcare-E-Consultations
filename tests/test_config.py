"""Unit tests for configuration loading and deterministic seeding."""

from __future__ import annotations

import random

import numpy as np
import pytest
import yaml

from healthcare_sentiment.config import DataConfig, load_config, set_seed


def test_load_config_reads_base_yaml() -> None:
    cfg = load_config("configs/base.yaml")
    assert isinstance(cfg, DataConfig)
    assert cfg.seed == 42
    assert cfg.val_size == 0.2
    assert cfg.max_length == 128
    assert cfg.do_lower_case is False
    assert cfg.uci_subset_size == 24000
    assert cfg.model_name == "dmis-lab/biobert-base-cased-v1.1"


def test_load_config_uses_safe_load_only(tmp_path) -> None:
    malicious_yaml = tmp_path / "unsafe.yaml"
    malicious_yaml.write_text(
        "seed: !!python/object/apply:os.system ['echo pwned']\n",
        encoding="utf-8",
    )
    with pytest.raises(yaml.constructor.ConstructorError):
        load_config(malicious_yaml)


def test_set_seed_produces_deterministic_sequences() -> None:
    set_seed(42)
    py_seq_1 = [random.random() for _ in range(5)]
    np_seq_1 = np.random.rand(5).tolist()

    set_seed(42)
    py_seq_2 = [random.random() for _ in range(5)]
    np_seq_2 = np.random.rand(5).tolist()

    assert py_seq_1 == py_seq_2
    assert np_seq_1 == np_seq_2
