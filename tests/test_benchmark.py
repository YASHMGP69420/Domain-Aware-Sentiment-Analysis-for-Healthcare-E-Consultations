"""Offline unit and integration tests for multi-model benchmark (BENCH-01, BENCH-02)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    RobertaConfig,
    RobertaForSequenceClassification,
)

from healthcare_sentiment.config import TrainConfig
from healthcare_sentiment.models.benchmark import (
    BENCHMARK_MODELS,
    plot_overlaid_roc_curves,
    plot_side_by_side_confusion_matrices,
    run_benchmark,
)


def _make_dummy_tokenizer() -> MagicMock:
    tok = MagicMock()

    def _call(texts, truncation=True, max_length=128, padding="max_length"):
        n = len(texts)
        return {
            "input_ids": [[101, 102] + [0] * (max_length - 2) for _ in range(n)],
            "attention_mask": [[1, 1] + [0] * (max_length - 2) for _ in range(n)],
        }

    tok.side_effect = _call
    return tok


def _create_processed_split(base_dir: Path, dataset_name: str) -> None:
    ds_dir = base_dir / dataset_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.DataFrame(
        {
            "text": [f"Patient feedback {i}" for i in range(12)],
            "label": [0, 1, 2] * 4,
        }
    )
    val_df = pd.DataFrame(
        {
            "text": [f"Validation feedback {i}" for i in range(6)],
            "label": [0, 1, 2] * 2,
        }
    )
    train_df.to_parquet(ds_dir / "train.parquet", index=False)
    val_df.to_parquet(ds_dir / "val.parquet", index=False)
    with (ds_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump({"num_labels": 3}, handle)
    with (ds_dir / "class_weights.json").open("w", encoding="utf-8") as handle:
        json.dump({"0": 1.0, "1": 1.0, "2": 1.0}, handle)


def test_run_benchmark_identical_split(tmp_path: Path) -> None:
    """BENCH-01: Benchmark runs all 3 models on identical split with native tokenizers."""
    processed_dir = tmp_path / "processed"
    _create_processed_split(processed_dir, "uci_drug_review")

    cfg = TrainConfig(
        processed_dir=str(processed_dir),
        output_dir=str(tmp_path / "models"),
        reports_dir=str(tmp_path / "reports"),
        max_length=16,
        batch_size=4,
        epochs=1,
    )

    tokenizer_calls: list[tuple[str, dict]] = []

    def _fake_tok_from_pretrained(model_id: str, **kwargs):
        tokenizer_calls.append((model_id, kwargs))
        return _make_dummy_tokenizer()

    def _fake_model_from_pretrained(model_id: str, **kwargs):
        if "roberta" in model_id.lower():
            tiny_cfg = RobertaConfig(
                vocab_size=30522,
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                num_labels=3,
            )
            return RobertaForSequenceClassification(tiny_cfg)
        tiny_cfg = BertConfig(
            vocab_size=30522,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            num_labels=3,
        )
        return BertForSequenceClassification(tiny_cfg)

    with (
        patch(
            "healthcare_sentiment.models.benchmark.AutoTokenizer.from_pretrained",
            side_effect=_fake_tok_from_pretrained,
        ),
        patch(
            "healthcare_sentiment.models.benchmark.AutoModelForSequenceClassification.from_pretrained",
            side_effect=_fake_model_from_pretrained,
        ),
    ):
        result = run_benchmark("uci_drug_review", cfg, fast_dev=True)

    assert len(tokenizer_calls) == 3
    # BERT models receive do_lower_case=False; RoBERTa-base does not receive do_lower_case
    assert tokenizer_calls[0][1].get("do_lower_case") is False
    assert tokenizer_calls[1][1].get("do_lower_case") is False
    assert "do_lower_case" not in tokenizer_calls[2][1]

    for slug in BENCHMARK_MODELS:
        assert slug in result["models"]
        ckpt_dir = Path(result["models"][slug]["checkpoint_dir"])
        assert ckpt_dir.exists()
        assert ckpt_dir.name == f"uci_drug_review_{slug}"


def test_benchmark_exports_and_plots(tmp_path: Path) -> None:
    """BENCH-02: Export benchmark_metrics.json, overlaid ROC-AUC PNG, and 1x3 CM PNG."""
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_prob = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    label_names = ["Negative", "Neutral", "Positive"]
    model_results = {
        "biobert": {
            "display_name": "BioBERT",
            "y_true": y_true,
            "y_prob": y_prob,
            "metrics": {
                "accuracy": 1.0,
                "macro_f1": 1.0,
                "confusion_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
            },
        },
        "bio_clinicalbert": {
            "display_name": "Bio_ClinicalBERT",
            "y_true": y_true,
            "y_prob": y_prob,
            "metrics": {
                "accuracy": 0.833,
                "macro_f1": 0.833,
                "confusion_matrix": [[2, 0, 0], [0, 1, 1], [0, 0, 2]],
            },
        },
        "roberta_base": {
            "display_name": "RoBERTa-base",
            "y_true": y_true,
            "y_prob": y_prob,
            "metrics": {
                "accuracy": 0.667,
                "macro_f1": 0.667,
                "confusion_matrix": [[1, 1, 0], [0, 1, 1], [0, 0, 2]],
            },
        },
    }

    roc_path = plot_overlaid_roc_curves(model_results, label_names, tmp_path / "overlaid_roc.png")
    cm_path = plot_side_by_side_confusion_matrices(
        model_results, label_names, tmp_path / "cm_1x3.png"
    )

    assert roc_path.exists() and roc_path.stat().st_size > 0
    assert cm_path.exists() and cm_path.stat().st_size > 0
