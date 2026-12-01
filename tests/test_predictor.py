"""Offline unit and CLI tests for SentimentPredictor and scripts/predict.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from healthcare_sentiment.models.predict import SentimentPredictor


@pytest.fixture()
def dummy_checkpoint(tmp_path: Path) -> Path:
    """Create a tiny offline BertForSequenceClassification checkpoint."""
    ckpt_dir = tmp_path / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "Patient": 4,
        "feels": 5,
        "better": 6,
        "text": 7,
        "pain": 8,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    fast_tok = BertTokenizerFast(tokenizer_object=tok, do_lower_case=False)
    fast_tok.save_pretrained(str(ckpt_dir))

    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=3,
        id2label={0: "Negative", 1: "Neutral", 2: "Positive"},
        label2id={"Negative": 0, "Neutral": 1, "Positive": 2},
    )
    model = BertForSequenceClassification(config)
    model.save_pretrained(str(ckpt_dir))
    return ckpt_dir


def test_predict_single_text(dummy_checkpoint: Path) -> None:
    predictor = SentimentPredictor(dummy_checkpoint, device="cpu")
    result = predictor.predict("Patient feels better")

    assert set(result.keys()) == {"label", "label_id", "confidence", "probabilities"}
    assert result["label"] in {"Negative", "Neutral", "Positive"}
    assert isinstance(result["label_id"], int)
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"].keys()) == {"Negative", "Neutral", "Positive"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)


def test_predict_batch(dummy_checkpoint: Path) -> None:
    predictor = SentimentPredictor(dummy_checkpoint, device="cpu")
    results = predictor.predict_batch(["Patient feels better", "pain"], batch_size=1)

    assert len(results) == 2
    for item in results:
        assert item["label"] in {"Negative", "Neutral", "Positive"}
        assert sum(item["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)


def test_predict_cli_text_and_csv(dummy_checkpoint: Path, tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "predict.py"

    proc_text = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--checkpoint",
            str(dummy_checkpoint),
            "--text",
            "Patient feels better",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc_text.stdout)
    assert parsed["label"] in {"Negative", "Neutral", "Positive"}

    in_csv = tmp_path / "input.csv"
    out_csv = tmp_path / "output.csv"
    pd.DataFrame({"text": ["Patient feels better", "pain"]}).to_csv(in_csv, index=False)

    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--checkpoint",
            str(dummy_checkpoint),
            "--input-csv",
            str(in_csv),
            "--output-csv",
            str(out_csv),
            "--batch-size",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 2
    assert "predicted_label" in out_df.columns
    assert "confidence" in out_df.columns
    assert "prob_Negative" in out_df.columns
