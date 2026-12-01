"""Offline unit tests for SentimentExplainer and WordPiece attribution merging."""

from __future__ import annotations

from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from healthcare_sentiment.explainability import (
    SentimentExplainer,
    merge_wordpiece_attributions,
)
from healthcare_sentiment.models.predict import SentimentPredictor


@pytest.fixture()
def dummy_wordpiece_checkpoint(tmp_path: Path) -> Path:
    """Create a tiny offline BertForSequenceClassification checkpoint with WordPiece vocab."""
    ckpt_dir = tmp_path / "wp_checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "met": 4,
        "##form": 5,
        "##in": 6,
        "reduced": 7,
        "my": 8,
        "pain": 9,
        "helped": 10,
        "[MASK]": 11,
    }
    tok = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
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


def test_explain_returns_word_attributions_and_html(dummy_wordpiece_checkpoint: Path) -> None:
    predictor = SentimentPredictor(dummy_wordpiece_checkpoint, device="cpu")
    explainer = SentimentExplainer(predictor, default_cpu_max_evals=30)

    result = explainer.explain("metformin reduced my pain")

    assert result["label"] in {"Negative", "Neutral", "Positive"}
    assert isinstance(result["label_id"], int)
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"].keys()) == {"Negative", "Neutral", "Positive"}
    assert isinstance(result["word_attributions"], list)
    assert len(result["word_attributions"]) > 0
    for item in result["word_attributions"]:
        assert "word" in item and isinstance(item["word"], str)
        assert "score" in item and isinstance(item["score"], float)
        assert not item["word"].startswith("##")
    assert isinstance(result["html"], str)
    assert len(result["html"]) > 0
    assert result["max_evals_used"] == 30


def test_merge_wordpiece_attributions_sums_subwords_and_filters_specials() -> None:
    tokens = ["[CLS]", "met", "##form", "##in", "helped", "[SEP]", "   "]
    values = [0.0, 0.2, 0.3, -0.1, 0.5, 0.0, 0.9]

    merged = merge_wordpiece_attributions(
        tokens,
        values,
        special_tokens={"[CLS]", "[SEP]"},
    )

    assert len(merged) == 2
    assert merged[0]["word"] == "metformin"
    assert merged[0]["score"] == pytest.approx(0.4, abs=1e-6)
    assert merged[1]["word"] == "helped"
    assert merged[1]["score"] == pytest.approx(0.5, abs=1e-6)


def test_cpu_max_evals_capping(dummy_wordpiece_checkpoint: Path) -> None:
    predictor = SentimentPredictor(dummy_wordpiece_checkpoint, device="cpu")
    explainer = SentimentExplainer(predictor, default_cpu_max_evals=150)

    assert explainer.resolve_max_evals(None) == 150
    assert explainer.resolve_max_evals(500) == 150
    assert explainer.resolve_max_evals(80) == 80


def test_explain_input_validation(dummy_wordpiece_checkpoint: Path) -> None:
    predictor = SentimentPredictor(dummy_wordpiece_checkpoint, device="cpu")
    explainer = SentimentExplainer(predictor)

    with pytest.raises(ValueError, match="non-empty"):
        explainer.explain("")

    with pytest.raises(ValueError, match="non-empty"):
        explainer.explain("   \n\t  ")

    with pytest.raises(ValueError, match="max_evals"):
        explainer.explain("metformin", max_evals=0)

    with pytest.raises(ValueError, match="max_evals"):
        explainer.explain("metformin", max_evals=-5)
