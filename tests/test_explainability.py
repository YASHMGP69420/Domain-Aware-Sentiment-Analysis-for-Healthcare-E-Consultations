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
    get_top_word_attributions,
    merge_wordpiece_attributions,
    render_highlighted_words_html,
    summarize_word_attributions,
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


def test_merge_wordpiece_attributions_merges_decoded_subwords_without_hashes() -> None:
    tokens = ["is ", "v", "agi", "chy ", "it"]
    values = [0.1, 0.2, 0.3, 0.4, 0.5]

    merged = merge_wordpiece_attributions(tokens, values)

    assert len(merged) == 3
    assert merged[0]["word"] == "is"
    assert merged[0]["score"] == pytest.approx(0.1, abs=1e-6)
    assert merged[1]["word"] == "vagichy"
    assert merged[1]["score"] == pytest.approx(0.9, abs=1e-6)
    assert merged[2]["word"] == "it"
    assert merged[2]["score"] == pytest.approx(0.5, abs=1e-6)


def test_merge_wordpiece_attributions_handles_mixed_spaces_and_specials() -> None:
    tokens = ["[CLS]", " met", "form", "##in", "   ", "helped ", "[SEP]"]
    values = [0.0, 0.2, 0.3, -0.1, 0.9, 0.5, 0.0]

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


def test_get_top_word_attributions_filters_noise_and_sorts() -> None:
    attrs = [
        {"word": ",", "score": 0.90},
        {"word": "the", "score": 0.004},
        {"word": "severe", "score": 0.45},
        {"word": "pain", "score": 0.62},
        {"word": "better", "score": -0.21},
        {"word": "and", "score": 0.01},
    ]

    top = get_top_word_attributions(attrs, max_words=2, min_abs_score=0.01)

    assert [item["word"] for item in top] == ["pain", "severe"]
    assert all(item["word"] != "," for item in top)
    assert all(item["word"] != "the" for item in top)


def test_summarize_word_attributions_builds_plain_english_sentence() -> None:
    attrs = [
        {"word": "severe", "score": 0.45},
        {"word": "pain", "score": 0.62},
        {"word": "better", "score": -0.21},
        {"word": "and", "score": 0.002},
    ]

    summary = summarize_word_attributions(attrs, label="Negative")
    assert summary.startswith("Why this was rated Negative:")
    assert "'pain'" in summary
    assert "'severe'" in summary
    assert "'better'" in summary

    neutral_only = [{"word": "the", "score": 0.001}, {"word": ".", "score": 0.5}]
    fallback = summarize_word_attributions(neutral_only, label="Neutral")
    assert fallback.startswith("Why this was rated Neutral:")
    assert "no single word dominated" in fallback


def test_render_highlighted_words_html_escapes_and_filters_neutral() -> None:
    attrs = [
        {"word": "<script>alert(1)</script>", "score": 0.55},
        {"word": "the", "score": 0.002},
        {"word": "mild", "score": -0.30},
    ]

    rendered = render_highlighted_words_html(attrs, label="Negative <test>")

    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "Supports Negative &lt;test&gt;" in rendered
    assert "Opposes Negative &lt;test&gt;" in rendered
    assert "rgba(20, 184, 166" in rendered
    assert "rgba(239, 68, 68" in rendered
    assert 'class="shap-token-neutral" title="score: +0.002">the</span>' in rendered
