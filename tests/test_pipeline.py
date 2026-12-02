"""Unit tests for symptom-aware sentiment calibration in ClinicalInferencePipeline."""

from __future__ import annotations

from typing import Any

from healthcare_sentiment.pipeline import ClinicalInferencePipeline


class _FakeSentimentPredictor:
    def __init__(self, response: dict[str, Any]) -> None:
        self._response = response

    def predict(self, text: str) -> dict[str, Any]:
        return dict(self._response)


def test_symptom_neutral_calibrated_to_negative_preserving_probabilities() -> None:
    """Symptom-only input with Neutral prediction calibrates to Negative and Non-Critical."""
    probs = {"Negative": 0.25, "Neutral": 0.60, "Positive": 0.15}
    predictor = _FakeSentimentPredictor(
        {"label": "Neutral", "confidence": 0.60, "probabilities": dict(probs)}
    )
    pipeline = ClinicalInferencePipeline(sentiment_predictor=predictor)

    result = pipeline.analyze("I have fever")

    assert result.urgency.label == "Non-Critical"
    assert "fever" in result.urgency.matched_flags
    assert result.sentiment["label"] == "Negative"
    assert result.sentiment["raw_label"] == "Neutral"
    assert result.sentiment["calibrated"] is True
    assert result.sentiment["probabilities"] == probs
    assert result.sentiment["confidence"] == 0.60
    assert "fever" in result.sentiment["calibration_reason"]


def test_non_symptom_message_preserves_neutral_and_positive() -> None:
    """Non-symptom messages with no matched_flags are not calibrated."""
    for label in ("Neutral", "Positive"):
        predictor = _FakeSentimentPredictor(
            {
                "label": label,
                "confidence": 0.80,
                "probabilities": {"Negative": 0.10, "Neutral": 0.10, "Positive": 0.80},
            }
        )
        pipeline = ClinicalInferencePipeline(sentiment_predictor=predictor)

        result = pipeline.analyze("Thank you for the checkup")

        assert result.urgency.matched_flags == []
        assert result.sentiment["label"] == label
        assert result.sentiment["raw_label"] == label
        assert result.sentiment["calibrated"] is False


def test_symptom_message_already_positive_or_negative_not_calibrated() -> None:
    """Symptom messages already predicted Positive or Negative are left unchanged."""
    for label in ("Positive", "Negative"):
        predictor = _FakeSentimentPredictor(
            {
                "label": label,
                "confidence": 0.75,
                "probabilities": {"Negative": 0.15, "Neutral": 0.10, "Positive": 0.75},
            }
        )
        pipeline = ClinicalInferencePipeline(sentiment_predictor=predictor)

        result = pipeline.analyze("I have fever")

        assert result.urgency.matched_flags
        assert result.sentiment["label"] == label
        assert result.sentiment["raw_label"] == label
        assert result.sentiment["calibrated"] is False


def test_pipeline_without_sentiment_predictor_returns_empty_sentiment() -> None:
    """Pipeline with sentiment_predictor=None returns empty sentiment dict without error."""
    pipeline = ClinicalInferencePipeline(sentiment_predictor=None)

    result = pipeline.analyze("I have fever")

    assert result.sentiment == {}
    assert result.urgency.label == "Non-Critical"
    assert "fever" in result.urgency.matched_flags
