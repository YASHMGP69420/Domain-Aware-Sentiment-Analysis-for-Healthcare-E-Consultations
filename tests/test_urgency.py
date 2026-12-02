"""Unit tests for clinical urgency detection (URG-01, URG-02)."""

from healthcare_sentiment.urgency import UrgencyDetector, UrgencyResult, classify_urgency


def test_independent_positive_tone_with_red_flag() -> None:
    text = (
        "Thank you doctor, but I have severe crushing chest pain "
        "radiating to my left arm"
    )
    result = classify_urgency(text)
    assert isinstance(result, UrgencyResult)
    assert result.label == "Critical"
    assert result.score >= 0.5
    assert "chest pain" in result.matched_flags


def test_non_critical_negative_tone_without_red_flags() -> None:
    text = "The clinic wait time was very long and billing was frustrating"
    result = UrgencyDetector().predict(text)
    assert result.label == "Non-Critical"
    assert result.score < 0.5
    assert result.matched_flags == []


def test_empty_and_whitespace_input() -> None:
    for text in ("", "   \t\n  "):
        result = classify_urgency(text)
        assert result.label == "Non-Critical"
        assert result.score == 0.0
        assert result.matched_flags == []
