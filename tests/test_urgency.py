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


def test_negation_prevents_false_critical() -> None:
    text = "Patient denies chest pain or dyspnea today, mild dizziness only."
    result = classify_urgency(text)
    assert result.label == "Non-Critical"
    assert "chest pain" in result.negated_flags
    assert result.matched_flags == []


def test_clause_scoped_negation_allows_active_red_flag() -> None:
    text = "No fever today, but severe chest pain started an hour ago."
    result = classify_urgency(text)
    assert result.label == "Critical"
    assert "chest pain" in result.matched_flags


def test_temporal_resolved_cue_prevents_false_critical() -> None:
    text = "Patient had chest pain 2 years ago, now completely resolved."
    result = classify_urgency(text)
    assert result.label == "Non-Critical"
    assert "chest pain" in result.negated_flags


def test_head_tail_chunking_over_128_tokens() -> None:
    filler = " ".join(["routine follow up visit"] * 45)  # 135 tokens
    text = f"{filler} sudden slurred speech and blurred vision."
    result = classify_urgency(text)
    assert result.chunk_strategy == "head_tail"
    assert result.label == "Critical"
    assert "slurred speech" in result.matched_flags
    assert "blurred vision" in result.matched_flags


def test_routine_symptom_fever_scores_non_critical_with_flag() -> None:
    result = classify_urgency("I have fever")
    assert result.label == "Non-Critical"
    assert 0.0 < result.score < 0.5
    assert "fever" in result.matched_flags
