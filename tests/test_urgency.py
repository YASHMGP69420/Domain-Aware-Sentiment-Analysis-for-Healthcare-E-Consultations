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


def test_expanded_emergency_phrases_classify_critical() -> None:
    emergency_phrases = [
        "I can't breathe properly right now",
        "My father might be having a heart attack",
        "I think she is having a stroke",
        "There is heavy bleeding from the wound",
        "Patient is coughing up blood",
        "Child is choking on food",
        "He passed out in the hallway",
        "Possible medication overdose",
        "Experiencing severe pain in my back",
        "This is unbearable pain",
        "This is a medical emergency",
        "Please call an ambulance immediately",
    ]
    for text in emergency_phrases:
        result = classify_urgency(text)
        assert result.label == "Critical", f"Expected Critical for: {text!r}"
        assert result.score >= 0.5, f"Expected score >= 0.5 for: {text!r}"
        assert result.matched_flags, f"Expected matched_flags for: {text!r}"


def test_expanded_routine_symptoms_classify_non_critical() -> None:
    routine_phrases = [
        ("I have a mild headache", "headache"),
        ("Experiencing abdominal pain since morning", "abdominal pain"),
        ("I have stomach pain after lunch", "stomach pain"),
        ("Patient reports diarrhea", "diarrhea"),
        ("There is a small rash on my arm", "rash"),
        ("Feeling general fatigue today", "fatigue"),
        ("I have a dry cough", "cough"),
        ("Mild pain in my knee", "pain"),
    ]
    for text, expected_flag in routine_phrases:
        result = classify_urgency(text)
        assert result.label == "Non-Critical", f"Expected Non-Critical for: {text!r}"
        assert 0.0 < result.score < 0.5, f"Expected 0 < score < 0.5 for: {text!r}"
        assert expected_flag in result.matched_flags
