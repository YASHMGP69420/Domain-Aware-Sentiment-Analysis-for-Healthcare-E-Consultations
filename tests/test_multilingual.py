"""Unit tests for multilingual detection, translation, and ClinicalInferencePipeline."""

from __future__ import annotations

from healthcare_sentiment.multilingual import (
    ClinicalTranslator,
    LanguageDetector,
    detect_language,
    translate_to_english,
)


def test_detect_unicode_hindi_and_odia() -> None:
    detector = LanguageDetector()
    hi_res = detector.detect(
        "सीने में तेज दर्द हो रहा है और सांस लेने में बहुत कठिनाई हो रही है।"
    )
    or_res = detector.detect(
        "ଛାତିରେ ପ୍ରବଳ ଯନ୍ତ୍ରଣା ହେଉଛି ଏବଂ ନିଶ୍ୱାସ ନେବାରେ ବହୁତ କଷ୍ଟ ହେଉଛି।"
    )

    assert hi_res.language == "hi"
    assert hi_res.method == "unicode"
    assert or_res.language == "or"
    assert or_res.method == "unicode"


def test_detect_english() -> None:
    res = detect_language("Patient reports mild dizziness after starting 10 mg amlodipine.")
    assert res.language == "en"


def test_translate_glossary_hindi_and_odia() -> None:
    translator = ClinicalTranslator(backend="glossary")

    hi_text = "सीने में तेज दर्द हो रहा है और सांस लेने में बहुत कठिनाई हो रही है।"
    hi_res = translator.translate(hi_text, source_language="hi")
    assert hi_res.original_text == hi_text
    assert hi_res.backend == "glossary"
    assert "chest pain" in hi_res.translated_text.lower()
    assert "difficulty breathing" in hi_res.translated_text.lower()

    or_text = "ଛାତିରେ ପ୍ରବଳ ଯନ୍ତ୍ରଣା ହେଉଛି ଏବଂ ନିଶ୍ୱାସ ନେବାରେ ବହୁତ କଷ୍ଟ ହେଉଛି।"
    or_res = translator.translate(or_text, source_language="or")
    assert or_res.original_text == or_text
    assert or_res.backend == "glossary"
    assert "chest pain" in or_res.translated_text.lower()


def test_translate_passthrough_english() -> None:
    text = "Routine prescription refill request for thyroid 50 mcg tablets."
    res = translate_to_english(text, source_language="en")
    assert res.backend == "passthrough"
    assert res.translated_text == text
    assert res.original_text == text


class _MockSentimentPredictor:
    def predict(self, text: str) -> dict[str, object]:
        return {
            "label": "Negative",
            "confidence": 0.94,
            "probabilities": {"Negative": 0.94, "Neutral": 0.04, "Positive": 0.02},
        }


def test_pipeline_e2e_hindi_critical() -> None:
    from healthcare_sentiment.pipeline import ClinicalInferencePipeline

    pipeline = ClinicalInferencePipeline(
        sentiment_predictor=_MockSentimentPredictor(),  # type: ignore[arg-type]
        translator_backend="glossary",
    )
    hindi_text = "सीने में तेज दर्द हो रहा है और सांस लेने में बहुत कठिनाई हो रही है।"
    result = pipeline.analyze(hindi_text)

    assert result.original_text == hindi_text
    assert result.source_language == "hi"
    assert result.translation_backend == "glossary"
    assert "chest pain" in result.translated_text.lower()
    assert result.sentiment["label"] == "Negative"
    assert result.urgency.label == "Critical"

