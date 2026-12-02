"""Unified clinical inference pipeline combining detection, translation, sentiment, and urgency."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from healthcare_sentiment.models.predict import SentimentPredictor
from healthcare_sentiment.multilingual.detect import LanguageDetector
from healthcare_sentiment.multilingual.translate import ClinicalTranslator
from healthcare_sentiment.urgency.detector import UrgencyDetector, UrgencyResult


@dataclass(frozen=True)
class ClinicalInferenceResult:
    """Unified output from the multilingual clinical inference pipeline."""

    original_text: str
    translated_text: str
    source_language: str
    translation_backend: str
    sentiment: dict[str, Any]
    urgency: UrgencyResult


def _calibrate_symptom_sentiment(
    sentiment: dict[str, Any], urgency: UrgencyResult
) -> dict[str, Any]:
    """Calibrate Neutral sentiment to Negative when active clinical symptom cues are present."""
    if not sentiment:
        return {}

    result = dict(sentiment)
    raw_label = str(result.get("label", ""))
    if urgency.matched_flags and raw_label == "Neutral":
        result["label"] = "Negative"
        result["raw_label"] = raw_label
        result["calibrated"] = True
        result["calibration_reason"] = (
            "Adjusted from Neutral to Negative because active clinical symptom cues "
            f"were detected ({', '.join(urgency.matched_flags)})."
        )
    else:
        result["raw_label"] = raw_label
        result["calibrated"] = False
    return result


class ClinicalInferencePipeline:
    """End-to-end pipeline: LanguageDetector -> ClinicalTranslator -> Sentiment + Urgency."""

    def __init__(
        self,
        sentiment_predictor: SentimentPredictor | None = None,
        checkpoint_dir: str | Path | None = None,
        translator_backend: str = "auto",
        use_nllb: bool = False,
    ) -> None:
        self.detector = LanguageDetector()
        self.translator = ClinicalTranslator(
            backend=translator_backend,
            use_nllb=use_nllb,
        )
        self.urgency_detector = UrgencyDetector()
        if sentiment_predictor is not None:
            self.sentiment_predictor: SentimentPredictor | None = sentiment_predictor
        elif checkpoint_dir is not None:
            self.sentiment_predictor = SentimentPredictor(checkpoint_dir=checkpoint_dir)
        else:
            self.sentiment_predictor = None

    def analyze(self, text: str) -> ClinicalInferenceResult:
        """Run language detection, translation, urgency triage, and sentiment prediction."""
        detection = self.detector.detect(text)
        translation = self.translator.translate(text, source_language=detection.language)
        urgency = self.urgency_detector.predict(translation.translated_text)
        sentiment = (
            self.sentiment_predictor.predict(translation.translated_text)
            if self.sentiment_predictor is not None
            else {}
        )
        sentiment = _calibrate_symptom_sentiment(sentiment, urgency)
        return ClinicalInferenceResult(
            original_text=translation.original_text,
            translated_text=translation.translated_text,
            source_language=translation.source_language,
            translation_backend=translation.backend,
            sentiment=sentiment,
            urgency=urgency,
        )
