"""Multilingual language detection and translation-backed clinical inference."""

from healthcare_sentiment.multilingual.detect import (
    LanguageDetectionResult,
    LanguageDetector,
    detect_language,
)
from healthcare_sentiment.multilingual.translate import (
    CLINICAL_GLOSSARY,
    ClinicalTranslator,
    TranslationResult,
    translate_to_english,
)

__all__ = [
    "CLINICAL_GLOSSARY",
    "ClinicalTranslator",
    "LanguageDetectionResult",
    "LanguageDetector",
    "TranslationResult",
    "detect_language",
    "translate_to_english",
]
