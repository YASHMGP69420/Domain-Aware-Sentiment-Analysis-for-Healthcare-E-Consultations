"""Multilingual language detection and translation-backed clinical inference."""

from healthcare_sentiment.multilingual.detect import (
    LanguageDetectionResult,
    LanguageDetector,
    detect_language,
)
from healthcare_sentiment.multilingual.speech import (
    SPEECH_GOOGLE_LANG_MAP,
    SPEECH_WHISPER_LANG_MAP,
    SpeechTranscriber,
    TranscriptionResult,
    transcribe_audio,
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
    "SPEECH_GOOGLE_LANG_MAP",
    "SPEECH_WHISPER_LANG_MAP",
    "SpeechTranscriber",
    "TranscriptionResult",
    "TranslationResult",
    "detect_language",
    "transcribe_audio",
    "translate_to_english",
]
