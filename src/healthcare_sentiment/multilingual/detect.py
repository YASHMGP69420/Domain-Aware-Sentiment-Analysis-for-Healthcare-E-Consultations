"""Language detection for English, Hindi (Devanagari), and Odia e-consultations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

LanguageCode = Literal["en", "hi", "or"]
DetectionMethod = Literal["unicode", "lingua", "default"]


@dataclass(frozen=True)
class LanguageDetectionResult:
    """Result of detecting the language of a clinical consultation."""

    language: LanguageCode
    confidence: float
    method: DetectionMethod


def _count_script_chars(text: str) -> tuple[int, int, int]:
    """Count Devanagari, Odia, and total alphabetic characters in text."""
    devanagari = 0
    odia = 0
    alpha = 0
    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            devanagari += 1
            alpha += 1
        elif 0x0B00 <= code <= 0x0B7F:
            odia += 1
            alpha += 1
        elif ch.isalpha():
            alpha += 1
    return devanagari, odia, alpha


class LanguageDetector:
    """Unicode script pre-filter + lazy-loaded lingua language detector for EN/HI/OR."""

    def __init__(self, min_script_chars: int = 3, min_script_ratio: float = 0.15) -> None:
        self.min_script_chars = min_script_chars
        self.min_script_ratio = min_script_ratio
        self._lingua_detector: Any = None
        self._lingua_attempted = False

    def _get_lingua_detector(self) -> Any:
        if self._lingua_attempted:
            return self._lingua_detector
        self._lingua_attempted = True
        try:
            from lingua import Language, LanguageDetectorBuilder

            langs = [Language.ENGLISH, Language.HINDI]
            odia = getattr(Language, "ODIA", getattr(Language, "ORIYA", None))
            if odia is not None:
                langs.append(odia)
            self._lingua_detector = LanguageDetectorBuilder.from_languages(*langs).build()
        except ImportError:
            self._lingua_detector = None
        return self._lingua_detector

    def detect(self, text: str) -> LanguageDetectionResult:
        """Detect whether text is English ('en'), Hindi ('hi'), or Odia ('or')."""
        if not text or not text.strip():
            return LanguageDetectionResult(language="en", confidence=0.0, method="default")

        devanagari, odia, alpha = _count_script_chars(text)
        if alpha > 0:
            if devanagari >= self.min_script_chars or (devanagari / alpha) >= self.min_script_ratio:
                return LanguageDetectionResult(language="hi", confidence=1.0, method="unicode")
            if odia >= self.min_script_chars or (odia / alpha) >= self.min_script_ratio:
                return LanguageDetectionResult(language="or", confidence=1.0, method="unicode")

        detector = self._get_lingua_detector()
        if detector is not None:
            detected = detector.detect_language_of(text)
            if detected is not None:
                iso = getattr(detected, "iso_code_639_1", None)
                iso_name = str(getattr(iso, "name", "")).lower()
                if iso_name == "hi":
                    return LanguageDetectionResult(language="hi", confidence=0.85, method="lingua")
                if iso_name == "or":
                    return LanguageDetectionResult(language="or", confidence=0.85, method="lingua")
                if iso_name == "en":
                    return LanguageDetectionResult(language="en", confidence=0.85, method="lingua")

        return LanguageDetectionResult(language="en", confidence=0.5, method="default")


def detect_language(text: str) -> LanguageDetectionResult:
    """Convenience function to detect language of a single clinical text."""
    return LanguageDetector().detect(text)
