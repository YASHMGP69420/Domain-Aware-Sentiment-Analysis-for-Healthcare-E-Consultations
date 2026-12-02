"""Pure-Python tiered speech-to-text transcription for EN/HI/OR clinical audio."""

from __future__ import annotations

import io
import re
import wave
from dataclasses import dataclass
from typing import Any, Literal

from healthcare_sentiment.multilingual.detect import LanguageCode

SpeechBackend = Literal["google", "faster-whisper", "none"]
TranscriptionStatus = Literal["ok", "empty", "unintelligible", "offline_unavailable", "error"]

SPEECH_GOOGLE_LANG_MAP: dict[LanguageCode, str] = {
    "en": "en-IN",
    "hi": "hi-IN",
    "or": "or-IN",
}

SPEECH_WHISPER_LANG_MAP: dict[LanguageCode, str] = {
    "en": "en",
    "hi": "hi",
    "or": "or",
}

_MIN_WAV_HEADER_BYTES = 44
_DEFAULT_MAX_AUDIO_BYTES = 10 * 1024 * 1024

_CLINICAL_HOMOPHONE_REPAIRS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bhave\s+favor\b", re.IGNORECASE), "have fever"),
    (re.compile(r"\bjust\s+pain\b", re.IGNORECASE), "chest pain"),
    (re.compile(r"\bhead\s+egg\b", re.IGNORECASE), "headache"),
    (re.compile(r"\bsoar\s+throat\b", re.IGNORECASE), "sore throat"),
    (re.compile(r"\bshortness\s+of\s+bread\b", re.IGNORECASE), "shortness of breath"),
]

_CLINICAL_FIT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bcrushing chest\b",
        r"\bchest pain\b",
        r"\bcannot breathe\b",
        r"\bshortness of breath\b",
        r"\bdifficulty breathing\b",
        r"\bdyspnea\b",
        r"\bslurred speech\b",
        r"\bblurred vision\b",
        r"\bneck stiffness\b",
        r"\bconfusion\b",
        r"\bunconscious\b",
        r"\bfainting\b",
        r"\bseizure\b",
        r"\bhigh fever\b",
        r"\bfever\b",
        r"\bvomiting\b",
        r"\binfection\b",
        r"\bsevere headache\b",
        r"\bheadache\b",
        r"\bpersistent cough\b",
        r"\bcough\b",
        r"\bsore throat\b",
        r"\bnausea\b",
        r"\bbleeding\b",
        r"\bpain\b",
        r"\bdizziness\b",
        r"\bsymptom(?:s)?\b",
        r"\bdoctor\b",
        r"\bmedicine\b",
        r"\bprescription\b",
    )
]


def _repair_clinical_homophones(text: str) -> str:
    """Repair common clinical ASR homophones using safe contextual patterns."""
    repaired = text
    for pattern, replacement in _CLINICAL_HOMOPHONE_REPAIRS:
        def _replace(match: re.Match[str], repl: str = replacement) -> str:
            matched = match.group(0)
            if matched and matched[0].isupper():
                return repl[0].upper() + repl[1:]
            return repl

        repaired = pattern.sub(_replace, repaired)
    return repaired


def _score_clinical_fit(text: str) -> float:
    """Score how well a candidate transcript fits clinical symptom/urgency vocabulary."""
    matches = sum(1 for pattern in _CLINICAL_FIT_PATTERNS if pattern.search(text))
    return min(matches * 0.25, 1.0)


def _select_best_transcript(raw_result: Any) -> str:
    """Select and repair the best transcript from Google Web Speech n-best or str output."""
    if isinstance(raw_result, str):
        cleaned = raw_result.strip()
        return _repair_clinical_homophones(cleaned) if cleaned else ""

    if isinstance(raw_result, dict):
        alternatives = raw_result.get("alternative", [])
        if not isinstance(alternatives, list):
            return ""
        best_text = ""
        best_score = float("-inf")
        for item in alternatives:
            if isinstance(item, dict):
                candidate = str(item.get("transcript", "")).strip()
                raw_conf = item.get("confidence", 0.5)
                try:
                    confidence = float(raw_conf) if raw_conf is not None else 0.5
                except (TypeError, ValueError):
                    confidence = 0.5
            elif isinstance(item, str):
                candidate = item.strip()
                confidence = 0.5
            else:
                continue

            if not candidate:
                continue

            repaired = _repair_clinical_homophones(candidate)
            score = confidence + _score_clinical_fit(repaired)
            if score > best_score:
                best_score = score
                best_text = repaired
        return best_text

    cleaned = str(raw_result).strip()
    return _repair_clinical_homophones(cleaned) if cleaned else ""


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured result of transcribing clinical voice audio."""

    text: str
    language: LanguageCode
    backend: SpeechBackend
    status: TranscriptionStatus
    error_detail: str | None = None


class SpeechTranscriber:
    """Tiered STT: free Google Web Speech (SpeechRecognition) with optional faster-whisper."""

    def __init__(
        self,
        whisper_model_size: str = "small",
        google_english_locale: str = "en-IN",
        max_audio_bytes: int = _DEFAULT_MAX_AUDIO_BYTES,
    ) -> None:
        self.whisper_model_size = whisper_model_size
        self.google_english_locale = google_english_locale
        self.max_audio_bytes = max_audio_bytes
        self._whisper_model: Any = None

    def _validate_wav_bytes(
        self, wav_bytes: bytes, language: LanguageCode
    ) -> TranscriptionResult | None:
        if not wav_bytes or not wav_bytes.strip() or len(wav_bytes) < _MIN_WAV_HEADER_BYTES:
            return TranscriptionResult(
                text="",
                language=language,
                backend="none",
                status="empty",
                error_detail="Audio buffer is empty or shorter than a valid WAV header.",
            )

        if len(wav_bytes) > self.max_audio_bytes:
            return TranscriptionResult(
                text="",
                language=language,
                backend="none",
                status="error",
                error_detail=(
                    f"Audio buffer exceeds maximum allowed size ({self.max_audio_bytes} bytes)."
                ),
            )

        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                if wf.getnframes() == 0:
                    return TranscriptionResult(
                        text="",
                        language=language,
                        backend="none",
                        status="empty",
                        error_detail="WAV audio contains zero frames.",
                    )
        except (wave.Error, EOFError) as exc:
            return TranscriptionResult(
                text="",
                language=language,
                backend="none",
                status="error",
                error_detail=f"Invalid WAV audio header: {exc}",
            )

        return None

    def _google_locale(self, language: LanguageCode) -> str:
        if language == "en":
            return self.google_english_locale
        return SPEECH_GOOGLE_LANG_MAP.get(language, "en-IN")

    def _transcribe_google(
        self, wav_bytes: bytes, language: LanguageCode
    ) -> TranscriptionResult | None:
        """Attempt Tier 1 Google Web Speech; return None to fall through to Tier 2."""
        try:
            import speech_recognition as sr
        except ImportError:
            return None

        recognizer = sr.Recognizer()
        locale = self._google_locale(language)
        try:
            with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
                audio = recognizer.record(source)
            try:
                raw_result = recognizer.recognize_google(audio, language=locale, show_all=True)
            except TypeError:
                raw_result = recognizer.recognize_google(audio, language=locale)
        except sr.UnknownValueError:
            return TranscriptionResult(
                text="",
                language=language,
                backend="google",
                status="unintelligible",
                error_detail="Speech could not be understood by Google Web Speech.",
            )
        except sr.RequestError:
            return None
        except Exception as exc:
            return TranscriptionResult(
                text="",
                language=language,
                backend="google",
                status="error",
                error_detail=str(exc),
            )

        cleaned = _select_best_transcript(raw_result)
        if not cleaned:
            return TranscriptionResult(
                text="",
                language=language,
                backend="google",
                status="unintelligible",
                error_detail="Speech recognition returned an empty transcript.",
            )

        return TranscriptionResult(
            text=cleaned,
            language=language,
            backend="google",
            status="ok",
        )

    def _transcribe_faster_whisper(
        self, wav_bytes: bytes, language: LanguageCode
    ) -> TranscriptionResult:
        """Attempt Tier 2 offline CPU faster-whisper fallback."""
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            return TranscriptionResult(
                text="",
                language=language,
                backend="none",
                status="offline_unavailable",
                error_detail=(
                    "Online speech recognition is unavailable and faster-whisper is not installed."
                ),
            )

        try:
            if self._whisper_model is None:
                self._whisper_model = WhisperModel(
                    self.whisper_model_size,
                    device="cpu",
                    compute_type="int8",
                )
            whisper_lang = SPEECH_WHISPER_LANG_MAP.get(language, "en")
            segments, _info = self._whisper_model.transcribe(
                io.BytesIO(wav_bytes),
                language=whisper_lang,
            )
            parts = [seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()]
            joined = " ".join(parts).strip()
            if not joined:
                return TranscriptionResult(
                    text="",
                    language=language,
                    backend="faster-whisper",
                    status="unintelligible",
                    error_detail="Offline speech recognition could not detect intelligible speech.",
                )
            return TranscriptionResult(
                text=joined,
                language=language,
                backend="faster-whisper",
                status="ok",
            )
        except Exception as exc:
            return TranscriptionResult(
                text="",
                language=language,
                backend="faster-whisper",
                status="error",
                error_detail=str(exc),
            )

    def transcribe(
        self, wav_bytes: bytes, language: LanguageCode = "en"
    ) -> TranscriptionResult:
        """Transcribe 16 kHz WAV bytes in English, Hindi, or Odia."""
        validation_error = self._validate_wav_bytes(wav_bytes, language)
        if validation_error is not None:
            return validation_error

        google_result = self._transcribe_google(wav_bytes, language)
        if google_result is not None:
            return google_result

        return self._transcribe_faster_whisper(wav_bytes, language)


_DEFAULT_TRANSCRIBERS: dict[str, SpeechTranscriber] = {}


def transcribe_audio(
    wav_bytes: bytes,
    language: LanguageCode = "en",
    *,
    google_english_locale: str = "en-IN",
) -> TranscriptionResult:
    """Transcribe WAV audio bytes using a cached SpeechTranscriber instance."""
    transcriber = _DEFAULT_TRANSCRIBERS.get(google_english_locale)
    if transcriber is None:
        transcriber = SpeechTranscriber(google_english_locale=google_english_locale)
        _DEFAULT_TRANSCRIBERS[google_english_locale] = transcriber
    return transcriber.transcribe(wav_bytes, language=language)
