"""Pure-Python tiered speech-to-text transcription for EN/HI/OR clinical audio."""

from __future__ import annotations

import io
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
            transcript = recognizer.recognize_google(audio, language=locale)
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

        cleaned = str(transcript).strip()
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
