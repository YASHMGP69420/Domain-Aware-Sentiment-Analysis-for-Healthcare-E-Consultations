"""Unit tests for pure-Python tiered SpeechTranscriber (Google Web Speech + faster-whisper)."""

from __future__ import annotations

import io
import struct
import sys
import types
import wave
from types import SimpleNamespace

import pytest

from healthcare_sentiment.multilingual.speech import (
    SpeechTranscriber,
    TranscriptionResult,
    transcribe_audio,
)


def make_synthetic_wav_bytes(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    """Create a valid 16-bit mono PCM WAV buffer in memory."""
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))
    return buf.getvalue()


def _install_fake_speech_recognition(
    monkeypatch: pytest.MonkeyPatch,
    *,
    transcript: str | dict[str, object] = "",
    error_kind: str | None = None,
    calls: list[dict[str, object]] | None = None,
) -> types.ModuleType:
    fake_sr = types.ModuleType("speech_recognition")

    class UnknownValueError(Exception):
        pass

    class RequestError(Exception):
        pass

    class AudioFile:
        def __init__(self, source: io.BytesIO) -> None:
            self.source = source

        def __enter__(self) -> io.BytesIO:
            return self.source

        def __exit__(self, *_args: object) -> None:
            return None

    class Recognizer:
        def record(self, source: io.BytesIO) -> bytes:
            return source.read()

        def recognize_google(
            self,
            audio_data: bytes,
            language: str = "en-IN",
            show_all: bool = False,
        ) -> str | dict[str, object]:
            if calls is not None:
                calls.append({"audio_len": len(audio_data), "language": language})
            if error_kind == "unknown":
                raise UnknownValueError("cannot understand")
            if error_kind == "request":
                raise RequestError("network unreachable")
            return transcript

    fake_sr.UnknownValueError = UnknownValueError  # type: ignore[attr-defined]
    fake_sr.RequestError = RequestError  # type: ignore[attr-defined]
    fake_sr.AudioFile = AudioFile  # type: ignore[attr-defined]
    fake_sr.Recognizer = Recognizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "speech_recognition", fake_sr)
    return fake_sr


def test_empty_and_malformed_audio_error_handling() -> None:
    empty_res = transcribe_audio(b"", "en")
    assert empty_res == TranscriptionResult(
        text="",
        language="en",
        backend="none",
        status="empty",
        error_detail=empty_res.error_detail,
    )

    truncated_res = transcribe_audio(b"RIFF", "hi")
    assert truncated_res.status == "empty"
    assert truncated_res.backend == "none"

    zero_frame_wav = make_synthetic_wav_bytes(duration_sec=0.0)
    zero_res = transcribe_audio(zero_frame_wav, "or")
    assert zero_res.status == "empty"
    assert zero_res.backend == "none"

    invalid_wav_res = transcribe_audio(b"NOT_A_VALID_WAV_HEADER_" * 3, "en")
    assert invalid_wav_res.status == "error"
    assert invalid_wav_res.backend == "none"


def test_oversized_audio_error_handling() -> None:
    wav_bytes = make_synthetic_wav_bytes(duration_sec=0.25)
    transcriber = SpeechTranscriber(max_audio_bytes=100)
    res = transcriber.transcribe(wav_bytes, language="en")
    assert res.status == "error"
    assert res.backend == "none"


@pytest.mark.parametrize(
    ("lang", "expected_locale", "expected_text"),
    [
        ("en", "en-IN", "Severe chest pain"),
        ("hi", "hi-IN", "मुझे बुखार है"),
        ("or", "or-IN", "ମୋର ଜ୍ୱର ଅଛି"),
    ],
)
def test_google_web_speech_success(
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
    expected_locale: str,
    expected_text: str,
) -> None:
    calls: list[dict[str, object]] = []
    _install_fake_speech_recognition(
        monkeypatch,
        transcript=f"  {expected_text}  ",
        calls=calls,
    )
    wav_bytes = make_synthetic_wav_bytes()

    res = SpeechTranscriber().transcribe(wav_bytes, language=lang)  # type: ignore[arg-type]
    assert res.status == "ok"
    assert res.backend == "google"
    assert res.language == lang
    assert res.text == expected_text
    assert calls == [{"audio_len": len(wav_bytes), "language": expected_locale}]


def test_google_unknown_value_error_returns_unintelligible_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_speech_recognition(monkeypatch, error_kind="unknown")

    fake_fw = types.ModuleType("faster_whisper")

    class _FailIfCalledModel:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("faster-whisper should not be called on UnknownValueError")

    fake_fw.WhisperModel = _FailIfCalledModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    res = SpeechTranscriber().transcribe(make_synthetic_wav_bytes(), language="en")
    assert res.status == "unintelligible"
    assert res.backend == "google"


def test_request_error_fallback_to_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_speech_recognition(monkeypatch, error_kind="request")

    wav_bytes = make_synthetic_wav_bytes()
    whisper_calls: list[dict[str, object]] = []
    fake_fw = types.ModuleType("faster_whisper")

    class FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            whisper_calls.append(
                {
                    "model_size": model_size,
                    "device": device,
                    "compute_type": compute_type,
                }
            )

        def transcribe(self, audio_stream: io.BytesIO, language: str = "en"):
            received = audio_stream.read()
            assert received == wav_bytes
            whisper_calls.append({"language": language, "bytes": len(received)})
            return (
                [SimpleNamespace(text="Chest pain"), SimpleNamespace(text="for two days")],
                None,
            )

    fake_fw.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    res = SpeechTranscriber(whisper_model_size="small").transcribe(wav_bytes, language="hi")
    assert res.status == "ok"
    assert res.backend == "faster-whisper"
    assert res.language == "hi"
    assert res.text == "Chest pain for two days"
    assert whisper_calls == [
        {"model_size": "small", "device": "cpu", "compute_type": "int8"},
        {"language": "hi", "bytes": len(wav_bytes)},
    ]


def test_offline_fallback_unavailable_without_faster_whisper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "speech_recognition", None)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)

    res = SpeechTranscriber().transcribe(make_synthetic_wav_bytes(), language="or")
    assert res.status == "offline_unavailable"
    assert res.backend == "none"
    assert res.language == "or"


def test_nbest_clinical_ranking_selects_clinical_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_speech_recognition(
        monkeypatch,
        transcript={
            "alternative": [
                {"transcript": "I have a flat tire today", "confidence": 0.90},
                {"transcript": "I have chest pain and fever", "confidence": 0.85},
            ]
        },
    )

    res = SpeechTranscriber().transcribe(make_synthetic_wav_bytes(), language="en")
    assert res.status == "ok"
    assert res.backend == "google"
    assert res.text == "I have chest pain and fever"


def test_contextual_homophone_repair_and_non_clinical_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_speech_recognition(
        monkeypatch,
        transcript={
            "alternative": [
                {"transcript": "I have favor and just pain", "confidence": 0.88},
            ]
        },
    )
    res1 = SpeechTranscriber().transcribe(make_synthetic_wav_bytes(), language="en")
    assert res1.status == "ok"
    assert res1.text == "I have fever and chest pain"

    _install_fake_speech_recognition(
        monkeypatch,
        transcript="severe head egg",
    )
    res2 = SpeechTranscriber().transcribe(make_synthetic_wav_bytes(), language="en")
    assert res2.status == "ok"
    assert res2.text == "severe headache"

    _install_fake_speech_recognition(
        monkeypatch,
        transcript="I have a favor to ask",
    )
    res3 = SpeechTranscriber().transcribe(make_synthetic_wav_bytes(), language="en")
    assert res3.status == "ok"
    assert res3.text == "I have a favor to ask"
