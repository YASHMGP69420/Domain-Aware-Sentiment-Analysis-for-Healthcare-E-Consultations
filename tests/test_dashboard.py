"""Deterministic AppTest suite for the 3-tab Streamlit clinical dashboard."""

from __future__ import annotations

import io
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import app.dashboard as dashboard_module
from healthcare_sentiment.multilingual.speech import TranscriptionResult

DASHBOARD_PATH = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


@dataclass(frozen=True)
class _FakeUrgency:
    is_critical: bool
    label: str
    score: float
    matched_flags: list[str]


@dataclass(frozen=True)
class _FakeResult:
    original_text: str
    translated_text: str
    source_language: str
    translation_backend: str
    sentiment: dict[str, Any]
    urgency: _FakeUrgency


class _FakePipeline:
    def analyze(self, text: str) -> _FakeResult:
        return _FakeResult(
            original_text=text,
            translated_text="Severe chest pain and shortness of breath",
            source_language="hi",
            translation_backend="mock",
            sentiment={
                "label": "Negative",
                "probabilities": {
                    "Negative": 0.91,
                    "Neutral": 0.06,
                    "Positive": 0.03,
                },
            },
            urgency=_FakeUrgency(
                is_critical=True,
                label="Critical",
                score=0.95,
                matched_flags=["chest pain", "shortness of breath"],
            ),
        )


class _FakeExplainer:
    def explain(self, text: str) -> dict[str, Any]:
        return {
            "label": "Negative",
            "word_attributions": [
                {"word": "Severe", "score": 0.42},
                {"word": "chest", "score": 0.35},
                {"word": "pain", "score": 0.61},
                {"word": "and", "score": 0.002},
                {"word": "shortness", "score": 0.28},
                {"word": "of", "score": -0.001},
                {"word": "breath", "score": 0.31},
                {"word": "stable", "score": -0.15},
            ],
            "html": "<div><span>chest</span> <span>pain</span></div>",
        }


def test_dashboard_initial_empty_state() -> None:
    """Dashboard renders initial empty state without uncaught exceptions."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "No message checked yet" in markdown_text


def test_live_analyzer_with_mocked_pipeline_and_explainer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live Analyzer displays sentiment, urgency alert, and multilingual translation."""
    monkeypatch.setattr(
        dashboard_module,
        "load_pipeline",
        lambda _ckpt=None, use_nllb=False: _FakePipeline(),
    )
    monkeypatch.setattr(dashboard_module, "load_explainer", lambda _ckpt=None: _FakeExplainer())

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    at.text_input[0].set_value("").run()
    at.text_area[0].set_value("मुझे सीने में तेज दर्द है").run()
    analyze_btn = next(
        b for b in at.button if b.label == "Check Message (Analyze Consultation)"
    )
    analyze_btn.click().run()

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Urgent Attention Needed (Critical Triage)" in markdown_text
    assert "English Translation" in markdown_text


def test_sample_explorer_loads_and_filters() -> None:
    """Sample Explorer loads sample_consultations.csv and filters by language/urgency."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.dataframe) >= 1
    initial_rows = len(at.dataframe[0].value)
    assert initial_rows > 0

    lang_select = next(s for s in at.selectbox if s.label == "Language")
    lang_select.select("hi").run()

    assert not at.exception
    filtered_rows = len(at.dataframe[0].value)
    assert 0 < filtered_rows < initial_rows


def test_model_benchmarks_handles_missing_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model Benchmarks tab handles missing benchmark_metrics.json gracefully."""
    monkeypatch.setattr(dashboard_module, "load_benchmarks", lambda _p=None: None)

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    info_text = "\n".join(i.value for i in at.info)
    assert "benchmark_metrics.json" in info_text


def test_live_analyzer_renders_simplified_shap_explanation() -> None:
    """Live Analyzer shows plain-English summary, highlights, bar chart, and collapsed raw SHAP."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()
    baseline_images = len(at.get("image"))

    at.session_state["last_analysis"] = _FakePipeline().analyze("मुझे सीने में तेज दर्द है")
    at.session_state["last_shap"] = _FakeExplainer().explain("Severe chest pain")
    at.run()

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Why this was rated Negative:" in markdown_text
    assert "Supports Negative" in markdown_text
    assert len(at.get("image")) == baseline_images + 1

    raw_expander = next(
        e for e in at.expander if e.label == "Technical View (Advanced: Raw SHAP Plot)"
    )
    assert not raw_expander.proto.expanded


def test_live_analyzer_handles_html_only_shap_fallback() -> None:
    """Live Analyzer still renders collapsed raw SHAP expander when word_attributions is empty."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()
    baseline_images = len(at.get("image"))

    at.session_state["last_analysis"] = _FakePipeline().analyze("Severe chest pain")
    at.session_state["last_shap"] = {"html": "<div><span>chest</span> <span>pain</span></div>"}
    at.run()

    assert not at.exception
    assert len(at.get("image")) == baseline_images
    raw_expander = next(
        e for e in at.expander if e.label == "Technical View (Advanced: Raw SHAP Plot)"
    )
    assert not raw_expander.proto.expanded


def test_live_analyzer_displays_calibrated_symptom_sentiment_and_routine_triage() -> None:
    """Calibrated symptom result renders routine triage, Negative tone, and calibration note."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    at.session_state["last_analysis"] = _FakeResult(
        original_text="I have fever",
        translated_text="I have fever",
        source_language="en",
        translation_backend="identity",
        sentiment={
            "label": "Negative",
            "raw_label": "Neutral",
            "calibrated": True,
            "probabilities": {"Negative": 0.25, "Neutral": 0.60, "Positive": 0.15},
        },
        urgency=_FakeUrgency(
            is_critical=False,
            label="Non-Critical",
            score=0.25,
            matched_flags=["fever"],
        ),
    )
    at.session_state["last_shap"] = None
    at.run()

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    caption_text = "\n".join(c.value for c in at.caption)
    assert "Needs Routine Attention (Non-Critical Triage)" in markdown_text
    assert "Symptoms Mentioned (Matched Clinical Cues): fever" in markdown_text
    assert "Message Tone (Predicted Sentiment): **Negative**" in markdown_text
    assert "Adjusted from Neutral to Negative" in caption_text


def test_dashboard_language_selector_switches_to_hindi() -> None:
    """Selecting Hindi in the sidebar translates all dashboard UI sections offline."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    ui_lang_select = next(s for s in at.selectbox if s.key == "ui_language")
    ui_lang_select.select("hi").run()

    at.session_state["last_analysis"] = _FakePipeline().analyze("मुझे सीने में तेज दर्द है")
    at.session_state["last_shap"] = _FakeExplainer().explain("Severe chest pain")
    at.run()

    assert not at.exception
    title_text = "\n".join(ti.value for ti in at.title)
    subheader_text = "\n".join(sh.value for sh in at.subheader)
    markdown_text = "\n".join(m.value for m in at.markdown)

    assert "रोगी संदेश जांचकर्ता" in title_text
    assert "सेटिंग्स (क्लिनिकल कार्यक्षेत्र)" in title_text
    assert "उदाहरण संदेश देखें (नमूना ई-परामर्श एक्सप्लोरर)" in subheader_text
    assert "हमारे AI मॉडल की तुलना (3-मॉडल बेंचमार्क तुलना)" in subheader_text
    assert "तत्काल ध्यान आवश्यक (गंभीर ट्राइएज)" in markdown_text
    assert "इसे नकारात्मक क्यों आंका गया:" in markdown_text
    assert "नकारात्मक का समर्थन करता है" in markdown_text


def test_dashboard_language_selector_switches_to_odia() -> None:
    """Selecting Odia in the sidebar translates all dashboard UI sections offline."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    ui_lang_select = next(s for s in at.selectbox if s.key == "ui_language")
    ui_lang_select.select("or").run()

    at.session_state["last_analysis"] = _FakePipeline().analyze("ମୋର ଛାତିରେ ପ୍ରବଳ ଯନ୍ତ୍ରଣା ହେଉଛି")
    at.session_state["last_shap"] = _FakeExplainer().explain("Severe chest pain")
    at.run()

    assert not at.exception
    title_text = "\n".join(ti.value for ti in at.title)
    subheader_text = "\n".join(sh.value for sh in at.subheader)
    markdown_text = "\n".join(m.value for m in at.markdown)

    assert "ରୋଗୀ ସନ୍ଦେଶ ଯାଞ୍ଚକାରୀ" in title_text
    assert "ସେଟିଂସ୍ (କ୍ଲିନିକାଲ୍ କାର୍ଯ୍ୟକ୍ଷେତ୍ର)" in title_text
    assert "ଉଦାହରଣ ସନ୍ଦେଶ ଦେଖନ୍ତୁ (ନମୁନା ଇ-ପରାମର୍ଶ ଏକ୍ସପ୍ଲୋରର୍)" in subheader_text
    assert "ଆମ AI ମଡେଲଗୁଡ଼ିକର ତୁଳନା (3-ମଡେଲ୍ ବେଞ୍ଚମାର୍କ ତୁଳନା)" in subheader_text
    assert "ତୁରନ୍ତ ଧ୍ୟାନ ଆବଶ୍ୟକ (ଗୁରୁତର ଟ୍ରାଇଏଜ୍)" in markdown_text
    assert "ଏହାକୁ ନକାରାତ୍ମକ କାହିଁକି ମୂଲ୍ୟାଙ୍କନ କରାଗଲା:" in markdown_text
    assert "ନକାରାତ୍ମକ କୁ ସମର୍ଥନ କରେ" in markdown_text


def _make_synthetic_wav_bytes(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))
    return buf.getvalue()


def test_voice_recorder_populates_consultation_text_and_preserves_manual_edits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Voice upload populates consultation_text once and SHA-256 guard preserves manual edits."""
    calls: list[tuple[int, str]] = []

    def _fake_transcribe(
        wav_bytes: bytes, language: str = "en", **_kwargs: object
    ) -> TranscriptionResult:
        calls.append((len(wav_bytes), language))
        return TranscriptionResult(
            text="Severe chest pain",
            language=language,  # type: ignore[arg-type]
            backend="google",
            status="ok",
        )

    monkeypatch.setattr(
        "healthcare_sentiment.multilingual.speech.transcribe_audio",
        _fake_transcribe,
    )

    wav_bytes = _make_synthetic_wav_bytes()
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15).run()
    at.audio_input(key="live_voice_audio").upload("recording.wav", wav_bytes).run()

    assert not at.exception
    assert at.session_state["consultation_text"] == "Severe chest pain"
    assert len(calls) == 1

    at.text_area[0].set_value("Edited symptom text").run()
    assert not at.exception
    assert at.session_state["consultation_text"] == "Edited symptom text"
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("status", "expected_substring"),
    [
        ("offline_unavailable", "faster-whisper"),
        ("unintelligible", "Could not understand"),
    ],
)
def test_voice_recorder_handles_offline_and_unintelligible_gracefully(
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    expected_substring: str,
) -> None:
    """Voice recorder displays localized warnings for offline or unintelligible audio."""
    monkeypatch.setattr(
        "healthcare_sentiment.multilingual.speech.transcribe_audio",
        lambda _wav, language="en", **_kw: TranscriptionResult(
            text="",
            language=language,  # type: ignore[arg-type]
            backend="none",
            status=status,  # type: ignore[arg-type]
        ),
    )

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15).run()
    at.audio_input(key="live_voice_audio").upload(
        "recording.wav", _make_synthetic_wav_bytes()
    ).run()

    assert not at.exception
    assert any(expected_substring in w.value for w in at.warning)
