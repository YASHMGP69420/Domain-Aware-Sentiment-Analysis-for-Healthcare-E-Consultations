"""Deterministic AppTest suite for the 3-tab Streamlit clinical dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import app.dashboard as dashboard_module

DASHBOARD_PATH = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


@dataclass(frozen=True)
class _FakeUrgency:
    is_critical: bool
    label: str
    score: float
    matched_red_flags: list[str]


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
                matched_red_flags=["chest pain", "shortness of breath"],
            ),
        )


class _FakeExplainer:
    def explain(self, text: str) -> dict[str, Any]:
        return {"html": "<div><span>chest</span> <span>pain</span></div>"}


def test_dashboard_initial_empty_state() -> None:
    """Dashboard renders initial empty state without uncaught exceptions."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "No consultation analyzed yet" in markdown_text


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

    at.checkbox[0].set_value(False).run()
    at.text_input[0].set_value("").run()
    at.text_area[0].set_value("मुझे सीने में तेज दर्द है").run()
    analyze_btn = next(b for b in at.button if b.label == "Analyze Consultation")
    analyze_btn.click().run()

    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "CRITICAL URGENCY ALERT" in markdown_text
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
