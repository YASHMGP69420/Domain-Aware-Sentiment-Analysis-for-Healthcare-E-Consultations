---
phase: quick
plan: 261202-v1w
subsystem: inference-pipeline, ui
tags: [sentiment-calibration, clinical-triage, streamlit, ui-copy]
dependency_graph:
  requires:
    - ClinicalInferencePipeline
    - UrgencyDetector
    - Streamlit dashboard
  provides:
    - _calibrate_symptom_sentiment helper in ClinicalInferencePipeline
    - Plain-English dashboard UI copy with bracketed technical terms
  affects:
    - src/healthcare_sentiment/pipeline.py
    - app/dashboard.py
    - tests/test_pipeline.py
    - tests/test_dashboard.py
tech_stack:
  added: []
  patterns:
    - Post-prediction symptom-aware sentiment calibration preserving raw model probabilities
    - Plain-English UI labels with bracketed technical terms
key_files:
  created:
    - tests/test_pipeline.py
  modified:
    - src/healthcare_sentiment/pipeline.py
    - app/dashboard.py
    - tests/test_dashboard.py
decisions:
  - Calibrate Neutral sentiment to Negative when UrgencyDetector.matched_flags is non-empty while preserving raw_label, confidence, and probabilities.
  - Display calibration notice and matched clinical cues cleanly in Non-Critical Triage banners without elevating urgency to Critical.
metrics:
  duration: 3 min
  completed_date: 2026-12-02
status: complete
---

# Quick Task 261202-v1w: Calibrate Symptom Sentiment & Plain-English UI Summary

**Calibrated symptom-bearing `Neutral` predictions to `Negative` in `ClinicalInferencePipeline` while keeping `Non-Critical` triage, and rewrote the Streamlit dashboard in plain English with technical terms in brackets.**

## What Was Done

1. **Symptom-Aware Sentiment Calibration (`src/healthcare_sentiment/pipeline.py`, `tests/test_pipeline.py`)**
   - Added `_calibrate_symptom_sentiment(sentiment, urgency)` and invoked it inside `ClinicalInferencePipeline.analyze`.
   - When `urgency.matched_flags` is non-empty and the raw sentiment label is `"Neutral"`, `label` is calibrated to `"Negative"`, `raw_label` is recorded as `"Neutral"`, `calibrated` is set to `True`, and `calibration_reason` documents the matched cues.
   - Raw `probabilities` and `confidence` are preserved untouched; non-symptom messages and already `Positive`/`Negative` predictions remain uncalibrated (`calibrated=False`).
   - Added 4 unit tests in `tests/test_pipeline.py` (all passing).

2. **Plain-English Dashboard UI Copy (`app/dashboard.py`, `tests/test_dashboard.py`)**
   - Updated page title, main title, tabs (`Check a Message (Live Analyzer)`, `Try Example Messages (Sample Explorer)`, `Compare AI Models (Model Benchmarks)`), sidebar controls, empty state, language/translation captions, urgency banners (`Needs Routine Attention (Non-Critical Triage)` / `Urgent Attention Needed (Critical Triage)`), sentiment headings (`Message Tone (Predicted Sentiment)`), calibration caption, SHAP section (`Why This Result Was Given (Token-Level SHAP Explanation)`), and benchmark chart captions.
   - Added display of `Symptoms Mentioned (Matched Clinical Cues)` in the non-critical banner when `urgency.matched_flags` is non-empty, plus the calibration note when `sentiment.get("calibrated")` is `True`.
   - Updated `tests/test_dashboard.py` assertions and added `test_live_analyzer_displays_calibrated_symptom_sentiment_and_routine_triage`.

## Verification

- `python -m ruff check src/healthcare_sentiment/pipeline.py app/dashboard.py tests/test_pipeline.py tests/test_dashboard.py`: **All checks passed!** (exit code 0)
- `python -m pytest tests/test_pipeline.py tests/test_dashboard.py tests/test_explainability.py tests/test_urgency.py -q`: **25 passed, 1 failed**
  - All 4 tests in `tests/test_pipeline.py` passed.
  - All tests in `tests/test_explainability.py` and `tests/test_urgency.py` passed.
  - 6 of 7 tests in `tests/test_dashboard.py` passed (including the new calibrated symptom test).
  - Pre-existing unrelated failure: `tests/test_dashboard.py::test_model_benchmarks_handles_missing_json` (unchanged from baseline; `monkeypatch.setattr(dashboard_module, "load_benchmarks", ...)` does not intercept `AppTest.from_file(DASHBOARD_PATH)` when `reports/benchmark_metrics.json` exists on disk).

## Deviations from Plan

None - plan executed as written.

## Self-Check: PASSED

- `src/healthcare_sentiment/pipeline.py` — modified and committed (`a5f3304`)
- `tests/test_pipeline.py` — created and committed (`a5f3304`)
- `app/dashboard.py` — modified and committed (`fe74190`)
- `tests/test_dashboard.py` — modified and committed (`fe74190`)
