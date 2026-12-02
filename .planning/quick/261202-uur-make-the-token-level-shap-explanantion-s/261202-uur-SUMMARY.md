---
phase: 261202-uur
plan: 01
subsystem: explainability-dashboard
tags: [shap, streamlit, explainability, xai, visualization]
requires: []
provides:
  - "Plain-language 1-line SHAP summary helper (summarize_word_attributions)"
  - "Noise-filtered top-word attribution helper (get_top_word_attributions)"
  - "XSS-safe inline whole-word HTML highlight renderer (render_highlighted_words_html)"
  - "Simplified SHAP explanation UI in Live Analyzer with compact top-words chart and collapsed raw SHAP expander"
affects:
  - src/healthcare_sentiment/explainability/shap_explainer.py
  - src/healthcare_sentiment/explainability/__init__.py
  - app/dashboard.py
  - tests/test_explainability.py
  - tests/test_dashboard.py
tech-stack:
  added: []
  patterns:
    - "Noise-thresholded whole-word SHAP attribution filtering (max(min_abs_score, 0.08 * max_abs))"
    - "XSS-safe HTML highlight rendering via html.escape(..., quote=True)"
key-files:
  created: []
  modified:
    - src/healthcare_sentiment/explainability/shap_explainer.py
    - src/healthcare_sentiment/explainability/__init__.py
    - app/dashboard.py
    - tests/test_explainability.py
    - tests/test_dashboard.py
decisions:
  - "Kept raw shap.plots.text HTML widget inside a collapsed st.expander('Advanced: Raw SHAP Plot', expanded=False) while making the plain-English summary, inline word highlights, and top-8 horizontal bar chart the primary view."
  - "Filtered punctuation-only and near-zero tokens from both the inline highlights and top-words chart so only meaningful sentiment drivers stand out."
metrics:
  duration: "5 min"
  completed: "2026-12-02"
status: complete
---

# Quick Task 261202-uur: Simplified Token-Level SHAP Explanation Summary

**One-liner:** Replaced the raw SHAP iframe as the primary explanation view with a 1-line plain-English takeaway, noise-filtered whole-word inline highlights with a Supports/Opposes legend, and a compact top-words horizontal bar chart, tucking the raw SHAP plot into a collapsed expander.

## What Was Built

1. **Explainability Helpers (`src/healthcare_sentiment/explainability/shap_explainer.py`, `__init__.py`):**
   - `get_top_word_attributions`: Filters out punctuation-only and near-zero/neutral tokens using `_meaningful_threshold`, returning up to `max_words` (default 8) sorted by `abs(score)` descending.
   - `summarize_word_attributions`: Generates a 1-line plain-English sentence starting with `"Why this was rated <Label>: ..."` naming the top supporting and opposing words, or a clean fallback when no single word dominates.
   - `render_highlighted_words_html`: Escapes all words and labels with `html.escape(..., quote=True)`, renders a concise `Supports <Label>` / `Opposes <Label>` / `Neutral / low impact` legend, styles meaningful drivers with magnitude-scaled teal/coral backgrounds and score tooltips, and leaves near-zero tokens unhighlighted.

2. **Dashboard UI (`app/dashboard.py`):**
   - Added `.shap-summary-card`, `.shap-highlight-box`, `.shap-legend`, and `.shap-token-neutral` dark clinical theme styles to `CUSTOM_CSS`.
   - Added `_build_top_words_chart` to render a compact dark-themed Matplotlib horizontal bar chart of the top 6–8 contributing words.
   - Updated `_render_live_analyzer` to show the 1-line summary, inline highlighted words, top-words chart, and `st.expander("Advanced: Raw SHAP Plot", expanded=False)` for the raw `shap.plots.text` widget.

3. **Tests (`tests/test_explainability.py`, `tests/test_dashboard.py`):**
   - Added unit tests for `get_top_word_attributions`, `summarize_word_attributions`, and `render_highlighted_words_html` (including XSS escaping and neutral-token filtering).
   - Updated `_FakeExplainer` and added AppTest coverage for both full `word_attributions` rendering and `html`-only fallback with the collapsed `Advanced: Raw SHAP Plot` expander.

## Verification Results

- `python -m ruff check src/healthcare_sentiment/explainability app/dashboard.py tests/test_explainability.py tests/test_dashboard.py`: **Passed** (`All checks passed!`)
- `python -m pytest tests/test_dashboard.py tests/test_explainability.py -q`: **12 passed, 1 failed** (all 7 tests in `tests/test_explainability.py` passed; 5 of 6 tests in `tests/test_dashboard.py` passed, including both new simplified-SHAP tests; pre-existing `test_model_benchmarks_handles_missing_json` failed because `reports/benchmark_metrics.json` exists on disk and `AppTest.from_file` does not pick up `monkeypatch.setattr(dashboard_module, "load_benchmarks", ...)`).

## Deviations from Plan

- In `tests/test_dashboard.py`, used `at.get("image")` (comparing against baseline image count) and `raw_expander.proto.expanded` instead of `at.pyplot` / `raw_expander.expanded` because Streamlit 1.68 `AppTest` stores `st.pyplot` outputs as `"image"` elements and exposes `expanded` on `.proto`.

## Self-Check: PASSED
