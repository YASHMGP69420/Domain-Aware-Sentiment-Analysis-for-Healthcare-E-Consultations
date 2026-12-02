---
phase: quick
plan: 261202-vcj
subsystem: ui
tags: [streamlit, i18n, hindi, odia, shap, offline]
requires:
  - phase: 06
    provides: Interactive 3-tab Streamlit clinical dashboard
provides:
  - Offline static EN/HI/OR UI translation catalog (`app/i18n.py`)
  - Optional localization hooks in `summarize_word_attributions` and `render_highlighted_words_html`
  - Sidebar UI language selector and full 3-tab localization in `app/dashboard.py`
  - Unit tests (`tests/test_i18n.py`) and Hindi/Odia AppTest coverage (`tests/test_dashboard.py`)
affects: [dashboard, explainability]
tech-stack:
  added: []
  patterns: [static-i18n-catalog, format-placeholder-parity]
key-files:
  created:
    - app/i18n.py
    - tests/test_i18n.py
  modified:
    - src/healthcare_sentiment/explainability/shap_explainer.py
    - app/dashboard.py
    - tests/test_dashboard.py
key-decisions:
  - "Used a 100% offline static translation dictionary (app/i18n.py) for en, hi, and or rather than runtime translation APIs."
  - "Preserved exact existing English copy as the default 'en' catalog and kept underlying DataFrame filter values invariant while localizing display labels via format_func and column_config."
  - "Filtered Matplotlib Indic font candidates against installed system fonts to avoid findfont warnings."
metrics:
  duration: 8 min
  completed: "2026-12-02"
status: complete
---

# Quick Task 261202-vcj: Offline EN/HI/OR UI Language Selector Summary

**Offline static English/Hindi/Odia UI localization across the 3-tab Streamlit clinical dashboard, including SHAP summaries, token highlight legends, triage banners, sample explorer, and benchmark labels.**

## What Was Built

1. **Offline Translation Catalog (`app/i18n.py`)**:
   - Defined `SUPPORTED_LANGUAGES = ("en", "hi", "or")`, `UI_LANGUAGE_OPTIONS`, and `TRANSLATIONS` with 86 synchronized keys across English, Hindi, and Odia.
   - Added `t()`, `translate_label()`, `shap_summary_templates()`, and `shap_legend_labels()` helpers with English fallback.
2. **SHAP Localization Hooks (`src/healthcare_sentiment/explainability/shap_explainer.py`)**:
   - Added optional `templates` and `conjunction` parameters to `summarize_word_attributions()`.
   - Added optional `legend_labels` parameter to `render_highlighted_words_html()` with HTML escaping.
3. **Localized Clinical Dashboard (`app/dashboard.py`)**:
   - Added the `ui_language` sidebar `st.selectbox` defaulting to `"en"`.
   - Localized page/main titles, sidebar controls, tab labels, Live Analyzer inputs/buttons/triage banners/sentiment labels/SHAP views, Sample Explorer filters/column headers, and Model Benchmarks headers/captions.
   - Added `_available_indic_fonts()` to select installed Indic-capable fonts cleanly for Matplotlib SHAP charts.
4. **Tests (`tests/test_i18n.py`, `tests/test_dashboard.py`)**:
   - Added 21 unit tests in `tests/test_i18n.py` verifying key parity, non-empty strings, format placeholder parity, `translate_label`, and SHAP localization hooks.
   - Added `test_dashboard_language_selector_switches_to_hindi` and `test_dashboard_language_selector_switches_to_odia` in `tests/test_dashboard.py`.

## Verification

- `python -m pytest tests/test_i18n.py -q`: **21 passed**
- `python -m pytest tests/test_dashboard.py -k "language_selector or empty_state or sample_explorer or simplified_shap or html_only or calibrated" -q`: **7 passed, 2 deselected**
- `python -m pytest tests/test_explainability.py -q`: **7 passed**
- `python -m ruff check app/i18n.py app/dashboard.py src/healthcare_sentiment/explainability/shap_explainer.py tests/test_i18n.py tests/test_dashboard.py`: **All checks passed!**

## Self-Check: PASSED

- Created/modified files verified on disk (`app/i18n.py`, `src/healthcare_sentiment/explainability/shap_explainer.py`, `app/dashboard.py`, `tests/test_i18n.py`, `tests/test_dashboard.py`).
- Implementation commit: `5aa0d8e`.
