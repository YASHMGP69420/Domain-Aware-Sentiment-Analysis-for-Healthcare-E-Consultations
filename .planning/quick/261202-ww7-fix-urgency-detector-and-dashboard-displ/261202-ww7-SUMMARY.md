---
phase: quick
plan: 261202-ww7
subsystem: urgency-and-dashboard
tags: [urgency, lexicon, dashboard, streamlit, css]
dependency_graph:
  requires: []
  provides:
    - Expanded _DEFAULT_LEXICON in UrgencyDetector
    - Urgency progress bar and situation indicator in dashboard
  affects:
    - src/healthcare_sentiment/urgency/detector.py
    - tests/test_urgency.py
    - app/dashboard.py
tech_stack:
  added: []
  patterns:
    - Ordered multi-word clinical phrase matching before single-word fallbacks
    - Inline CSS progress bar with score/percentage situation indicator
key_files:
  created: []
  modified:
    - src/healthcare_sentiment/urgency/detector.py
    - tests/test_urgency.py
    - app/dashboard.py
decisions:
  - Kept `dizziness` out of `_DEFAULT_LEXICON` to preserve `test_negation_prevents_false_critical` (`matched_flags == []`).
metrics:
  duration: 2 min
  completed_date: 2026-12-02
---

# Quick Task 261202-ww7: Fix Urgency Detector and Dashboard Display Summary

Expanded `_DEFAULT_LEXICON` in `UrgencyDetector` with common emergency and routine patient-reported phrases, and added an inline urgency progress bar and situation percentage indicator to the Streamlit dashboard's urgency banners.

## Tasks Completed

1. **Task 1: Expand `_DEFAULT_LEXICON` in `UrgencyDetector` and add unit tests**
   - Added 12 emergency phrases (`can't breathe`, `heart attack`, `stroke`, `heavy bleeding`, `coughing up blood`, `choking`, `passed out`, `overdose`, `severe pain`, `unbearable pain`, `emergency`, `ambulance`) with weights `>= 0.50`.
   - Added 8 routine symptom phrases (`headache`, `abdominal pain`, `stomach pain`, `diarrhea`, `rash`, `fatigue`, `cough`, `pain`) with weights `< 0.50`, ordered after specific multi-word phrases.
   - Added `test_expanded_emergency_phrases_classify_critical` and `test_expanded_routine_symptoms_classify_non_critical` in `tests/test_urgency.py`.
2. **Task 2: Add urgency-level progress bar and situation indicator to dashboard**
   - Added `.urgency-bar-track`, `.urgency-bar-fill-critical` (`#EF4444`), and `.urgency-bar-fill-normal` (`#14B8A6`) CSS classes in `app/dashboard.py`.
   - Rendered the urgency progress bar (`width: {urgency_pct}%`) and `{urgency.score:.2f} / 1.00 — {urgency_pct}%` situation indicator in both Critical and Non-Critical urgency banners while preserving all existing i18n keys.

## Verification

- `python -m pytest tests/test_urgency.py tests/test_pipeline.py -q`: 14 passed
- `python -m ruff check src/healthcare_sentiment/urgency/detector.py app/dashboard.py tests/test_urgency.py`: All checks passed!

## Deviations from Plan

None - plan executed exactly as written.

## Self-Check: PASSED
