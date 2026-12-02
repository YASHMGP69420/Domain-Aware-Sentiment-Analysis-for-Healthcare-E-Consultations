---
phase: quick-261202-wz7
plan: 01
subsystem: explainability
tags: [shap, wordpiece, subword-merging]
provides:
  - "Whole-word SHAP attribution merging for both ## WordPiece and shap.maskers.Text decoded subwords"
affects: [src/healthcare_sentiment/explainability/shap_explainer.py, tests/test_explainability.py]
key-files:
  created: []
  modified:
    - src/healthcare_sentiment/explainability/shap_explainer.py
    - tests/test_explainability.py
status: complete
completed: 2026-12-02
---

# Quick Task 261202-wz7: Fix SHAP Word Merging Summary

**Updated `merge_wordpiece_attributions` to merge both `##` WordPiece tokens and `shap.maskers.Text` decoded subword fragments into whole words with stripped whitespace.**

## Changes Made

- **`src/healthcare_sentiment/explainability/shap_explainer.py`**: Updated `merge_wordpiece_attributions` to detect whitespace word boundaries (`has_whitespace_boundaries`) and track `prev_had_trailing_space` so `shap.maskers.Text` decoded subword fragments (e.g. `["is ", "v", "agi", "chy ", "it"]`) merge into whole words (`["is", "vagichy", "it"]`) while preserving raw `##` WordPiece merging.
- **`tests/test_explainability.py`**: Added `test_merge_wordpiece_attributions_merges_decoded_subwords_without_hashes` and `test_merge_wordpiece_attributions_handles_mixed_spaces_and_specials`.

## Verification

- `python -m pytest tests/test_explainability.py -q`: 9 passed in 19.67s
- `python -m ruff check src/healthcare_sentiment/explainability/shap_explainer.py tests/test_explainability.py`: All checks passed!

## Self-Check: PASSED
