---
phase: 03-shap-token-level-explainability
plan: 01
subsystem: explainability
tags: [shap, xai, wordpiece, transformers, biobert, cli]
requires: [02-02]
provides:
  - SentimentExplainer
  - merge_wordpiece_attributions
  - scripts/explain.py
affects: [04-multilingual-pipeline, 05-clinical-urgency-triage, 06-interactive-clinical-dashboard]
tech-stack:
  added: [shap>=0.50,<1, scipy>=1.14,<2]
  patterns: [PartitionExplainer via transformers.pipeline(top_k=None), additive ## WordPiece merging, CPU max_evals capping]
key-files:
  created:
    - src/healthcare_sentiment/explainability/__init__.py
    - src/healthcare_sentiment/explainability/shap_explainer.py
    - scripts/explain.py
    - tests/test_explainability.py
  modified:
    - pyproject.toml
    - requirements.txt
decisions:
  - "Wrapped SentimentPredictor in transformers.pipeline('text-classification', ..., top_k=None) for shap.Explainer PartitionExplainer compatibility"
  - "Merged ## WordPiece subwords additively into whole words while filtering special and whitespace-only tokens"
  - "Capped CPU max_evals at default_cpu_max_evals=150 for responsive local execution"
metrics:
  duration: 4 min
  completed: 2026-12-01
status: complete
commits: 2
plan_head_before: 976abb3f75b8d6d4ecbe4e64e38a5a8867eed4b4
plan_head_after: 5393afa
---

# Phase 03 Plan 01: SHAP Token-Level Explainability Summary

**Word-level SHAP `PartitionExplainer` wrapper (`SentimentExplainer`) with additive `##` WordPiece subword merging, CPU `max_evals` capping, and CLI entrypoint (`scripts/explain.py`).**

## Performance

- **Duration:** 4 min
- **Tasks:** 2
- **Files:** 6

## Accomplishments

- Added `shap>=0.50,<1` and `scipy>=1.14,<2` to `pyproject.toml` and `requirements.txt` and installed `shap-0.54.1`.
- Implemented `merge_wordpiece_attributions` and `SentimentExplainer` in `src/healthcare_sentiment/explainability/shap_explainer.py`, returning both structured whole-word attributions and `shap.plots.text(..., display=False)` HTML.
- Added `scripts/explain.py` CLI supporting `--checkpoint`, `--text`, `--max-evals`, `--max-length`, `--device`, and `--output-html`.
- Added offline unit tests in `tests/test_explainability.py` using a tiny `BertConfig` + `WordPiece` checkpoint (`32 passed` across the full test suite, `ruff check` clean).

## Task Commits

1. **Task 1: SentimentExplainer, WordPiece merging, and offline unit tests** — `98ea5e6`
2. **Task 2: scripts/explain.py CLI and full test + lint verification** — `5393afa`

## Deviations from Plan

None - plan executed as written. (Added `[MASK]` token to the dummy WordPiece test vocabulary in `tests/test_explainability.py` so `shap.PartitionExplainer` masking resolves within embedding bounds.)

## Self-Check: PASSED
