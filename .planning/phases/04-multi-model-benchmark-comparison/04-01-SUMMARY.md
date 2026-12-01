---
phase: 04-multi-model-benchmark-comparison
plan: 01
subsystem: modeling
tags: [benchmark, biobert, clinicalbert, roberta, roc-auc, confusion-matrix]

requires:
  - phase: 02-biobert-training-and-evaluation
    provides: WeightedTrainer, load_tokenized_splits, compute_classification_metrics
provides:
  - BENCHMARK_MODELS registry (BioBERT, Bio_ClinicalBERT, RoBERTa-base)
  - run_benchmark multi-model training/evaluation on identical splits
  - plot_overlaid_roc_curves and plot_side_by_side_confusion_matrices
  - scripts/benchmark.py CLI entrypoint
affects: [06-clinical-dashboard]

actuals:
  tokens: 4200
  tasks: 2
  commits: 2
plan_head_before: 6dcaecf0a560e558abae33d45cd2561defbf8da8
plan_head_after: 4f07587b6407650966913ef93343a6851bbae761

tech-stack:
  added: []
  patterns:
    - "Model-slugged checkpoint directories ({dataset}_{slug}) to prevent cross-model overwrites"
    - "Conditional do_lower_case kwarg passing (BERT models only, omitted for RoBERTa)"

key-files:
  created:
    - src/healthcare_sentiment/models/benchmark.py
    - scripts/benchmark.py
    - tests/test_benchmark.py
  modified: []

key-decisions:
  - "Omitted warmup_ratio from TrainingArguments in benchmark.py for transformers v5 compatibility"
  - "Used Agg backend and interpolated macro-average ROC curves onto 100 FPR points"

patterns-established:
  - "Benchmark artifacts exported to {reports_dir}/{dataset}_benchmark/ (benchmark_metrics.json, overlaid_roc_auc.png, confusion_matrices.png)"

requirements-completed: [BENCH-01, BENCH-02]

coverage:
  - id: D1
    description: "Side-by-side 3-class benchmark of BioBERT, Bio_ClinicalBERT, and RoBERTa-base on identical splits with native tokenizers"
    requirement: "BENCH-01"
    verification:
      - kind: unit
        ref: "tests/test_benchmark.py#test_run_benchmark_identical_split"
        status: pass
    human_judgment: false
  - id: D2
    description: "Export benchmark_metrics.json, overlaid macro-average ROC-AUC curves PNG, and 1x3 confusion matrix PNG"
    requirement: "BENCH-02"
    verification:
      - kind: unit
        ref: "tests/test_benchmark.py#test_benchmark_exports_and_plots"
        status: pass
    human_judgment: false

duration: 4min
completed: 2026-12-01
status: complete
---

# Phase 04 Plan 01: Multi-Model Benchmark Comparison Summary

**Side-by-side 3-class benchmark pipeline for BioBERT, Bio_ClinicalBERT, and RoBERTa-base with overlaid macro-average ROC-AUC and 1x3 confusion matrix exports**

## Performance

- **Duration:** 4 min
- **Started:** 2026-12-01T18:19:33Z
- **Completed:** 2026-12-01T18:23:30Z
- **Tasks:** 2
- **Files modified:** 3

## Accomplishments
- Implemented `src/healthcare_sentiment/models/benchmark.py` with `BENCHMARK_MODELS`, `run_benchmark`, `plot_overlaid_roc_curves`, and `plot_side_by_side_confusion_matrices`.
- Implemented `scripts/benchmark.py` CLI supporting `--dataset`, `--config`, `--fast-dev`, `--epochs`, and `--models`.
- Added offline unit/integration tests in `tests/test_benchmark.py` verifying native tokenizer loading, distinct checkpoint directories, and comparative plot exports.

## Task Commits

1. **Task 1: Implement multi-model benchmark module, CLI, and offline tests** - `ebcaede` (feat)
2. **Task 2: Full test suite, linter, and CLI smoke verification** - `4f07587` (style)

## Files Created/Modified
- `src/healthcare_sentiment/models/benchmark.py` - Multi-model benchmark runner and comparative plotters
- `scripts/benchmark.py` - CLI entrypoint for running benchmarks
- `tests/test_benchmark.py` - Offline unit and integration tests for BENCH-01 and BENCH-02

## Decisions Made
- Omitted `warmup_ratio` from `TrainingArguments` in `benchmark.py` because `transformers` v5 raises `TypeError: TrainingArguments.__init__() got an unexpected keyword argument 'warmup_ratio'`.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Removed unsupported `warmup_ratio` kwarg from `TrainingArguments`**
- **Found during:** Task 1 (`test_run_benchmark_identical_split`)
- **Issue:** `transformers` v5 `TrainingArguments.__init__()` rejected `warmup_ratio`
- **Fix:** Removed `warmup_ratio=run_cfg.warmup_ratio` from `TrainingArguments` in `src/healthcare_sentiment/models/benchmark.py`
- **Files modified:** `src/healthcare_sentiment/models/benchmark.py`
- **Verification:** `python -m pytest tests/test_benchmark.py -v --tb=short` passed (2 passed)
- **Committed in:** `ebcaede`

---

**Total deviations:** 1 auto-fixed (1 bug)
**Impact on plan:** Necessary for `transformers` v5 compatibility. No scope creep.

## Issues Encountered
None

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- Phase 04 Plan 01 complete; `benchmark_metrics.json` and comparative plots ready for Phase 06 dashboard integration.

## Self-Check: PASSED
- `src/healthcare_sentiment/models/benchmark.py`: FOUND
- `scripts/benchmark.py`: FOUND
- `tests/test_benchmark.py`: FOUND
- `ebcaede`, `4f07587`: FOUND

---
*Phase: 04-multi-model-benchmark-comparison*
*Completed: 2026-12-01*
