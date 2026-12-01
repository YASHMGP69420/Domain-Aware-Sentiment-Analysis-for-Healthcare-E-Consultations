---
phase: 01-foundation-reproducible-data-pipeline
plan: 02
subsystem: data-pipeline
tags: [python, pandas, scikit-learn, kagglehub, datasets, pytest, ruff]

requires:
  - phase: 01-foundation-reproducible-data-pipeline
    provides: "Package skeleton, DataConfig/set_seed, transformer-safe preprocessing, offline sample dataset, and stratified_split/save_processed"
provides:
  - "UCI Drug Review 3-class loader (1-4 Negative, 5-6 Neutral, 7-10 Positive) with pre-subsetting deduplication and 24K stratified default + --full override"
  - "Cleveland Clinic binary feedback loader with column alias normalization and offline sample fallback"
  - "Full scripts/prepare_data.py CLI supporting --dataset {sample,uci_drug_review,cleveland_clinic,all}, --full, --offline, --local-path"
  - "6 unit tests in tests/test_loaders.py (20 total passing tests across Phase 1)"
affects: [02-biobert-sentiment-evaluation, 03-shap-explainability, 04-benchmark-comparison]

actuals:
  tokens: 5544
  tasks: 2
  commits: 2
  plan_head_before: a2a324d9e499badfea66aa0d07ef60494ac55ec1
  plan_head_after: 4b995d785ded56d855d7a6e098859f280478a426

tech-stack:
  added: []
  patterns:
    - "Schema alias resolution (_resolve_text_and_label_columns) with strict numeric/categorical validation (T-01-04)"
    - "Pre-subsetting HTML unescape and exact-text deduplication before deterministic 24K stratified sampling"
    - "Graceful offline and remote-failure fallback to curated EN/HI/OR sample_consultations.csv"

key-files:
  created:
    - tests/test_loaders.py
  modified:
    - src/healthcare_sentiment/data/loaders.py
    - src/healthcare_sentiment/data/__init__.py
    - scripts/prepare_data.py

key-decisions:
  - "Validated UCI ratings strictly within [1, 10] and raised ValueError on malformed schemas (T-01-04)"
  - "Applied preprocess_dataframe() deduplication prior to stratified 24K subsetting so duplicates never inflate or leak across splits"
  - "Excluded Neutral rows when falling back to sample_consultations.csv for binary Cleveland Clinic mode"

patterns-established:
  - "Uniform local-path, raw_dir, KaggleHub, HuggingFace, and offline-sample fallback chain for clinical corpora"
  - "Privacy-safe loader logging: log dataset name, row count, and class counts only (T-01-05)"

requirements-completed: [DATA-01, DATA-03]

coverage:
  - id: D1
    description: "UCI Drug Review 3-class loader (1-4 Negative, 5-6 Neutral, 7-10 Positive) with pre-subsetting deduplication, 24K stratified subset default, and --full flag"
    requirement: DATA-01
    verification:
      - kind: unit
        ref: "tests/test_loaders.py#test_uci_rating_mapping_and_cleaning"
        status: pass
      - kind: unit
        ref: "tests/test_loaders.py#test_uci_stratified_subsetting_and_full_mode"
        status: pass
    human_judgment: false
  - id: D2
    description: "Cleveland Clinic binary feedback loader with column alias normalization and graceful offline fallback"
    requirement: DATA-03
    verification:
      - kind: unit
        ref: "tests/test_loaders.py#test_cleveland_clinic_column_alias_normalization"
        status: pass
      - kind: unit
        ref: "tests/test_loaders.py#test_loaders_offline_and_remote_failure_fallback"
        status: pass
    human_judgment: false
  - id: D3
    description: "Full CLI pipeline (--dataset all --offline) and Phase 1 pytest + ruff verification gate"
    requirement: DATA-01
    verification:
      - kind: integration
        ref: "python scripts/prepare_data.py --dataset all --offline"
        status: pass
      - kind: unit
        ref: "python -m pytest tests/ -v --tb=short"
        status: pass
    human_judgment: false

duration: 3min
completed: 2026-12-01
status: complete
---

# Phase 01 Plan 02: UCI Drug Review & Cleveland Clinic Loaders Summary

**UCI Drug Review (3-class, 24K stratified subset + `--full`) and Cleveland Clinic (binary + column alias normalization + offline fallback) loaders wired into `scripts/prepare_data.py` with 20 passing Phase 1 unit tests and clean `ruff` lint**

## Performance

- **Duration:** 3 min
- **Started:** 2026-12-01T22:22:48+05:30
- **Completed:** 2026-12-01T22:25:05+05:30
- **Tasks:** 2
- **Files modified:** 4 (1 created, 3 modified)

## Accomplishments
- Extended `src/healthcare_sentiment/data/loaders.py` with `load_uci_drug_review()`, `load_cleveland_clinic()`, `_resolve_text_and_label_columns()`, and `_normalize_binary_labels()`, enforcing schema/rating validation (T-01-04) and privacy-safe logging (T-01-05).
- Updated `scripts/prepare_data.py` to support `--dataset {sample,uci_drug_review,cleveland_clinic,all}`, `--full`, `--offline`, and `--local-path`, persisting deterministic splits and `y_train`-only `class_weights.json` under `data/processed/<dataset_name>/`.
- Added 6 unit tests in `tests/test_loaders.py` covering UCI 1-4/5-6/7-10 rating mapping, pre-subsetting deduplication + deterministic 24K stratified subsetting vs `full=True`, Cleveland Clinic alias normalization, local CSV loading, and offline/remote-failure fallbacks.
- Verified full Phase 1 gate: 20/20 `pytest` tests passed, `ruff check src tests scripts` passed with 0 errors, and `scripts/prepare_data.py --dataset all --offline` + `--dataset sample --offline` succeeded on CPU.

## Task Commits

Each task was committed atomically:

1. **Task 1: Implement UCI Drug Review and Cleveland Clinic loaders and wire CLI** - `27568ba` (feat)
2. **Task 2: Add loader unit tests and run full Phase 1 verification gate** - `4b995d7` (test)

## Files Created/Modified
- `src/healthcare_sentiment/data/loaders.py` - Added `load_uci_drug_review`, `load_cleveland_clinic`, `_resolve_text_and_label_columns`, `_normalize_binary_labels`, and offline/remote fallback helpers
- `src/healthcare_sentiment/data/__init__.py` - Exported `load_uci_drug_review` and `load_cleveland_clinic`
- `scripts/prepare_data.py` - Added `--dataset {sample,uci_drug_review,cleveland_clinic,all}`, `--full`, and `--local-path` CLI dispatch
- `tests/test_loaders.py` - Added 6 unit tests for UCI mapping, stratified subsetting, Cleveland Clinic normalization, and offline fallback

## Decisions Made
- Validated UCI ratings strictly within `[1, 10]` and raised `ValueError` on out-of-bounds or non-numeric ratings (T-01-04).
- Ran `preprocess_dataframe()` deduplication before stratified `uci_subset_size` sampling so duplicate reviews cannot distort subset stratification or leak across splits.
- Excluded `Neutral` rows when falling back to `sample_consultations.csv` for binary `cleveland_clinic` mode so binary `{0, 1}` semantics remain consistent.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- Phase 1 data pipeline (`DATA-01`, `DATA-02`, `DATA-03`) is complete and verified across all 20 unit tests and offline CLI runs.
- Ready for Phase 2 (`02-biobert-sentiment-evaluation`: BioBERT fine-tuning, evaluation metrics, and checkpoint persistence).

## Self-Check: PASSED

---
*Phase: 01-foundation-reproducible-data-pipeline*
*Completed: 2026-12-01*
