---
phase: 01-foundation-reproducible-data-pipeline
plan: 01
subsystem: data-pipeline
tags: [python, pandas, scikit-learn, pyyaml, pyarrow, pytest, ruff, multilingual]

requires: []
provides:
  - "Installable healthcare_sentiment Python 3.12+ package (src/ layout)"
  - "YAML configuration loader (yaml.safe_load) and deterministic seeding (seed=42)"
  - "Transformer-safe text cleaning, rating mapping, and pre-split deduplication"
  - "42-row UTF-8 EN/HI/OR offline sample_consultations.csv dataset"
  - "Deterministic 80/20 stratified splitting and y_train-only balanced class weights"
  - "CLI entrypoint scripts/prepare_data.py (--dataset sample --offline)"
  - "Wave 0 pytest fixtures and 14 passing unit tests"
affects: [01-02, 02-biobert-sentiment-evaluation, 03-shap-explainability, 04-benchmark-comparison, 05-urgency-multilingual, 06-clinical-dashboard]

actuals:
  tokens: 8829
  tasks: 3
  commits: 2
  plan_head_before: c0028b751961a95b82a572416dea9b894c729463
  plan_head_after: f0829de176afc8e149e90f7dbfc8c3886169f9b6

tech-stack:
  added: [pandas, scikit-learn, pyyaml, kagglehub, datasets, pyarrow, pytest, ruff]
  patterns:
    - "src/healthcare_sentiment/ PEP 621 editable package with configs/base.yaml"
    - "Pre-split HTML unescaping and exact-text deduplication preserving casing and negations"
    - "Deterministic stratified 80/20 split with disjoint clean_text assertion and y_train-only class_weights.json"

key-files:
  created:
    - pyproject.toml
    - requirements.txt
    - .gitignore
    - configs/base.yaml
    - data/sample/sample_consultations.csv
    - src/healthcare_sentiment/__init__.py
    - src/healthcare_sentiment/config.py
    - src/healthcare_sentiment/data/__init__.py
    - src/healthcare_sentiment/data/preprocessing.py
    - src/healthcare_sentiment/data/loaders.py
    - src/healthcare_sentiment/data/splits.py
    - scripts/prepare_data.py
    - tests/conftest.py
    - tests/test_config.py
    - tests/test_preprocessing.py
    - tests/test_sample_dataset.py
    - tests/test_splits.py
  modified: []

key-decisions:
  - "Used DataConfig dataclass with yaml.safe_load() for configs/base.yaml (T-01-01)"
  - "Persisted both Parquet and CSV splits alongside class_weights.json and metadata.json in data/processed/sample/"
  - "Curated 42 unique EN/HI/OR rows in data/sample/sample_consultations.csv (14 per language) with Critical/Non-Critical urgency and clinical negation cases"

patterns-established:
  - "Transformer-safe preprocessing: html.unescape() + <br /> normalization without lowercasing"
  - "UTF-8 explicit encoding on all CSV/JSON/YAML I/O for Windows compatibility"
  - "Privacy-safe logging: log counts and distributions only, never raw patient text (T-01-02)"

requirements-completed: [DATA-01, DATA-02, DATA-03]

coverage:
  - id: D1
    description: "Installable healthcare_sentiment package with YAML config (yaml.safe_load) and deterministic seeding (seed=42)"
    requirement: DATA-02
    verification:
      - kind: unit
        ref: "tests/test_config.py"
        status: pass
    human_judgment: false
  - id: D2
    description: "Transformer-safe preprocessing (HTML unescape, <br /> removal, casing/negation preservation, pre-split deduplication)"
    requirement: DATA-01
    verification:
      - kind: unit
        ref: "tests/test_preprocessing.py"
        status: pass
    human_judgment: false
  - id: D3
    description: "Offline 42-row EN/HI/OR sample_consultations.csv dataset and CPU CLI pipeline"
    requirement: DATA-02
    verification:
      - kind: unit
        ref: "tests/test_sample_dataset.py"
        status: pass
      - kind: integration
        ref: "python scripts/prepare_data.py --dataset sample --offline"
        status: pass
    human_judgment: false
  - id: D4
    description: "Deterministic 80/20 stratified splits with zero text overlap and y_train-only class_weights.json"
    requirement: DATA-03
    verification:
      - kind: unit
        ref: "tests/test_splits.py"
        status: pass
    human_judgment: false

duration: 6min
completed: 2026-12-01
status: complete
---

# Phase 01 Plan 01: Foundation & Offline Data Pipeline Tracer Summary

**Installable `healthcare_sentiment` Python package, YAML config/seeding, transformer-safe preprocessing, 42-row EN/HI/OR offline sample corpus, deterministic 80/20 stratified splits, and 14 passing Wave 0 unit tests**

## Performance

- **Duration:** 6 min
- **Started:** 2026-12-01T22:14:11+05:30
- **Completed:** 2026-12-01T22:20:41+05:30
- **Tasks:** 3 (Task 1 human-verified prior to dispatch; Task 2 & Task 3 executed)
- **Files modified:** 19 created

## Accomplishments
- User approved the 8 PyPI dependencies (`pandas`, `scikit-learn`, `pyyaml`, `kagglehub`, `datasets`, `pyarrow`, `pytest`, `ruff`) in Task 1 and `pip install -e ".[dev]"` succeeded cleanly.
- Built the `src/healthcare_sentiment/` package with `configs/base.yaml`, `config.py` (`yaml.safe_load` + `set_seed(42)`), `preprocessing.py` (`html.unescape`, `<br />` stripping, casing/negation preservation, pre-split deduplication), `loaders.py` (UTF-8 sample loader), `splits.py` (deterministic 80/20 stratified split + `y_train`-only `class_weights.json`), and `scripts/prepare_data.py`.
- Created the 42-row UTF-8 `data/sample/sample_consultations.csv` (14 EN, 14 HI Devanagari, 14 OR Odia) and verified `python scripts/prepare_data.py --dataset sample --offline` produces `train.parquet`, `val.parquet`, `train.csv`, `val.csv`, `class_weights.json`, and `metadata.json` in `data/processed/sample/` (33 train / 9 val).
- Added Wave 0 fixtures (`tests/conftest.py`) and 14 passing unit tests across `test_config.py`, `test_preprocessing.py`, `test_sample_dataset.py`, and `test_splits.py` with zero `ruff check` issues.

## Task Commits

1. **Task 1: Verify PyPI package legitimacy before installation** - Approved by user (no code commit)
2. **Task 2: End-to-end offline sample data pipeline tracer** - `e6d517a` (feat)
3. **Task 3: Add Wave 0 fixtures and core unit tests** - `f0829de` (test)

## Files Created/Modified
- `pyproject.toml` - PEP 621 package metadata (`src/` layout), dependencies, pytest and ruff configuration
- `requirements.txt` - Colab-compatible runtime dependencies
- `.gitignore` - Ignores `data/raw/*`, `data/processed/*` (preserving `.gitkeep`), caches, and artifacts
- `configs/base.yaml` - Shared defaults (`seed=42`, `max_length=128`, `do_lower_case=false`, `val_size=0.2`, `uci_subset_size=24000`)
- `data/sample/sample_consultations.csv` - 42 curated EN/HI/OR e-consultations with sentiment, urgency, negation, and mixed-sentiment cases
- `data/raw/.gitkeep`, `data/processed/.gitkeep` - Tracked directory placeholders
- `src/healthcare_sentiment/__init__.py` - Package version and public config exports
- `src/healthcare_sentiment/config.py` - `DataConfig`, `load_config()` (`yaml.safe_load`), `set_seed()`
- `src/healthcare_sentiment/data/__init__.py` - Public data module exports
- `src/healthcare_sentiment/data/preprocessing.py` - `LABEL_MAP`, `clean_text()`, `map_uci_rating_to_sentiment()`, `deduplicate_df()`, `preprocess_dataframe()`
- `src/healthcare_sentiment/data/loaders.py` - `load_sample_consultations()` with UTF-8 encoding and schema validation
- `src/healthcare_sentiment/data/splits.py` - `stratified_split()`, `compute_balanced_class_weights()`, `save_processed()`
- `scripts/prepare_data.py` - Offline sample CLI entrypoint
- `tests/conftest.py` - Synthetic DataFrame fixtures for preprocessing and splitting tests
- `tests/test_config.py`, `tests/test_preprocessing.py`, `tests/test_sample_dataset.py`, `tests/test_splits.py` - 14 unit tests

## Decisions Made
- Used `DataConfig` dataclass in `config.py` directly exposing `seed`, `max_length`, `val_size`, and `uci_subset_size` parsed from `configs/base.yaml` via `yaml.safe_load()`.
- Passed explicit `encoding="utf-8"` on all CSV/JSON/YAML reads and writes to prevent Windows `cp1252` encoding errors on Hindi/Odia text.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

- `ruff check` initially flagged an E501 line-length violation (>100 chars) in `src/healthcare_sentiment/data/splits.py`; wrapped the dict comprehensions and re-verified both `pytest` (14 passed) and `ruff check` (All checks passed!).

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- Package skeleton, offline sample pipeline, and Wave 0 test suite are complete and verified.
- Ready for Plan `01-02` (remote UCI Drug Review 24K stratified subset and Cleveland Clinic binary loaders + `tests/test_loaders.py`).

## Self-Check: PASSED
