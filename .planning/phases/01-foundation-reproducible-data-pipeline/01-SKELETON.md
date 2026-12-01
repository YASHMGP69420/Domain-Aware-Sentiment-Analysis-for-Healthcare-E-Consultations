# Walking Skeleton — Healthcare E-Consultation Sentiment & Explainability

**Phase:** 1
**Generated:** 2026-12-01

## Capability Proven End-to-End

> A clinician or researcher can run `python scripts/prepare_data.py --dataset sample --offline` on CPU to load, clean, deduplicate, and deterministically split `data/sample/sample_consultations.csv` (EN/HI/OR) into `data/processed/sample/{train,val}.{parquet,csv}` and `data/processed/sample/class_weights.json`.

## Architectural Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Package layout | Installable `src/healthcare_sentiment/` (`pyproject.toml`, PEP 621) + `requirements.txt` | Clean imports (`healthcare_sentiment.*`) across local CPU/GPU and Google Colab (`pip install -r requirements.txt`) (D-07). |
| Config & seeding | `configs/base.yaml` loaded via `yaml.safe_load()` + `set_seed(42)` | Centralizes `seed=42`, `max_length=128`, `val_size=0.2`, and dataset paths without hardcoded constants. |
| Preprocessing | `html.unescape()`, `<br />` normalization, casing & negation preservation, pre-split dedup | Preserves `dmis-lab/biobert-base-cased-v1.1` (`do_lower_case=False`) signal and prevents train/val leakage (D-03, D-04). |
| Data storage | Persisted Parquet + CSV splits and `y_train`-only `class_weights.json` in `data/processed/` | Guarantees Phases 2 and 4 evaluate on identical 80/20 stratified splits without recomputing weights on validation data (D-08). |
| Offline multilingual corpus | Committed UTF-8 `data/sample/sample_consultations.csv` (42 EN/HI/OR rows) | Enables CPU/offline demoability and CI testing without Kaggle credentials or GPU (D-05, D-06). |
| Test & lint tooling | `pytest` + `ruff` configured in `pyproject.toml` | Fast local verification (<10s) and consistent Python 3.12+ code style. |

## Stack Touched in Phase 1

- [x] Project scaffold (`pyproject.toml`, `requirements.txt`, `.gitignore`, `configs/base.yaml`, `ruff`, `pytest`)
- [x] Core config & deterministic seeding (`src/healthcare_sentiment/config.py`)
- [x] Data ingestion & preprocessing (`src/healthcare_sentiment/data/{loaders,preprocessing,splits}.py`)
- [x] Offline multilingual sample dataset (`data/sample/sample_consultations.csv`)
- [x] Documented local CLI run (`python scripts/prepare_data.py --dataset sample --offline`)

## Out of Scope (Deferred to Later Slices)

- PyTorch / HuggingFace `Trainer` fine-tuning of BioBERT (`Phase 2`)
- SHAP `PartitionExplainer` token-level attribution (`Phase 3`)
- Multi-model benchmarking (`BioBERT` vs `Bio_ClinicalBERT` vs `RoBERTa-base`) (`Phase 4`)
- Clinical urgency triage rules & `lingua` / `NLLB-200` multilingual translation (`Phase 5`)
- Interactive Streamlit clinical dashboard (`Phase 6`)

## Subsequent Slice Plan

Each later phase adds one vertical slice on top of this skeleton without altering its architectural decisions:

- Phase 2: Fine-tune BioBERT (`dmis-lab/biobert-base-cased-v1.1`) on `data/processed/` splits, evaluate metrics/plots, and run checkpoint inference.
- Phase 3: Wrap BioBERT predictions in word-level SHAP `PartitionExplainer` with `##` subword merging and CPU `max_evals` cap.
- Phase 4: Benchmark `BioBERT`, `Bio_ClinicalBERT`, and `RoBERTa-base` on the identical 3-class `data/processed/uci_drug_review/` split.
- Phase 5: Add independent Critical/Non-Critical urgency triage and EN/HI/OR Translate-then-Explain routing.
- Phase 6: Expose real-time analysis, urgency alerts, SHAP highlights, sample explorer, and benchmark charts in Streamlit.
