# Phase 4: Multi-Model Benchmark Comparison - Research

**Researched:** 2026-12-01
**Domain:** Multi-model NLP benchmarking (BioBERT, Bio_ClinicalBERT, RoBERTa-base) with comparative metrics & visualizations
**Confidence:** HIGH

## Summary

Phase 4 (`BENCH-01`, `BENCH-02`) extends the existing Phase 2 training and evaluation pipeline (`src/healthcare_sentiment/models/biobert.py`, `trainer.py`, `evaluate.py`) to benchmark three transformer architectures—`dmis-lab/biobert-base-cased-v1.1` (BioBERT), `emilyalsentzer/Bio_ClinicalBERT` (Bio_ClinicalBERT), and `FacebookAI/roberta-base` (RoBERTa-base)—side-by-side on the identical 3-class validation split (`data/processed/<dataset>/val.parquet`), with each model using its own native tokenizer.

The existing codebase already provides deterministic stratified splits (`train.parquet`, `val.parquet`), `class_weights.json`, `WeightedTrainer` (`transformers.Trainer` with class-weighted `CrossEntropyLoss`), and `compute_classification_metrics(...)`. The main gaps to bridge are: (1) a model registry and benchmark runner (`src/healthcare_sentiment/models/benchmark.py` + `scripts/benchmark.py`) that iterates over all three models using `dataclasses.replace(config, model_name=...)` and model-specific output directories, (2) careful tokenizer loading so `FacebookAI/roberta-base` (byte-level BPE) does not receive BERT-specific `do_lower_case` kwargs, and (3) comparative export functions producing `benchmark_metrics.json`, overlaid macro-average ROC-AUC curves, and side-by-side 1×3 confusion matrix heatmaps.

**Primary recommendation:** Build `src/healthcare_sentiment/models/benchmark.py` and `scripts/benchmark.py` reusing `load_tokenized_splits`, `WeightedTrainer`, and `compute_classification_metrics`, with `--fast-dev` support for CPU smoke runs and synthetic/mocked unit tests in `tests/test_benchmark.py`.

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| BENCH-01 | User can run a side-by-side benchmark of `BioBERT`, `Bio_ClinicalBERT`, and `RoBERTa-base` on the identical 3-class split using each model's native tokenizer. | `load_tokenized_splits` reads the same `train.parquet` / `val.parquet` per model and tokenizes with each model's `AutoTokenizer.from_pretrained(model_id)` (`max_length=128`). |
| BENCH-02 | Benchmark runner exports comparative `benchmark_metrics.json`, overlaid ROC-AUC curves, and confusion matrix plots. | `compute_classification_metrics` provides per-model metrics; new `plot_overlaid_roc_curves` (macro-averaged TPR/FPR per model) and `plot_side_by_side_confusion_matrices` (1×3 `sns.heatmap` subplots) export comparative PNGs alongside `benchmark_metrics.json`. |
</phase_requirements>

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Model registry & per-model fine-tuning | `src/healthcare_sentiment/models/benchmark.py` | `trainer.py`, `biobert.py` | Orchestrates identical-split training/evaluation across 3 HuggingFace backbones |
| Comparative metrics & plots | `src/healthcare_sentiment/models/evaluate.py` (or `benchmark.py`) | `matplotlib`, `seaborn`, `sklearn.metrics` | Computes macro ROC curves and renders 1×3 confusion matrices |
| CLI entrypoint | `scripts/benchmark.py` | `config.py` (`load_train_config`) | Parses `--dataset`, `--config`, `--fast-dev`, `--epochs`, `--models` |

## Standard Stack

All required libraries are already installed and verified in the project environment:
- `transformers` (`5.24.1`): `AutoTokenizer`, `AutoModelForSequenceClassification`, `Trainer`, `TrainingArguments`
- `torch` (`2.15.0`): `torch.float32` model loading, `optim="adamw_torch"`
- `scikit-learn` (`1.9.1`): `roc_curve`, `auc`, `confusion_matrix`, `accuracy_score`, `precision_recall_fscore_support`
- `matplotlib` (`3.11.2`) + `seaborn` (`0.13.2`): `Agg` backend PNG export for overlaid ROC-AUC curves and 1×3 confusion matrix heatmaps

## Architecture Patterns

### Model Registry
Define a canonical mapping in `src/healthcare_sentiment/models/benchmark.py`:
```python
BENCHMARK_MODELS: dict[str, dict[str, Any]] = {
    "biobert": {
        "display_name": "BioBERT",
        "model_id": "dmis-lab/biobert-base-cased-v1.1",
        "do_lower_case": False,
    },
    "bio_clinicalbert": {
        "display_name": "Bio_ClinicalBERT",
        "model_id": "emilyalsentzer/Bio_ClinicalBERT",
        "do_lower_case": False,
    },
    "roberta_base": {
        "display_name": "RoBERTa-base",
        "model_id": "FacebookAI/roberta-base",
        "do_lower_case": None,  # Byte-level BPE; do not pass do_lower_case
    },
}
```

### Overlaid Macro-Average ROC-AUC Curve
For 3-class sentiment (`Negative`, `Neutral`, `Positive`), plotting 3 classes × 3 models (9 curves) on one axis is unreadable. Instead, compute the **macro-average ROC curve** per model:
1. For each class `c` in `0..num_classes-1` where `binary_true = (y_true == c)` has both classes present, compute `fpr_c, tpr_c, _ = roc_curve(binary_true, y_prob[:, c])`.
2. Interpolate each `tpr_c` onto a common `mean_fpr = np.linspace(0.0, 1.0, 100)` grid via `np.interp(mean_fpr, fpr_c, tpr_c)` (with `mean_tpr[0] = 0.0`, `mean_tpr[-1] = 1.0`).
3. Average across present classes: `mean_tpr = np.mean(tprs, axis=0)` and compute `macro_auc = auc(mean_fpr, mean_tpr)`.
4. Plot one curve per model (`BioBERT`, `Bio_ClinicalBERT`, `RoBERTa-base`) on the same `ax` with `label=f"{display_name} (Macro AUC = {macro_auc:.3f})"`.

### Side-by-Side Confusion Matrices
Use `fig, axes = plt.subplots(1, len(model_results), figsize=(5 * len(model_results), 4.5))` (handling `len == 1` by wrapping `axes = [axes]`). Render each model's confusion matrix with `sns.heatmap(..., annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names, ax=ax)` and title `f"{display_name}\nAcc={acc:.3f} | F1={macro_f1:.3f}"`.

## Common Pitfalls

### Pitfall 1: Passing `do_lower_case` to RoBERTa-base
**What goes wrong:** `FacebookAI/roberta-base` uses `RobertaTokenizerFast` (byte-level BPE), not WordPiece. Passing `do_lower_case=False` can emit warnings or unexpected behavior.
**How to avoid:** Only pass `do_lower_case` to `AutoTokenizer.from_pretrained(...)` when `do_lower_case is not None`.

### Pitfall 2: Overwriting Checkpoints Across Models
**What goes wrong:** `train_biobert` currently writes to `Path(config.output_dir) / f"{dataset_name}_biobert"`. Running 3 models without distinct subdirectories overwrites checkpoints.
**How to avoid:** Save each model's checkpoint to `Path(config.output_dir) / f"{dataset_name}_{model_slug}"` and per-model reports to `Path(config.reports_dir) / f"{dataset_name}_{model_slug}"`, with comparative artifacts at `Path(config.reports_dir) / f"{dataset_name}_benchmark"`.

### Pitfall 3: Slow/Network-Dependent Tests
**What goes wrong:** Downloading 3×400MB+ models during `pytest` fails offline or times out.
**How to avoid:** Keep `tests/test_benchmark.py` fast and offline by testing `plot_overlaid_roc_curves`, `plot_side_by_side_confusion_matrices`, and `run_benchmark` with synthetic arrays and mocked/tiny `Trainer` stubs.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | `pytest` (`9.2.0`) |
| Config file | `pyproject.toml` |
| Quick run command | `pytest tests/test_benchmark.py -q` |
| Full suite command | `pytest -q` |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| BENCH-01 | Side-by-side benchmark runs BioBERT, Bio_ClinicalBERT, RoBERTa-base on identical split with native tokenizers | unit (mocked trainer) | `pytest tests/test_benchmark.py::test_run_benchmark_identical_split -x` | ❌ Wave 0 |
| BENCH-02 | Exports `benchmark_metrics.json`, overlaid ROC-AUC PNG, and side-by-side CM PNG | unit | `pytest tests/test_benchmark.py::test_benchmark_exports_and_plots -x` | ❌ Wave 0 |

### Sampling Rate
- **Per task commit:** `pytest tests/test_benchmark.py -q`
- **Per wave merge:** `pytest -q`
- **Phase gate:** Full suite green before `/gsd-verify-work`

### Wave 0 Gaps
- [ ] `tests/test_benchmark.py` — covers `BENCH-01` and `BENCH-02`

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — all packages already installed and used in Phase 2
- Architecture: HIGH — directly extends `biobert.py`, `trainer.py`, `evaluate.py`
- Pitfalls: HIGH — RoBERTa tokenizer and checkpoint path collisions identified from codebase inspection

**Research date:** 2026-12-01
**Valid until:** 2026-12-31
