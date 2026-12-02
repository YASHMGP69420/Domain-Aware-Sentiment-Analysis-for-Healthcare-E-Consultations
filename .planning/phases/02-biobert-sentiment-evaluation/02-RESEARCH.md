# Phase 2: BioBERT Sentiment & Evaluation - Research

**Researched:** 2026-12-01
**Domain:** Biomedical Transformer Fine-Tuning (`dmis-lab/biobert-base-cased-v1.1`), Clinical Evaluation Metrics, Checkpoint Inference
**Confidence:** HIGH

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- **D-01:** Keep full 3-epoch defaults (`lr=2e-5`, `batch_size=16`, `epochs=3`, `max_length=128`) in config, and provide `--fast-dev` / `--max-steps` / `--epochs` CLI overrides so local CPU smoke tests complete in seconds while Colab GPU runs use full defaults.
- **D-02:** Auto-detect CUDA / MPS / CPU device placement, enabling `fp16` (or `bf16` if supported) on CUDA GPUs and explicit `dtype=torch.float32` on CPU.
- **D-03:** Load `data/processed/<dataset>/class_weights.json` by default during training to apply weighted `CrossEntropyLoss` (preventing Neutral-class collapse on 6:1 skew), with an `--unweighted` flag to disable.
- **D-04:** Select and save the best checkpoint per epoch using `metric_for_best_model="macro_f1"` (`load_best_model_at_end=True`).
- **D-05:** Save best model + tokenizer checkpoints to `artifacts/models/<dataset>_biobert/` and evaluation outputs (`metrics.json`, `roc_curve.png`, `confusion_matrix.png`, `training_history.json`) to `artifacts/reports/<dataset>_biobert/`.
- **D-06:** Provide a reusable `SentimentPredictor` class (returning predicted label, confidence score, and per-class probability dict) plus `scripts/predict.py` supporting `--text` and `--input-csv`.
- **D-07:** Keep Phase 2 focused on a minimum working prototype — avoid over-engineering extra features; ensure end-to-end training, evaluation, and checkpoint inference work cleanly on both CPU (fast-dev) and GPU.

### the agent's Discretion
- Exact `transformers` v5 `Trainer` subclassing for weighted loss, Matplotlib/Seaborn styling for ROC/CM plots, and unit test mocking strategy so CI/local `pytest` runs fast without downloading 440MB BioBERT weights on every test run.

### Deferred Ideas (OUT OF SCOPE)
None — discussion stayed within phase scope.
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| SENT-01 | User can fine-tune `dmis-lab/biobert-base-cased-v1.1` (`do_lower_case=False`, `max_length=128`, AdamW `lr=2e-5`, `batch_size=16`, `epochs=3`) for binary and 3-class classification on CPU/GPU or Colab. | `transformers` v5 `Trainer` subclass with `WeightedTrainer`, `TrainingArguments` (`eval_strategy="epoch"`, `optim="adamw_torch"`, `processing_class=tokenizer`), dynamic `num_labels` from `metadata.json`, and `--fast-dev` / `--max-steps` / `--epochs` CLI overrides. |
| SENT-02 | User can evaluate trained models with Accuracy, Precision, Recall, Macro/Weighted F1, per-class & macro ROC-AUC, and Confusion Matrix plots. | `sklearn.metrics` (`accuracy_score`, `precision_recall_fscore_support`, `roc_auc_score`, `roc_curve`, `confusion_matrix`) + `matplotlib` / `seaborn` heatmap and OvR ROC curves exported to `artifacts/reports/<dataset>_biobert/`. |
| SENT-03 | User can run single-text and batch sentiment inference from saved checkpoints without retraining. | `SentimentPredictor` class loading `artifacts/models/<dataset>_biobert/` via `AutoTokenizer` + `AutoModelForSequenceClassification`, returning `{label, label_id, confidence, probabilities}`, plus `scripts/predict.py` CLI. |
</phase_requirements>

## Summary

Phase 2 builds the core BioBERT sentiment fine-tuning, evaluation, and inference pipeline on top of Phase 1's deterministic Parquet splits (`data/processed/<dataset>/{train,val}.parquet`, `class_weights.json`, `metadata.json`) [VERIFIED: `data/processed/sample/metadata.json:1-27`, `data/processed/sample/class_weights.json:1-5`]. The primary technical constraint is `transformers>=5.0` API compatibility: `TrainingArguments` uses `eval_strategy="epoch"` (not `evaluation_strategy`), `Trainer` uses `processing_class=tokenizer` (not `tokenizer=`), `optim="adamw_torch"` replaces deprecated `transformers.AdamW`, and `from_pretrained(..., dtype=torch.float32)` avoids silent half-precision issues on CPU [CITED: `.planning/research/STACK.md`].

To prevent Neutral-class collapse on the 6:1 skewed UCI Drug Review dataset, a lightweight `WeightedTrainer(Trainer)` subclass overrides `compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None)` to apply `nn.CrossEntropyLoss(weight=class_weights)` using the precomputed `class_weights.json`. Best-checkpoint selection uses `metric_for_best_model="macro_f1"` with `load_best_model_at_end=True`, saving both model and tokenizer to `artifacts/models/<dataset>_biobert/` so `SentimentPredictor` can run single-text and batched inference offline without retraining.

**Primary recommendation:** Implement `src/healthcare_sentiment/models/` (`biobert.py`, `trainer.py`, `evaluate.py`, `predict.py`) with thin CLI scripts (`scripts/train.py`, `scripts/predict.py`) and test everything offline in `pytest` using a tiny local `BertConfig` dummy model.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Tokenization & Dataset Wrapping | Data / Preprocessing (`src/healthcare_sentiment/models/biobert.py`) | — | Converts `clean_text` + `label` Parquet rows into `max_length=128` WordPiece tensors with truncation logging |
| Fine-Tuning & Class-Weighted Loss | Training Engine (`src/healthcare_sentiment/models/trainer.py`) | Config (`configs/base.yaml`) | Encapsulates `WeightedTrainer`, device/precision auto-detection, and `macro_f1` checkpoint selection |
| Clinical Metrics & Plots | Evaluation (`src/healthcare_sentiment/models/evaluate.py`) | — | Computes Accuracy, Precision, Recall, Macro/Weighted F1, binary/OvR ROC-AUC, and Matplotlib/Seaborn plots |
| Checkpoint Inference | Inference API (`src/healthcare_sentiment/models/predict.py`) | CLI (`scripts/predict.py`) | Loads saved `artifacts/models/<dataset>_biobert/` once and serves single/batch predictions |

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `torch` | `>=2.10,<3` | Tensor backend & AdamW | Required by HuggingFace Transformers; clean CPU/CUDA/MPS support [CITED: `.planning/research/STACK.md`] |
| `transformers` | `>=5.0,<6` | `AutoTokenizer`, `AutoModelForSequenceClassification`, `Trainer` | Hosts `dmis-lab/biobert-base-cased-v1.1` with unified `Trainer` API [CITED: `.planning/research/STACK.md`] |
| `accelerate` | `>=1.10,<2` | Device placement & mixed precision | Required by `transformers.Trainer` for CPU/GPU/Colab execution [CITED: `.planning/research/STACK.md`] |
| `scikit-learn` | `>=1.7,<2` | Classification & ROC-AUC metrics | Already in `pyproject.toml`; standard `roc_auc_score`, `confusion_matrix`, `f1_score` [VERIFIED: `pyproject.toml:12`] |
| `matplotlib` | `>=3.10,<4` | ROC-AUC curve plotting | Publication-grade static PNG export for reports and Streamlit [CITED: `.planning/research/STACK.md`] |
| `seaborn` | `>=0.13,<0.14` | Confusion matrix heatmaps | Clean annotated `heatmap(..., annot=True, fmt="d")` [CITED: `.planning/research/STACK.md`] |

**Installation (add to `pyproject.toml` dependencies):**
```bash
pip install torch transformers accelerate matplotlib seaborn
```

## Architecture Patterns

### Recommended Project Structure
```
src/healthcare_sentiment/
├── config.py                # Extend with TrainConfig (lr, batch_size, epochs, etc.)
└── models/
    ├── __init__.py
    ├── biobert.py           # Tokenizer/model factory, label maps, Parquet -> Dataset
    ├── trainer.py           # WeightedTrainer, TrainingArguments builder, train()
    ├── evaluate.py          # Metrics computation, ROC & CM plotters, JSON export
    └── predict.py           # SentimentPredictor (single + batch inference)
scripts/
├── train.py                 # CLI: --dataset, --fast-dev, --max-steps, --epochs, --unweighted
└── predict.py               # CLI: --checkpoint, --text, --input-csv, --output-csv
```

### Pattern 1: `transformers` v5 `WeightedTrainer`
**What:** Subclass `Trainer` and override `compute_loss` with `num_items_in_batch=None` to support `transformers>=5.0`.
**Example:**
```python
import torch
import torch.nn as nn
from transformers import Trainer

class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        if self.class_weights is not None and labels is not None:
            weight = self.class_weights.to(device=logits.device, dtype=logits.dtype)
            loss_fct = nn.CrossEntropyLoss(weight=weight)
            loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        else:
            loss = outputs.get("loss")
        return (loss, outputs) if return_outputs else loss
```

### Pattern 2: Device & Precision Auto-Detection
- **CUDA:** `bf16 = torch.cuda.is_bf16_supported()`, `fp16 = not bf16`, `dtype=torch.float32` on model load (Trainer handles AMP).
- **MPS / CPU:** `fp16 = False`, `bf16 = False`, `dtype=torch.float32` on model load.

### Pattern 3: Dynamic Label Mapping (Binary & 3-Class)
- Read `num_labels` from `metadata.json` (`len(meta["train_class_counts"])`).
- Map `2` classes -> `{0: "Negative", 1: "Positive"}`; `3` classes -> `{0: "Negative", 1: "Neutral", 2: "Positive"}`.
- Pass `num_labels`, `id2label`, and `label2id` into `AutoModelForSequenceClassification.from_pretrained(...)` so saved checkpoints are self-describing for `SentimentPredictor`.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Training loop, gradient clipping, checkpointing | Custom PyTorch epoch loop | `transformers.Trainer` | Handles AMP, `load_best_model_at_end`, `metric_for_best_model="macro_f1"`, and logging cleanly |
| Optimizer | `from transformers import AdamW` | `optim="adamw_torch"` in `TrainingArguments` | `transformers.AdamW` is removed in `transformers` v5 |
| Metrics & ROC-AUC | Manual TP/FP/FN counters | `sklearn.metrics` | Handles edge cases in OvR multi-class ROC-AUC and zero-division |

## Common Pitfalls

### Pitfall 1: `transformers` v5 `Trainer` / `TrainingArguments` Breaking Changes
**What goes wrong:** Passing `evaluation_strategy="epoch"` or `tokenizer=tokenizer` raises `TypeError: unexpected keyword argument`.
**How to avoid:** Use `eval_strategy="epoch"` in `TrainingArguments` and `processing_class=tokenizer` in `Trainer`.

### Pitfall 2: Lowercasing BioBERT Inputs
**What goes wrong:** `dmis-lab/biobert-base-cased-v1.1` is cased; setting `do_lower_case=True` degrades biomedical entity recognition.
**How to avoid:** Explicitly pass `do_lower_case=False` when loading `AutoTokenizer` and verify `configs/base.yaml` keeps `do_lower_case: false` [VERIFIED: `configs/base.yaml:6`].

### Pitfall 3: `class_weights.json` Key Ordering
**What goes wrong:** Iterating `class_weights.json` without sorting by `int(k)` can misalign class weights.
**How to avoid:** Build tensor via `[weights_dict[str(i)] for i in range(num_labels)]`.

### Pitfall 4: Slow / Network-Dependent Unit Tests
**What goes wrong:** Downloading 440MB `dmis-lab/biobert-base-cased-v1.1` in `pytest` makes CI/local tests slow and brittle offline.
**How to avoid:** In unit tests, construct a tiny `BertConfig(vocab_size=128, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, num_labels=3)` + `BertForSequenceClassification(config)` and a minimal mocked/local tokenizer.

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| Python | Runtime | ✓ | 3.14.6 | — |
| `pytest` | Test suite | ✓ | 9.2.0 | — |
| `torch` | Training & inference | ✗ | — | Install via `pip install torch` (CPU or CUDA) |
| `transformers` | BioBERT & Trainer | ✗ | — | Install via `pip install transformers accelerate` |
| `matplotlib` / `seaborn` | Evaluation plots | ✗ | — | Install via `pip install matplotlib seaborn` |

**Missing dependencies with no fallback:**
- `torch`, `transformers`, `accelerate`, `matplotlib`, `seaborn` must be added to `pyproject.toml` and installed before running training/evaluation/inference.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | `pytest 9.2.0` |
| Config file | `pyproject.toml` (`testpaths = ["tests"]`) |
| Quick run command | `pytest -q` |
| Full suite command | `pytest -v` |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| SENT-01 | WeightedTrainer loss, device/precision config, & fast-dev training on tiny dummy model | unit | `pytest tests/test_trainer.py -x` | ❌ Wave 0 |
| SENT-02 | Metrics computation (Acc, Prec, Rec, Macro/Weighted F1, binary & 3-class ROC-AUC) & plot generation | unit | `pytest tests/test_evaluate.py -x` | ❌ Wave 0 |
| SENT-03 | `SentimentPredictor` single & batch inference from saved checkpoint | unit | `pytest tests/test_predict.py -x` | ❌ Wave 0 |
| SENT-01/02/03 | End-to-end CPU smoke test on `sample` dataset | smoke | `python scripts/train.py --dataset sample --fast-dev` | ❌ Wave 0 |

### Sampling Rate
- **Per task commit:** `pytest -q`
- **Per wave merge:** `pytest -v`
- **Phase gate:** Full suite green + `scripts/train.py --dataset sample --fast-dev` + `scripts/predict.py` smoke test before `/gsd-verify-work`

### Wave 0 Gaps
- [ ] `tests/test_trainer.py` — covers SENT-01
- [ ] `tests/test_evaluate.py` — covers SENT-02
- [ ] `tests/test_predict.py` — covers SENT-03

## Security Domain

### Applicable ASVS Categories
| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| V2 Authentication | no | — |
| V3 Session Management | no | — |
| V4 Access Control | no | — |
| V5 Input Validation | yes | Validate `--dataset`, `--text` non-empty, `--input-csv` column presence, and `checkpoint_dir` existence |
| V6 Cryptography | no | — |

## Sources
- `.planning/research/STACK.md` — `transformers>=5.0` breaking changes (`eval_strategy`, `processing_class`, `optim="adamw_torch"`, `dtype=torch.float32`)
- `.planning/research/PITFALLS.md` — `do_lower_case=False`, Neutral-class collapse, `max_length=128` truncation logging
- `configs/base.yaml`, `pyproject.toml`, `data/processed/sample/metadata.json`, `data/processed/sample/class_weights.json` — verified in-repo Phase 1 artifacts

## Metadata
**Confidence breakdown:**
- Standard stack: HIGH — verified against `pyproject.toml` and `STACK.md`
- Architecture: HIGH — directly aligns with Phase 1 `src/healthcare_sentiment/` layout and `02-CONTEXT.md`
- Pitfalls: HIGH — `transformers` v5 API changes and offline test mocking strategy documented

**Research date:** 2026-12-01
**Valid until:** 2026-12-31
