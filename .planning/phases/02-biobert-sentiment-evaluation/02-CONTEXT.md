# Phase 2: BioBERT Sentiment & Evaluation - Context

**Gathered:** 2026-12-01
**Status:** Ready for planning

<domain>
## Phase Boundary

Deliver a lean, working MVP for fine-tuning `dmis-lab/biobert-base-cased-v1.1` (`do_lower_case=False`, `max_length=128`, AdamW `lr=2e-5`, `batch_size=16`, `epochs=3`) on binary and 3-class medical sentiment, evaluating trained models with Accuracy, Precision, Recall, Macro/Weighted F1, per-class & macro ROC-AUC, and Confusion Matrix plots, and running single-text and batch inference from saved checkpoints.

</domain>

<decisions>
## Implementation Decisions

### CPU Smoke-Test & Colab GPU Parity
- **D-01:** Keep full 3-epoch defaults (`lr=2e-5`, `batch_size=16`, `epochs=3`, `max_length=128`) in config, and provide `--fast-dev` / `--max-steps` / `--epochs` CLI overrides so local CPU smoke tests complete in seconds while Colab GPU runs use full defaults.
- **D-02:** Auto-detect CUDA / MPS / CPU device placement, enabling `fp16` (or `bf16` if supported) on CUDA GPUs and explicit `dtype=torch.float32` on CPU.

### Class-Weighted Loss & Best-Checkpoint Selection
- **D-03:** Load `data/processed/<dataset>/class_weights.json` by default during training to apply weighted `CrossEntropyLoss` (preventing Neutral-class collapse on 6:1 skew), with an `--unweighted` flag to disable.
- **D-04:** Select and save the best checkpoint per epoch using `metric_for_best_model="macro_f1"` (`load_best_model_at_end=True`).

### Artifacts & Evaluation Report Layout
- **D-05:** Save best model + tokenizer checkpoints to `artifacts/models/<dataset>_biobert/` and evaluation outputs (`metrics.json`, `roc_curve.png`, `confusion_matrix.png`, `training_history.json`) to `artifacts/reports/<dataset>_biobert/`.

### Inference CLI & API Contract
- **D-06:** Provide a reusable `SentimentPredictor` class (returning predicted label, confidence score, and per-class probability dict) plus `scripts/predict.py` supporting `--text` and `--input-csv`.

### MVP Scope Guidance
- **D-07:** Keep Phase 2 focused on a minimum working prototype — avoid over-engineering extra features; ensure end-to-end training, evaluation, and checkpoint inference work cleanly on both CPU (fast-dev) and GPU.

### the agent's Discretion
- Exact `transformers` v5 `Trainer` subclassing for weighted loss, Matplotlib/Seaborn styling for ROC/CM plots, and unit test mocking strategy so CI/local `pytest` runs fast without downloading 440MB BioBERT weights on every test run.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Project & Requirements
- `.planning/PROJECT.md` — BioBERT constraints (`dmis-lab/biobert-base-cased-v1.1`, WordPiece `max_len=128`, AdamW `lr=2e-5`)
- `.planning/REQUIREMENTS.md` — `SENT-01`, `SENT-02`, `SENT-03` acceptance criteria
- `.planning/ROADMAP.md` — Phase 2 scope and success criteria

### Research & Phase 1 Codebase
- `.planning/research/STACK.md` — `transformers>=5.0` breaking changes (`eval_strategy=`, `processing_class=`, `optim="adamw_torch"`, `dtype=torch.float32`)
- `.planning/research/PITFALLS.md` — `do_lower_case=False`, Neutral-class collapse, `max_length=128` truncation logging
- `src/healthcare_sentiment/config.py` — `DataConfig`, `load_config()`, `set_seed()`
- `src/healthcare_sentiment/data/splits.py` — `data/processed/<dataset>/` Parquet & `class_weights.json` layout

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `src/healthcare_sentiment/config.py`: `DataConfig`, `load_config("configs/base.yaml")`, `set_seed(42)`.
- `data/processed/{sample,uci_drug_review,cleveland_clinic}/`: Pre-split `train.parquet`, `val.parquet`, `class_weights.json`, `metadata.json`.

### Established Patterns
- `src/healthcare_sentiment/` installable package with `scripts/` thin CLI wrappers and `configs/base.yaml`.
- `.gitignore` already ignores `artifacts/`.

### Integration Points
- Phase 3 (`SHAP Token-Level Explainability`) and Phase 4 (`Multi-Model Benchmark Comparison`) will reuse the model factory, trainer, evaluator, and `SentimentPredictor` checkpoint contract.

</code_context>

<specifics>
## Specific Ideas

- Keep it a minimum working prototype first; extra features can be layered in later phases.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---

*Phase: 2-BioBERT Sentiment & Evaluation*
*Context gathered: 2026-12-01*
