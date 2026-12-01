# Phase 2: BioBERT Sentiment & Evaluation - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-12-01
**Phase:** 2-BioBERT Sentiment & Evaluation
**Areas discussed:** CPU smoke-test & Colab GPU parity, Class-weighted loss & best-checkpoint selection, Artifacts & evaluation report layout, Inference CLI & API contract

---

## CPU smoke-test & Colab GPU parity

| Option | Description | Selected |
|--------|-------------|----------|
| Full 3-epoch defaults (lr=2e-5, batch=16) + --fast-dev / --max-steps overrides for CPU testing | Keeps report parity while enabling fast CPU runs | ✓ |
| Separate configs/cpu_dev.yaml vs configs/base.yaml profiles | | |

| Option | Description | Selected |
|--------|-------------|----------|
| Auto-detect CUDA/MPS/CPU + enable fp16 on CUDA T4/A100 (or bf16 if supported) with float32 on CPU | Optimal speed on GPU, safe on CPU | ✓ |
| Always use float32 everywhere for maximum numerical parity | | |

---

## Class-weighted loss & best-checkpoint selection

| Option | Description | Selected |
|--------|-------------|----------|
| Use class_weights.json by default for imbalanced 3-class training + --unweighted flag | Prevents Neutral-class collapse | ✓ |
| Unweighted CrossEntropyLoss by default + --weighted flag | | |

| Option | Description | Selected |
|--------|-------------|----------|
| Select best checkpoint by Macro-F1 (metric_for_best_model='macro_f1') | Prevents majority-class overfitting | ✓ |
| Select best checkpoint by eval_loss | | |

---

## Artifacts & evaluation report layout

| Option | Description | Selected |
|--------|-------------|----------|
| Save best checkpoint to artifacts/models/<dataset>_biobert/ and metrics + ROC/CM plots to artifacts/reports/<dataset>_biobert/ | Clean per-dataset separation | ✓ |
| Single flat artifacts/ directory | | |

---

## Inference CLI & API contract

| Option | Description | Selected |
|--------|-------------|----------|
| scripts/predict.py (--text or --input-csv) + clean SentimentPredictor class returning label, confidence, and probabilities | Usable by CLI and downstream phases | ✓ |
| Python SentimentPredictor class only | | |

---

## User Notes
- User emphasized: "i just need a minimum working prototype we can add features later" — keep Phase 2 lean and focused.

## Deferred Ideas

None.
