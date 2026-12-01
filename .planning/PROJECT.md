# Domain-Aware Sentiment Analysis for Healthcare E-Consultations

## What This Is

A reproducible, domain-adaptive, and explainable NLP system for analyzing patient sentiment and clinical urgency in healthcare e-consultations and medical feedback. Built around biomedical transformers (`dmis-lab/biobert-base-cased-v1.1`) and SHAP token-level explainability, it provides both a modular Python training/benchmarking/evaluation pipeline and an interactive clinical dashboard for clinicians and researchers.

## Core Value

Clinicians and researchers can accurately classify patient sentiment in medical text (including clinical jargon, distress, and mixed emotions) and inspect token-level SHAP explanations so every prediction is transparent and trustworthy.

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] **Reproducible Data Pipeline**: Load and preprocess Cleveland Clinic Patient Feedback (binary) and UCI Drug Review (3-class) datasets via HuggingFace/Kaggle, plus a built-in sample e-consultation dataset for instant offline/CPU demos.
- [ ] **BioBERT Sentiment Pipeline (Phase 1 & 2)**: Modular fine-tuning, evaluation, and inference for binary (Positive/Negative) and 3-class (Positive/Neutral/Negative) classification using `dmis-lab/biobert-base-cased-v1.1` (max token length 128, AdamW lr=2e-5, batch size 16, 3 epochs, 80/20 split), compatible with local CPU/GPU and Google Colab.
- [ ] **SHAP Explainable AI**: Token-level importance attribution wrapper around the fine-tuned transformer with visual token-highlighting explanations for clinical interpretability.
- [ ] **Model Benchmark Comparison**: Side-by-side training/evaluation comparison of BioBERT vs ClinicalBERT vs RoBERTa on the identical 3-class healthcare sentiment task (Accuracy, Precision, Recall, F1-Score, per-class & macro ROC-AUC, Confusion Matrix).
- [ ] **Urgency Detection Module**: Secondary classification/scoring module to flag critical vs non-critical patient consultations (detecting anxiety, pain severity, and distress signals).
- [ ] **Multilingual Support (English, Hindi, Odia)**: Extend the inference pipeline to handle English, Hindi, and Odia healthcare feedback (e.g., via language detection/translation or multilingual transformer fallback).
- [ ] **Interactive Clinical Dashboard**: Streamlit or Gradio web interface for real-time e-consultation text analysis, displaying sentiment class, urgency flag, SHAP token attributions, and benchmark/evaluation visualizations.

### Out of Scope

- **EHR / Hospital Production Integration (HL7/FHIR)** — Academic research & prototype scope; no live hospital database or HIPAA-certified deployment infrastructure in v1.
- **Full Attention-Head Visualization (BertViz)** — Deferred to v2; SHAP token-level attribution provides the primary clinical explainability in v1.
- **Standalone Ablation Study Report Generation** — Deferred to v2; benchmark comparison already contrasts BioBERT, ClinicalBERT, and RoBERTa.

## Context

- **Origin**: Final Year B.Tech Research Project (Group 18-10: Smita Nibedita, Farheen Naz, S N Kirtti Bijaini, Chandan Kumar; Supervised by Dr. Sudeepa Das, Dept. of CSE, ITER, Siksha 'O' Anusandhan University, June 2026).
- **Prior Prototype Findings (from Colab)**:
  - Phase 1 (Cleveland Clinic binary dataset): Achieved 100% accuracy and 1.00 ROC-AUC over 3 epochs, revealing overfitting on the small binary dataset and motivating Phase 2.
  - Phase 2 (UCI Drug Review 3-class imbalanced dataset: 15K Positive / 6.5K Negative / 2.5K Neutral): Achieved 87.09% validation accuracy and 0.94 macro-average ROC-AUC (Positive: 0.97, Negative: 0.96, Neutral: 0.89).
- **Target Environment**: Fresh, clean Python 3.12+ codebase using PyTorch, HuggingFace Transformers, SHAP, Scikit-learn, Pandas/NumPy, and Matplotlib/Seaborn, runnable both locally (CPU/GPU) and in Google Colab.

## Constraints

- **Tech Stack**: Python 3.12+, PyTorch, HuggingFace Transformers, SHAP, Scikit-learn, Streamlit/Gradio — Must align with the research report and run on local CPU/GPU as well as Google Colab.
- **Domain Fidelity**: Must preserve biomedical tokenization (`dmis-lab/biobert-base-cased-v1.1`, WordPiece, max_len=128) and standard hyperparameters (AdamW, lr=2e-5) for reproducible baselines.
- **Offline/CPU Demoability**: Must include a lightweight sample dataset and graceful CPU fallback so the dashboard and inference work even without Kaggle credentials or an A100 GPU.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Start fresh with modular Python codebase | Report/presentation were built in Colab notebooks; clean local repo enables reproducibility, testing, and dashboard integration | — Pending |
| Include Benchmark (BioBERT vs ClinicalBERT vs RoBERTa), Urgency Detection, and Multilingual Support in v1 | Directly addresses key Future Work items for a complete end-term demo and clinical utility | — Pending |
| Use Streamlit or Gradio for the Clinical Dashboard | Fast, Python-native ML UI that renders SHAP token attributions and Matplotlib/Seaborn charts cleanly | — Pending |
| Support Kaggle/HuggingFace auto-download + built-in sample dataset | Ensures full dataset reproducibility while allowing instant zero-setup demos | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd-transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd-complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-12-01 after initialization*
