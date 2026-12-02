# Roadmap: Domain-Aware Sentiment Analysis for Healthcare E-Consultations

## Overview

This roadmap delivers a reproducible, domain-adaptive, and explainable biomedical NLP system for healthcare e-consultations. Starting from a clean, leakage-free data pipeline with offline CPU fallback, it builds a fine-tuned BioBERT sentiment classifier, wraps predictions in word-level SHAP explainability, benchmarks BioBERT against Bio_ClinicalBERT and RoBERTa-base on an identical 3-class split, adds independent clinical urgency triage and English/Hindi/Odia multilingual routing, and culminates in an interactive Streamlit clinical dashboard.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [x] **Phase 1: Foundation & Reproducible Data Pipeline** - Clean, deterministic dataset ingestion (Cleveland Clinic, UCI Drug Review, offline EN/HI/OR sample) and stratified 80/20 splitting (completed 2026-12-01)
- [x] **Phase 2: BioBERT Sentiment & Evaluation** - Fine-tuning, evaluation metrics/plots, and checkpoint inference for binary and 3-class BioBERT (completed 2026-12-01)
- [x] **Phase 3: SHAP Token-Level Explainability** - Word-level SHAP attributions (`PartitionExplainer`) with subword merging and CPU `max_evals` tuning (completed 2026-12-01)
- [x] **Phase 4: Multi-Model Benchmark Comparison** - Side-by-side 3-class evaluation of BioBERT, Bio_ClinicalBERT, and RoBERTa-base with exported metrics and plots (completed 2026-12-01)
- [x] **Phase 5: Clinical Urgency & Multilingual Inference** - Independent Critical/Non-Critical urgency triage (negation/temporal guards, >128-token chunking) and EN/HI/OR Translate-then-Explain routing (completed 2026-12-02)
- [x] **Phase 6: Interactive Clinical Dashboard** - Streamlit web app for real-time EN/HI/OR analysis, urgency alerts, SHAP highlights, sample explorer, and benchmark inspection (completed 2026-12-02)
- [ ] **Phase 7: Conversational Symptom Confirmation & Guided Intake**
- [x] **Phase 8: Free Voice-to-Text Input** (completed 2026-12-02)

## Phase Details

### Phase 1: Foundation & Reproducible Data Pipeline
**Goal**: Users can load, clean, and deterministically split both real clinical datasets and the offline multilingual sample dataset into reproducible train/validation sets
**Mode:** mvp
**Depends on**: Nothing (first phase)
**Requirements**: DATA-01, DATA-02, DATA-03
**Success Criteria** (what must be TRUE):
  1. User can load and preprocess Cleveland Clinic (binary) and UCI Drug Review (3-class) datasets with HTML entities unescaped and duplicate records removed before splitting
  2. User can run the data pipeline offline on CPU using the built-in `sample_consultations.csv` containing English, Hindi, and Odia examples
  3. User receives deterministic stratified 80/20 train/validation splits (`seed=42`) alongside balanced class weights for imbalanced 3-class training
**Plans:** 2/2 plans complete

Plans:
- [x] 01-01-PLAN.md — Walking skeleton, offline EN/HI/OR sample tracer, config/preprocessing/splits, and Wave 0 tests
- [x] 01-02-PLAN.md — UCI Drug Review (24K/--full) and Cleveland Clinic loaders with pre-split dedup and loader tests

### Phase 2: BioBERT Sentiment & Evaluation
**Goal**: Users can fine-tune BioBERT on binary and 3-class medical sentiment, evaluate model performance with full clinical metrics, and run inference from saved checkpoints
**Mode:** mvp
**Depends on**: Phase 1
**Requirements**: SENT-01, SENT-02, SENT-03
**Success Criteria** (what must be TRUE):
  1. User can fine-tune `dmis-lab/biobert-base-cased-v1.1` (`do_lower_case=False`, `max_length=128`, AdamW `lr=2e-5`, `batch_size=16`, `epochs=3`) for both binary and 3-class tasks on CPU, GPU, or Colab
  2. User can generate evaluation reports and plots covering Accuracy, Precision, Recall, Macro/Weighted F1, per-class and macro ROC-AUC, and Confusion Matrices
  3. User can run single-text and batch sentiment predictions from saved checkpoints without retraining
**Plans**: 2/2 plans complete
- [x] 02-01-PLAN.md
- [x] 02-02-PLAN.md

### Phase 3: SHAP Token-Level Explainability
**Goal**: Users can inspect transparent, word-level SHAP attributions for any BioBERT sentiment prediction with responsive local CPU execution
**Mode:** mvp
**Depends on**: Phase 2
**Requirements**: XAI-01, XAI-02
**Success Criteria** (what must be TRUE):
  1. User can generate token-level SHAP attributions (`PartitionExplainer` via `pipeline(..., top_k=None)`) for any predicted e-consultation
  2. User sees `##` WordPiece subwords merged into whole words in the explanation output, with CPU `max_evals` capped so local explanations complete responsively
**Plans**: 1/1 plans complete
- [x] 03-01-PLAN.md

### Phase 4: Multi-Model Benchmark Comparison
**Goal**: Researchers can benchmark BioBERT, Bio_ClinicalBERT, and RoBERTa-base side-by-side on the identical 3-class split and export comparative metrics and visualizations
**Mode:** mvp
**Depends on**: Phase 2
**Requirements**: BENCH-01, BENCH-02
**Success Criteria** (what must be TRUE):
  1. Researcher can run a side-by-side benchmark of `BioBERT`, `Bio_ClinicalBERT`, and `RoBERTa-base` on the identical 3-class validation split with each model using its own native tokenizer
  2. Researcher obtains exported `benchmark_metrics.json`, overlaid ROC-AUC curves, and side-by-side confusion matrix plots comparing all three models
**Plans**: 1/1 plans complete
- [x] 04-01-PLAN.md

### Phase 5: Clinical Urgency & Multilingual Inference
**Goal**: System accurately flags critical clinical urgency independent of sentiment polarity and routes English, Hindi, and Odia consultations through translation-backed inference
**Mode:** mvp
**Depends on**: Phase 2
**Requirements**: URG-01, URG-02, LANG-01, LANG-02
**Success Criteria** (what must be TRUE):
  1. System classifies any e-consultation as Critical or Non-Critical with an urgency score independent of Positive, Neutral, or Negative sentiment polarity
  2. System applies negation/temporal guards and head+tail >128-token chunking so negated symptoms do not false-trigger and late-appearing red flags are not truncated
  3. System detects English, Hindi (`\u0900-\u097F`), and Odia (`\u0B00-\u0B7F`) inputs using Unicode pre-filtering and `lingua-language-detector`
  4. System translates Hindi and Odia inputs to English (via NLLB-200 / `deep-translator` + clinical glossary fallback) while preserving both original and translated text for BioBERT and SHAP
**Plans**: 2/2 plans complete
- [x] 05-01-PLAN.md
- [x] 05-02-PLAN.md

### Phase 6: Interactive Clinical Dashboard
**Goal**: Clinicians can analyze live English, Hindi, and Odia e-consultations in a Streamlit dashboard with sentiment probabilities, urgency alerts, SHAP highlights, sample exploration, and benchmark charts
**Mode:** mvp
**Depends on**: Phase 3, Phase 4, Phase 5
**Requirements**: UI-01, UI-02
**Success Criteria** (what must be TRUE):
  1. Clinician can paste or select an EN/HI/OR e-consultation in Streamlit to see predicted sentiment, confidence probabilities, Critical/Non-Critical urgency alert, and word-level SHAP token highlights
  2. Clinician can browse and filter pre-loaded sample e-consultations (including mixed-sentiment and negation edge cases) in the dashboard
  3. Clinician can inspect pre-computed 3-model benchmark metrics, overlaid ROC-AUC curves, and confusion matrix plots directly in the dashboard
**Plans**: TBD
**UI hint**: yes

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4 → 5 → 6

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Foundation & Reproducible Data Pipeline | 2/2 | Complete    | 2026-12-01 |
| 2. BioBERT Sentiment & Evaluation | 2/2 | Complete    | 2026-12-01 |
| 3. SHAP Token-Level Explainability | 1/1 | Complete    | 2026-12-01 |
| 4. Multi-Model Benchmark Comparison | 1/1 | Complete    | 2026-12-01 |
| 5. Clinical Urgency & Multilingual Inference | 2/2 | Complete    | 2026-12-02 |
| 6. Interactive Clinical Dashboard | 1/1 | Complete    | 2026-12-02 |

### Phase 7: Conversational Symptom Confirmation & Guided Intake

**Goal:** [To be planned]
**Requirements**: TBD
**Depends on:** Phase 6
**Plans:** 0 plans

Plans:
- [ ] TBD (run /gsd-plan-phase 7 to break down)

### Phase 8: Free Voice-to-Text Input

**Goal:** Clinicians and patients can record English, Hindi, or Odia voice input in the Streamlit dashboard using zero-API-key speech-to-text (`SpeechRecognition` + optional offline `faster-whisper` fallback) and review/edit the transcribed text before analysis
**Requirements**: VOICE-01, VOICE-02, VOICE-03, VOICE-04, VOICE-05
**Depends on:** Phase 7
**Plans:** 2/2 plans complete

Plans:
- [x] 08-01-PLAN.md — Tracer-first voice-to-text slice (`speech.py`, EN/HI/OR `i18n.py`, `_render_voice_recorder` in `dashboard.py`, unit & `AppTest` tests)
- [x] 08-02-PLAN.md — Package legitimacy checkpoint, `pyproject.toml`/`requirements.txt` updates, `SpeechRecognition` install, and full verification
