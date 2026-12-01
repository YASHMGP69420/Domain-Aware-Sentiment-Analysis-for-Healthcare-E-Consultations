# Requirements: Domain-Aware Sentiment Analysis for Healthcare E-Consultations

**Defined:** 2026-12-01
**Core Value:** Clinicians and researchers can accurately classify patient sentiment in medical text (including clinical jargon, distress, and mixed emotions) and inspect token-level SHAP explanations so every prediction is transparent and trustworthy.

## v1 Requirements

Requirements for initial release. Each maps to roadmap phases.

### Data Pipeline

- [ ] **DATA-01**: User can load and preprocess Cleveland Clinic (binary) and UCI Drug Review (3-class) datasets via HuggingFace/KaggleHub with HTML unescaping (`html.unescape`) and pre-split deduplication.
- [ ] **DATA-02**: User can run the pipeline offline on CPU using a built-in `sample_consultations.csv` dataset with English, Hindi, and Odia examples.
- [ ] **DATA-03**: Pipeline generates deterministic stratified 80/20 train/validation splits (`seed=42`) with class-weight computation for imbalanced 3-class training.

### BioBERT Sentiment & Evaluation

- [ ] **SENT-01**: User can fine-tune `dmis-lab/biobert-base-cased-v1.1` (`do_lower_case=False`, `max_length=128`, AdamW `lr=2e-5`, `batch_size=16`, `epochs=3`) for binary and 3-class classification on CPU/GPU or Colab.
- [ ] **SENT-02**: User can evaluate trained models with Accuracy, Precision, Recall, Macro/Weighted F1, per-class & macro ROC-AUC, and Confusion Matrix plots.
- [ ] **SENT-03**: User can run single-text and batch sentiment inference from saved checkpoints without retraining.

### Explainability (SHAP)

- [ ] **XAI-01**: User can generate token-level SHAP attributions (`PartitionExplainer` via `pipeline(..., top_k=None)`) for any sentiment prediction.
- [ ] **XAI-02**: SHAP explainer merges `##` WordPiece subwords into whole words and caps CPU `max_evals` for responsive local execution.

### Model Benchmark

- [ ] **BENCH-01**: User can run a side-by-side benchmark of `BioBERT`, `Bio_ClinicalBERT`, and `RoBERTa-base` on the identical 3-class split using each model's native tokenizer.
- [ ] **BENCH-02**: Benchmark runner exports comparative `benchmark_metrics.json`, overlaid ROC-AUC curves, and confusion matrix plots.

### Urgency Detection

- [ ] **URG-01**: System classifies each e-consultation as Critical vs Non-Critical with an urgency score independent of sentiment polarity.
- [ ] **URG-02**: Urgency module applies negation/temporal guards and head+tail >128-token chunking so negated symptoms don't false-trigger and late-appearing red flags aren't truncated.

### Multilingual Support (English, Hindi, Odia)

- [ ] **LANG-01**: System detects English, Hindi (Devanagari `\u0900-\u097F`), and Odia (`\u0B00-\u0B7F`) using Unicode pre-filtering + `lingua-language-detector`.
- [ ] **LANG-02**: System translates Hindi and Odia inputs to English (NLLB-200 / `deep-translator` + clinical glossary fallback) and preserves both original and translated text for BioBERT + SHAP.

### Clinical Dashboard (Streamlit)

- [ ] **UI-01**: Clinician can paste or select an e-consultation (EN/HI/OR) in Streamlit to view predicted sentiment, confidence probabilities, Critical/Non-Critical urgency alert, and SHAP token highlights.
- [ ] **UI-02**: Clinician can browse and filter pre-loaded sample e-consultations (including mixed-sentiment and negation edge cases) and inspect pre-computed 3-model benchmark metrics and ROC/CM plots.

## v2 Requirements

Deferred to future release. Tracked but not in current roadmap.

### Dashboard Enhancements

- **UI-03**: Clinician can upload a CSV of e-consultations and download scored + urgency-flagged results.
- **UI-04**: Clinician can inspect global SHAP summary charts dynamically filtered by batch selection.

### Research Extensions

- **XAI-03**: Researcher can inspect layer-by-layer attention heads via BertViz.
- **BENCH-03**: Researcher can generate standalone automated ablation study reports (e.g., domain pretraining vs generic BERT, token-length sensitivity).
- **LANG-03**: Native IndicBERT / XLM-RoBERTa fine-tuning on curated Odia/Hindi clinical sentiment corpora.

## Out of Scope

Explicitly excluded. Documented to prevent scope creep.

| Feature | Reason |
|---------|--------|
| Live EHR / HL7 / FHIR Integration | Requires HIPAA/DISHA compliance, PHI de-identification, and hospital IT approvals beyond academic/prototype scope |
| Autonomous Clinical Triage / Auto-Prescribing | False negatives on critical distress carry patient-safety liability; must remain human-in-the-loop |
| Training Custom Odia Clinical Transformer from Scratch | Odia lacks large-scale annotated clinical sentiment corpora; Translate-then-Explain preserves BioBERT fidelity |
| Real-Time Streaming Kafka / Microservices | Over-engineers an academic/clinical prototype and breaks local CPU/Colab reproducibility |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| DATA-01 | Pending | Pending |
| DATA-02 | Pending | Pending |
| DATA-03 | Pending | Pending |
| SENT-01 | Pending | Pending |
| SENT-02 | Pending | Pending |
| SENT-03 | Pending | Pending |
| XAI-01 | Pending | Pending |
| XAI-02 | Pending | Pending |
| BENCH-01 | Pending | Pending |
| BENCH-02 | Pending | Pending |
| URG-01 | Pending | Pending |
| URG-02 | Pending | Pending |
| LANG-01 | Pending | Pending |
| LANG-02 | Pending | Pending |
| UI-01 | Pending | Pending |
| UI-02 | Pending | Pending |

**Coverage:**
- v1 requirements: 16 total
- Mapped to phases: 0 (pending roadmap creation)
- Unmapped: 16

---
*Requirements defined: 2026-12-01*
*Last updated: 2026-12-01 after initial definition*
