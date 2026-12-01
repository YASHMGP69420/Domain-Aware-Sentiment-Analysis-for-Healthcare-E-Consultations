# Feature Research

**Domain:** Explainable Healthcare E-Consultation Sentiment Analysis & Clinical NLP Dashboard
**Researched:** 2026-12-01
**Confidence:** HIGH

## Feature Landscape

### Table Stakes (Users Expect These)

Features clinicians, researchers, and evaluators assume exist in an explainable clinical sentiment analysis system. Missing any of these makes the pipeline or dashboard feel incomplete or untrustworthy.

| Feature | Why Expected | Complexity | Notes |
|---------|--------------|------------|-------|
| **Domain-Adaptive Sentiment Classification (Binary & 3-Class)** | General-purpose sentiment models misclassify clinical jargon (e.g., "negative biopsy" vs "negative experience"); 3-class (Positive/Neutral/Negative) is standard for handling mixed medical reviews | MEDIUM | Fine-tune `dmis-lab/biobert-base-cased-v1.1` (max_len=128, AdamW lr=2e-5, 80/20 split) on Cleveland Clinic (binary) and UCI Drug Review (3-class) |
| **Reproducible Data Ingestion & Preprocessing** | Researchers require deterministic splits, text cleaning (HTML entities, Unicode normalization, medical abbreviations), and class-imbalance handling | LOW | Auto-download via HuggingFace/Kaggle with graceful fallback to a built-in sample e-consultation dataset for offline/CPU demos |
| **Comprehensive Evaluation Metrics Suite** | Accuracy alone is misleading on imbalanced healthcare datasets (e.g., 15K Pos / 6.5K Neg / 2.5K Neu); macro-F1 and per-class ROC-AUC are standard | LOW | Report Accuracy, Precision, Recall, Macro/Weighted F1, per-class & macro ROC-AUC, and Confusion Matrix plots |
| **Token-Level SHAP Explainability** | Black-box predictions are unacceptable in clinical settings; clinicians must see *which* symptoms, drug names, or phrases drove the sentiment score | MEDIUM | Wrap the fine-tuned transformer pipeline in `shap.Explainer` (Partition explainer) to generate additive token attribution values |
| **Interactive Real-Time Inference Dashboard** | Stakeholders and demo evaluators expect a web UI to paste or select e-consultation text and inspect predictions without running CLI scripts | MEDIUM | Streamlit or Gradio UI displaying predicted sentiment, confidence probabilities, and color-coded SHAP token highlights |
| **Batch / Sample E-Consultation Explorer** | Users need to inspect pre-loaded patient feedback logs, filter by sentiment/urgency, and audit model behavior on realistic examples | LOW | Interactive dataframe/table with sample e-consultations, predicted labels, confidence scores, and click-to-inspect SHAP explanations |
| **CPU/GPU Portable Execution & Model Caching** | Academic and clinical prototypes must run both on A100/T4 GPUs (Colab) and local laptops (CPU) without OOM or re-training on every UI launch | LOW | Device-agnostic PyTorch (`cuda` / `mps` / `cpu` fallback), serialized model checkpoints, and cached dashboard model loading (`@st.cache_resource`) |

### Differentiators (Competitive Advantage)

Features that elevate the system from a standard fine-tuned BERT notebook into a clinically meaningful, publication-grade e-consultation intelligence tool.

| Feature | Value Proposition | Complexity | Notes |
|---------|-------------------|------------|-------|
| **Side-by-Side Transformer Benchmark (BioBERT vs ClinicalBERT vs RoBERTa)** | Empirically proves whether biomedical pre-training (BioBERT), clinical-note pre-training (ClinicalBERT), or robust general-domain pre-training (RoBERTa) best handles informal patient e-consultations | MEDIUM | Identical train/val split, hyperparameters, and evaluation harness across all 3 models; surfaced as comparative ROC curves and metric tables in the dashboard |
| **Clinical Urgency & Distress Triage Flagging** | Sentiment polarity alone cannot distinguish "billing was slow" (Negative, Routine) from "severe chest tightness and panic" (Negative, Critical); urgency detection enables clinical queue prioritization | MEDIUM | Secondary scoring/classification module combining distress/pain-severity signals and clinical red-flag terms to output Critical vs Non-Critical + urgency score |
| **Multilingual E-Consultation Support (English, Hindi, Odia)** | Telemedicine in India (and Odisha specifically) serves patients writing in English, Hindi, Odia, and code-mixed/transliterated text; supporting low-resource Odia alongside Hindi and English is rare and high-impact | HIGH | Language detection + pivot translation (e.g., IndicTrans2 / NLLB / deep-translator fallback) or multilingual transformer (`ai4bharat/indic-bert` / `xlm-roberta-base`) routed into the sentiment + urgency pipeline, with SHAP attribution on translated/native tokens |
| **Global + Local SHAP Clinical Insights** | Beyond single-review highlighting, aggregating top positive/negative tokens across a batch reveals systemic care drivers (e.g., "wait time", "side effects", "empathetic") | MEDIUM | Local token force/text plot per consultation + global bar chart of top sentiment-driving tokens across the sample/validation set |
| **Mixed-Sentiment & Clinical Negation Handling Showcase** | Explicitly surfaces how BioBERT handles clinical nuance (e.g., *"medication cured my fever, but nausea is unbearable"*) compared to general baselines | LOW | Curated edge-case test suite in the dashboard demonstrating negation, clinical jargon, and mixed efficacy/side-effect polarity |

### Anti-Features (Commonly Requested, Often Problematic)

Features that sound appealing on paper but introduce disproportionate complexity, clinical risk, or scope creep for a v1 research & prototype system.

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| **Live EHR / HL7 / FHIR Hospital Integration** | "Make it production-ready for hospitals" | Requires HIPAA/DISHA compliance, PHI de-identification pipelines, hospital IT approvals, and authentication infrastructure far beyond research scope | Keep data strictly de-identified/synthetic/public; provide clean JSON/CSV batch export for downstream integration |
| **Autonomous Clinical Triage / Auto-Prescribing** | "Let the AI automatically dismiss routine cases or send medical advice" | False negatives on critical distress carry severe patient-safety liability; black-box/probabilistic NLP must never replace clinician judgment | Implement **human-in-the-loop** urgency flagging with confidence scores and SHAP evidence so clinicians make the final call |
| **Full Attention-Head Visualization (BertViz)** | "Show every transformer attention layer and head" | Attention weights are notoriously noisy and often do not correlate with causal feature importance; overwhelms clinicians with 144+ attention heads | Use **SHAP token-level attributions** as the primary, mathematically grounded explainability view; defer BertViz to v2 |
| **Training a Custom Multilingual Odia Clinical Transformer from Scratch** | "Avoid translation by pre-training on Odia medical corpora" | Odia is a low-resource language with virtually no large-scale annotated clinical sentiment corpora; pre-training requires massive compute and data collection | Use a **hybrid translate-to-English + BioBERT** pipeline (with optional `IndicBERT`/`XLM-RoBERTa` zero-shot comparison) so BioBERT's biomedical knowledge and SHAP explanations remain intact |
| **Real-Time Streaming Kafka / Microservices Architecture** | "Handle 10,000 concurrent consultations per second" | Over-engineers an academic/clinical prototype, breaks local CPU/Colab reproducibility, and adds DevOps overhead with zero research value | Build a clean, modular Python package with batch CSV inference + single-text interactive UI |

## Feature Dependencies

```
[Reproducible Data Pipeline]
    ├──requires──> [BioBERT Sentiment Pipeline (Binary & 3-Class)]
    │                  ├──requires──> [Evaluation Metrics Suite]
    │                  ├──requires──> [SHAP Token-Level Explainability]
    │                  └──requires──> [Model Benchmark (BioBERT vs ClinicalBERT vs RoBERTa)]
    └──enhances──> [Offline/CPU Sample Dataset]

[Multilingual Support (EN/HI/OR)]
    ├──requires──> [BioBERT Sentiment Pipeline] (if pivot-translation) OR [IndicBERT/XLM-R]
    └──enhances──> [Interactive Clinical Dashboard]

[Urgency Detection Module]
    ├──enhances──> [BioBERT Sentiment Pipeline] (complementary triage signal)
    └──requires──> [Interactive Clinical Dashboard] (for triage alert display)

[Interactive Clinical Dashboard]
    ├──requires──> [BioBERT Sentiment Pipeline]
    ├──requires──> [SHAP Token-Level Explainability]
    ├──requires──> [Urgency Detection Module]
    ├──requires──> [Multilingual Support (EN/HI/OR)]
    └──requires──> [Model Benchmark Comparison Artifacts]
```

### Dependency Notes

- **Training & Evaluation before Dashboard:** The dashboard should load pre-computed benchmark artifacts (metrics JSON, ROC curves, confusion matrices) and saved model checkpoints rather than training models on startup.
- **SHAP depends on a unified prediction wrapper:** Wrapping the HuggingFace tokenizer + model into a deterministic `predict_proba(texts: list[str]) -> np.ndarray` function decouples SHAP from model internals, allowing SHAP to work uniformly across BioBERT, ClinicalBERT, and RoBERTa.
- **Multilingual Pivot vs Native:** If Hindi/Odia text is translated to English before BioBERT inference, both Sentiment and Urgency Detection work out-of-the-box with zero loss of biomedical domain fidelity, and SHAP highlights the translated English clinical terms alongside the original input.

## MVP Definition

### Launch With (v1)

Minimum viable product — complete, reproducible research pipeline + interactive clinical dashboard matching all active requirements in `PROJECT.md`.

- [x] **Reproducible Data Pipeline** — Cleveland Clinic + UCI Drug Review loaders + built-in sample e-consultation dataset
- [x] **BioBERT Sentiment Pipeline (Phase 1 & 2)** — Modular training, evaluation, and inference for binary & 3-class tasks
- [x] **Model Benchmark Comparison** — BioBERT vs ClinicalBERT vs RoBERTa on identical 3-class task with ROC-AUC, F1, and Confusion Matrix
- [x] **SHAP Token-Level Explainability** — Token attribution wrapper + visual red/blue token highlighting
- [x] **Urgency Detection Module** — Critical vs Non-Critical distress/pain triage flagging
- [x] **Multilingual Support (English, Hindi, Odia)** — Language detection + translation/multilingual routing into inference
- [x] **Interactive Clinical Dashboard** — Streamlit/Gradio UI integrating real-time analysis, SHAP highlights, urgency alerts, sample explorer, and benchmark comparison charts

### Add After Validation (v1.x)

Features to add once the core v1 pipeline and dashboard are verified end-to-end.

- [ ] **Batch CSV Upload & Export in Dashboard** — Allow clinicians/researchers to upload a CSV of e-consultations and download scored + urgency-flagged results
- [ ] **Aspect-Based Breakdown (Efficacy vs Side Effects vs Care Quality)** — Tag *what* aspect of care drove negative sentiment (clinical outcome vs administrative wait time)
- [ ] **Global SHAP Summary Across Filtered Batches** — Aggregate top sentiment-driving tokens dynamically based on dashboard filters

### Future Consideration (v2+)

Features explicitly deferred beyond v1.

- [ ] **Full Attention-Head Visualization (BertViz)** — Layer-by-layer attention inspection for NLP interpretability research
- [ ] **Standalone Automated Ablation Study Report Generator** — Automated hyperparameter/token-length ablation suite
- [ ] **Direct IndicBERT / XLM-RoBERTa Fine-Tuning on Native Odia Clinical Corpora** — Requires curated Odia clinical sentiment dataset

## Feature Prioritization Matrix

| Feature | User Value | Implementation Cost | Priority |
|---------|------------|---------------------|----------|
| Reproducible Data Pipeline + Sample Dataset | HIGH | LOW | P1 |
| BioBERT Sentiment Pipeline (Binary & 3-Class) | HIGH | MEDIUM | P1 |
| Evaluation Metrics Suite (Macro-F1, ROC-AUC, CM) | HIGH | LOW | P1 |
| SHAP Token-Level Explainability | HIGH | MEDIUM | P1 |
| BioBERT vs ClinicalBERT vs RoBERTa Benchmark | HIGH | MEDIUM | P1 |
| Urgency Detection Module | HIGH | MEDIUM | P1 |
| Multilingual Support (English, Hindi, Odia) | HIGH | MEDIUM | P1 |
| Interactive Clinical Dashboard (Streamlit/Gradio) | HIGH | MEDIUM | P1 |
| Batch CSV Upload & Export | MEDIUM | LOW | P2 |
| Aspect-Based Sentiment Tagging | MEDIUM | HIGH | P3 |
| BertViz Attention Visualization | LOW | MEDIUM | P3 |

**Priority key:**
- P1: Must have for v1 launch (directly maps to `PROJECT.md` active requirements)
- P2: Should have, add when possible
- P3: Nice to have, future consideration (v2+)

## Competitor Feature Analysis

| Feature | General Sentiment APIs (e.g., VADER / TextBlob / Generic BERT) | Commercial Healthcare VoC Platforms (e.g., Press Ganey / Qualtrics) | Our Approach |
|---------|---------------------------------------------------------------|---------------------------------------------------------------------|--------------|
| **Biomedical Jargon Understanding** | Poor — misclassifies clinical terms ("negative test", "chronic") | High — proprietary dictionaries | **BioBERT (`dmis-lab/biobert-base-cased-v1.1`)** fine-tuned on patient & drug feedback |
| **Explainability** | None (score only) or basic keyword matching | Topic/theme bucketing; rarely token-level attribution | **SHAP token-level attributions** with visual highlighting per consultation |
| **Model Benchmarking** | Single opaque model | Single proprietary model | **Transparent 3-way benchmark** (BioBERT vs ClinicalBERT vs RoBERTa) |
| **Urgency / Distress Triage** | Not supported | Alerting on survey thresholds (lagging) | **Real-time NLP urgency flagging** (Critical vs Non-Critical) on raw text |
| **Regional Indian Languages (Hindi, Odia)** | English-only or poor low-resource support | Major global languages; Odia unsupported | **Dedicated EN / HI / OR multilingual routing** for Indian e-consultations |
| **Reproducibility & Cost** | Free but inaccurate clinically | Expensive, closed-source SaaS | **Open, reproducible Python 3.12+ pipeline**, runnable on CPU or Colab |

## Sources

- Clinical NLP Sentiment Analysis & SHAP Dashboards: [Medium - Clinical NLP Sentiment & SHAP](https://medium.com), [NIH/PubMed Central](https://nih.gov), [Artera Healthcare Feedback Analytics](https://artera.io) (Confidence: HIGH)
- BioBERT vs ClinicalBERT vs RoBERTa Benchmarking on Drug Reviews: [arXiv](https://arxiv.org), [JISEM](https://jisem-journal.com), [ResearchGate](https://researchgate.net) (Confidence: HIGH)
- Healthcare E-Consultation Urgency & Triage Detection: [Stanford AI in Healthcare](https://stanford.edu), [NIH](https://nih.gov) (Confidence: MEDIUM)
- Hindi & Odia Multilingual Clinical NLP (IndicBERT, XLM-RoBERTa, IndicTrans2): [ACL Anthology](https://aclanthology.org), [AI4Bharat IndicCorp](https://irjmets.com) (Confidence: MEDIUM)

---
*Feature research for: Healthcare E-Consultation Domain-Aware Sentiment Analysis*
*Researched: 2026-12-01*
