# Project Research Summary

**Project:** Healthcare E-Consultation Domain-Aware Sentiment Analysis
**Domain:** Biomedical NLP, Clinical Explainability (XAI), Urgency Triage & Multilingual E-Consultation Analytics
**Researched:** 2026-12-01
**Confidence:** HIGH

## Executive Summary

This project is an academic-grade, reproducible biomedical NLP pipeline and interactive clinical decision-support dashboard for analyzing healthcare e-consultations. Experts build these systems by decoupling **offline experimentation** (deterministic data ingestion, transformer fine-tuning, and multi-model benchmarking) from **online inference and explainability** (multilingual routing, sentiment + urgency scoring, and token-level SHAP attribution) inside a shared installable Python package (`src/healthcare_sentiment/`), keeping notebook/CLI runners thin and preventing train/serve skew.

The recommended approach centers on **Python 3.12+**, **PyTorch 2.15**, **HuggingFace Transformers 5.24**, **SHAP 0.54**, and **Streamlit 1.67**. Rather than training a custom multilingual clinical model from scratch—which fails for low-resource Odia due to the lack of annotated Odia clinical corpora—the system uses a **Translate-then-Explain** architecture: deterministic Unicode script detection + `lingua` routes English, Hindi, and Odia inputs through an English translation bridge (`facebook/nllb-200-distilled-600M` offline or `deep-translator` on low-RAM CPU) into a fine-tuned **`dmis-lab/biobert-base-cased-v1.1`** classifier, benchmarked identically against **`Bio_ClinicalBERT`** and **`roberta-base`**. Urgency triage is implemented as a separate, recall-optimized module rather than a threshold on Negative sentiment.

The primary technical risks are silent data/tokenizer corruption and CPU latency bottlenecks: unescaped HTML entities and pre-split duplicate leakage in the UCI Drug Review dataset, Neutral-class collapse under a 6:1 Positive-to-Neutral skew, silent lowercasing of cased BioBERT (`do_lower_case=False`), `max_length=128` truncation of late-appearing adverse symptoms, `transformers` v5 `Trainer` API breaking changes (`eval_strategy`, `processing_class`, `dtype=torch.float32`), and 30–120s CPU freezes if SHAP is run uncached without `max_evals` caps. Each of these is mitigated cleanly by enforcing strict pre-split cleaning, model-bound tokenizers, decoupled urgency scoring, and Streamlit `@st.cache_resource` / `@st.cache_data` caching.

## Key Findings

### Recommended Stack

The stack targets full Python 3.12+ compatibility across local CPU laptops and Google Colab T4/A100 GPUs. Crucially, `shap>=0.50` is required to avoid legacy `numba`/`llvmlite` build failures on Python 3.12+, and `transformers>=5.0` requires updated `Trainer` keyword arguments (`eval_strategy=`, `processing_class=`) and explicit `dtype=torch.float32` during fine-tuning. See [STACK.md](./STACK.md) for full version constraints and installation commands.

**Core technologies:**
- **PyTorch (`2.15.0`) + Transformers (`5.24.1`) + Accelerate (`1.15.0`):** Unified fine-tuning and inference for `dmis-lab/biobert-base-cased-v1.1`, `emilyalsentzer/Bio_ClinicalBERT`, `FacebookAI/roberta-base`, and `facebook/nllb-200-distilled-600M`.
- **SHAP (`0.54.1`):** Native HuggingFace pipeline wrapping via `shap.Explainer` (`PartitionExplainer`) and HTML rendering via `shap.plots.text(..., display=False)`.
- **Streamlit (`1.67.0`):** Multi-tab clinical dashboard supporting `@st.cache_resource` model caching, `st.components.v1.html` SHAP rendering, urgency triage alerts, and benchmark charts.
- **Scikit-learn (`1.9.1`) + Datasets (`5.2.0`) + KaggleHub (`1.0.3`):** Deterministic stratified 80/20 splits, `compute_class_weight("balanced")` for imbalanced 3-class training, macro/per-class ROC-AUC, and cached dataset fetching.
- **Lingua (`2.2.0`) + Deep Translator (`1.11.4`):** Reliable short-text language detection (`en`, `hi`, `or`) and lightweight CPU translation fallback when 600M-parameter NLLB is too heavy.

### Expected Features

The feature landscape separates core academic/clinical expectations from high-value differentiators and out-of-scope production risks. See [FEATURES.md](./FEATURES.md) for the full prioritization matrix and competitor comparison.

**Must have (table stakes):**
- **Domain-Adaptive Sentiment Classification (Binary & 3-Class):** Fine-tuned BioBERT on Cleveland Clinic (binary) and UCI Drug Review (3-class) with `max_length=128`.
- **Reproducible Data Ingestion & Offline Sample Fallback:** Automated HuggingFace/Kaggle loaders with a committed `sample_consultations.csv` so CPU/offline demos never fail.
- **Comprehensive Evaluation Suite:** Accuracy, Macro/Weighted F1, per-class & macro ROC-AUC, and Confusion Matrix plots.
- **Token-Level SHAP Explainability:** Word-level attribution highlighting showing which clinical terms drove the sentiment prediction.
- **Interactive Clinical Dashboard & Sample Explorer:** Real-time text analysis, probability bars, and filterable sample e-consultation logs.

**Should have (competitive differentiators):**
- **3-Way Transformer Benchmark:** Identical-split comparison of `BioBERT` vs `Bio_ClinicalBERT` vs `RoBERTa-base`.
- **Clinical Urgency & Distress Triage Flagging:** Independent Critical vs Non-Critical flagging for acute pain, distress, and red-flag symptoms.
- **Multilingual E-Consultation Support (EN / HI / OR):** Native Devanagari, Odia, and code-mixed routing into the clinical pipeline.
- **Mixed-Sentiment & Negation Showcase:** Curated edge-case examples demonstrating biomedical nuance (e.g., efficacy + severe side effects).

**Defer (v2+ / anti-features):**
- **Batch CSV Upload/Export & Aspect-Based Tagging:** Useful v1.x enhancements after core validation.
- **Live EHR/HL7/FHIR Integration, Autonomous Triage, BertViz Attention Heads, Custom Odia Pre-Training:** Explicitly excluded from v1 due to compliance liability, noisy interpretability, and lack of labeled Odia clinical corpora.

### Architecture Approach

A modular installable package (`src/healthcare_sentiment/`) separates offline training/benchmarking from online inference/XAI and the Streamlit UI (`app/dashboard.py`), communicating through `configs/` (YAML) and `artifacts/` (saved checkpoints + pre-computed benchmark JSON/PNGs). See [ARCHITECTURE.md](./ARCHITECTURE.md) for component diagrams and data flows.

**Major components:**
1. **Config, Data & Model Factory (`config.py`, `data/`, `models/`):** Manages deterministic seeds, pre-split HTML cleaning/deduplication, stratified 80/20 splits, and model-bound tokenizers/trainers.
2. **Benchmark Runner (`benchmark/runner.py`):** Evaluates BioBERT, ClinicalBERT, and RoBERTa on the exact same validation split and exports `benchmark_metrics.json` and ROC/CM plots.
3. **Inference & Multilingual Router (`inference/`):** Detects `en`/`hi`/`or` via Unicode ranges + `lingua`, translates to English when needed, and runs decoupled Sentiment + Urgency scoring.
4. **SHAP Explainer & Clinical Dashboard (`explainability/`, `app/dashboard.py`):** Wraps `pipeline("text-classification", ..., top_k=None)` in `shap.Explainer`, aggregates `##` subwords to words, and renders cached HTML/charts in Streamlit.

### Critical Pitfalls

See [PITFALLS.md](./PITFALLS.md) for full warning signs, recovery strategies, and the phase-to-pitfall verification checklist.

1. **UCI Drug Review HTML Pollution, Duplicate Leakage & Neutral-Class Collapse:** Unescape HTML (`html.unescape()`) and deduplicate *before* the 80/20 split; use `compute_class_weight("balanced")` and monitor Neutral F1 / ROC-AUC instead of raw Accuracy.
2. **BioBERT `do_lower_case=False` & Benchmark Tokenizer Mismatch:** Explicitly pass `do_lower_case=False` for BioBERT and bind each benchmarked model (`BioBERT`, `ClinicalBERT`, `RoBERTa`) to its own `AutoTokenizer` so WordPiece and byte-level BPE special tokens never cross-contaminate.
3. **Silent `max_length=128` Truncation of Late-Appearing Symptoms:** Keep `max_length=128` for baseline parity, log truncation rates, and use head+tail chunking (or sliding-window max-pooling) in urgency/long-consultation inference so tail adverse effects are never dropped.
4. **SHAP Subword Fragmentation, `top_k=None` & CPU Timeouts:** Always pass `top_k=None` to the HF pipeline, merge `##` subword attributions into whole words, cap `max_evals` (150–200) on CPU, and cache with `@st.cache_resource` / `@st.cache_data`.
5. **Urgency False Negatives from Negation/Hedging & Odia Detection Failures:** Decouple Urgency from Negative sentiment with negation/temporal guards; use deterministic Unicode script checks (`\u0900-\u097F` Hindi, `\u0B00-\u0B7F` Odia) ahead of `lingua` and display both original and translated text in the UI.

## Implications for Roadmap

Based on component dependencies, architecture boundaries, and pitfall prevention, a **7-phase structure** is recommended:

### Phase 1: Project Foundation & Reproducible Data Pipeline
**Rationale:** Every downstream training, benchmarking, and demo component depends on clean, deterministic, leakage-free data and an installable package structure.
**Delivers:** `src/healthcare_sentiment/` package skeleton, YAML config/seed manager, Cleveland Clinic + UCI Drug Review loaders, offline `sample_consultations.csv`, HTML unescaping, pre-split deduplication, and stratified 80/20 splits.
**Addresses:** Reproducible Data Ingestion & Preprocessing, Offline/CPU Sample Dataset.
**Avoids:** Pitfall 2 (HTML entity artifacts, duplicate leakage across splits) and notebook-coupled pipeline skew.

### Phase 2: BioBERT Sentiment Pipeline (Binary & 3-Class)
**Rationale:** Establishes the core domain-adapted baseline model and evaluation harness before adding explainability or multi-model benchmarks.
**Delivers:** `models/factory.py`, `models/trainer.py`, `models/evaluator.py`, fine-tuned BioBERT checkpoints for Phase 1 (binary) and Phase 2 (3-class), and full metrics (Macro-F1, per-class ROC-AUC, Confusion Matrix).
**Uses:** `transformers` v5 `Trainer` (`eval_strategy`, `processing_class`, `dtype=torch.float32`, `adamw_torch`), `compute_class_weight("balanced")`.
**Avoids:** Pitfall 1 (`do_lower_case=False` silent lowercasing), Pitfall 2 (Neutral-class collapse), and Cleveland Clinic memorization.

### Phase 3: SHAP Token-Level Explainability
**Rationale:** Explainability wraps the fine-tuned sentiment pipeline and must be validated for word-level aggregation and CPU latency before dashboard integration.
**Delivers:** `explainability/shap_explainer.py` (`top_k=None` HF pipeline, `PartitionExplainer`, `##` subword-to-word merging, `shap.plots.text(..., display=False)` HTML serializer, and CPU `max_evals` tuning).
**Addresses:** Token-Level SHAP Explainability, Global + Local SHAP insights.
**Avoids:** Pitfall 4 (subword fragmentation, OOD masking, CPU timeouts, missing `top_k=None`).

### Phase 4: Side-by-Side Model Benchmark (BioBERT vs ClinicalBERT vs RoBERTa)
**Rationale:** With the single-model pipeline and evaluation harness proven, all three architectures can be trained and compared fairly on the identical Phase 1 split.
**Delivers:** `benchmark/runner.py`, comparative `benchmark_metrics.json`, overlaid ROC-AUC curves, and confusion matrix comparisons across `BioBERT`, `Bio_ClinicalBERT`, and `RoBERTa-base`.
**Addresses:** Side-by-Side Transformer Benchmark differentiator.
**Avoids:** Pitfall 1 (WordPiece vs BPE tokenizer mismatch) and RAM OOM (sequential model loading + `torch.cuda.empty_cache()`).

### Phase 5: Clinical Urgency & Distress Triage Module
**Rationale:** Urgency is orthogonal to sentiment polarity and requires dedicated negation, hedging, and long-text tail handling.
**Delivers:** `inference/urgency.py` (Critical vs Non-Critical scoring, high-recall clinical red-flag + negation/temporal guards, head+tail >128-token chunking, and adversarial test suite).
**Addresses:** Clinical Urgency & Distress Triage Flagging, Mixed-Sentiment & Negation Handling.
**Avoids:** Pitfall 3 (silent >128-token tail truncation) and Pitfall 5 (negation/hedging false negatives).

### Phase 6: Multilingual E-Consultation Support (English, Hindi, Odia)
**Rationale:** Plugs into the validated English BioBERT + Urgency + SHAP pipeline via the Translate-then-Explain pattern.
**Delivers:** `inference/multilingual.py` (Unicode range pre-filter + `lingua`, `nllb-200-distilled-600M` / `deep-translator` + offline clinical glossary fallback, `RoutedText` preserving original + translated text).
**Addresses:** Multilingual E-Consultation Support (EN / HI / OR).
**Avoids:** Pitfall 6 (`langdetect` Odia/Hindi failures, code-mixing errors, and translation-SHAP token misalignment).

### Phase 7: Interactive Clinical Dashboard (Streamlit)
**Rationale:** Integrates all verified backend modules and pre-computed benchmark artifacts into a clinician-ready, CPU-responsive web UI.
**Delivers:** `app/dashboard.py` with live e-consultation analyzer, Critical urgency alert banners, SHAP HTML token highlights (`st.components.v1.html` + `shap.getjs()`), sample explorer, and Benchmark Comparison tab.
**Addresses:** Interactive Real-Time Inference Dashboard, Batch/Sample Explorer, CPU/GPU Caching.
**Avoids:** Streamlit rerun OOM/hangs (`@st.cache_resource` / `@st.cache_data`), raw HTML XSS (`html.escape()`), and missing clinical prototype disclaimers.

### Phase Ordering Rationale

- **Dependencies first:** Data splits (Phase 1) precede single-model training (Phase 2), which precedes SHAP wrapping (Phase 3) and 3-way benchmarking (Phase 4).
- **Decoupled risk isolation:** Building Urgency (Phase 5) and Multilingual Routing (Phase 6) as independent `inference/` modules keeps them testable against adversarial negation and Odia/Hindi fixtures before UI wiring (Phase 7).
- **Memory & latency safety:** Pre-computing benchmark artifacts in Phase 4 allows Phase 7's dashboard to display 3-model comparisons from JSON/PNGs without loading three 440MB models simultaneously.

### Research Flags

Phases likely needing deeper research/validation during planning:
- **Phase 5 (Urgency Detection):** Domain-specific clinical negation/hedging rules and head+tail >128-token chunking thresholds benefit from targeted adversarial test design during planning.
- **Phase 6 (Multilingual EN/HI/OR):** Code-mixed Hinglish/Odianglish handling and offline NLLB-200 memory/latency trade-offs on CPU need concrete fallback verification during planning.

Phases with standard, well-documented patterns (can skip `research-phase`):
- **Phase 1 (Data Pipeline):** Standard `pandas`/`datasets`/`scikit-learn` preprocessing and stratified splitting.
- **Phase 2 (BioBERT Training):** Standard HuggingFace `Trainer` fine-tuning with verified v5 API signatures.
- **Phase 3 (SHAP Explainability):** Well-documented `shap.Explainer` + HF `pipeline(..., top_k=None)` pattern.
- **Phase 4 (Model Benchmark):** Identical harness applied across 3 `AutoModel` checkpoints.
- **Phase 7 (Streamlit Dashboard):** Standard `@st.cache_resource` + `st.components.v1.html` integration.

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | HIGH | PyPI versions, Python 3.12+ wheel compatibility, HuggingFace model IDs, and `transformers` v5 breaking changes verified. |
| Features | HIGH | Clear consensus on clinical NLP table stakes, SHAP explainability, and v1 anti-features; Odia clinical NLP literature is sparser (MEDIUM). |
| Architecture | HIGH | Standard separation of offline training (`src/`), artifact registry (`artifacts/`), and cached Streamlit presentation (`app/`). |
| Pitfalls | HIGH | Concrete, verifiable failure modes covering UCI Drug Review leakage, BioBERT casing, `max_length=128` truncation, SHAP CPU latency, and Odia Unicode detection. |

**Overall confidence:** HIGH

### Gaps to Address

- **Code-mixed Romanized Hindi/Odia (Hinglish/Odianglish):** NMT models (`NLLB-200`) expect native Devanagari/Odia scripts; Romanized inputs will need either lightweight transliteration/glossary rules or a documented native-script / English-clinical-term scope boundary in Phase 6.
- **CPU RAM budget for NLLB-200 vs `deep-translator`:** Loading `facebook/nllb-200-distilled-600M` alongside BioBERT on an 8GB CPU-only laptop may pressure RAM; Phase 6 planning should verify lazy-loading/unloading or automatic `deep-translator` + glossary fallback on CPU.
- **Urgency Ground-Truth Calibration:** Neither Cleveland Clinic nor UCI Drug Review ships native Critical/Non-Critical triage labels; Phase 5 planning must define and validate a transparent, high-recall clinical red-flag + assertion-status evaluation suite.

## Sources

### Primary (HIGH confidence)
- PyPI & official package releases verified via web search (2026-12-01): `torch` (`2.15.0`), `transformers` (`5.24.1`), `shap` (`0.54.1`), `streamlit` (`1.67.0`), `scikit-learn` (`1.9.1`), `datasets` (`5.2.0`), `accelerate` (`1.15.0`), `kagglehub` (`1.0.3`), `lingua-language-detector` (`2.2.0`)
- HuggingFace Hub model cards & v5 migration docs: `dmis-lab/biobert-base-cased-v1.1`, `emilyalsentzer/Bio_ClinicalBERT`, `FacebookAI/roberta-base`, `facebook/nllb-200-distilled-600M`
- SHAP & Streamlit documentation: `shap.Explainer` (`PartitionExplainer`), `shap.plots.text(..., display=False)`, `shap.getjs()`, `@st.cache_resource`, `st.components.v1.html`

### Secondary (MEDIUM confidence)
- Published UCI Drug Review (`Drugs.com`) preprocessing post-mortems and BioBERT vs ClinicalBERT vs RoBERTa benchmarking literature (arXiv, PubMed Central, ACL Anthology)
- Clinical NLP assertion/negation literature (NegEx, hedging, false-negative risks in clinical triage) and Indic/Odia (`U+0B00–U+0B7F`) NLP studies

---
*Research completed: 2026-12-01*
*Ready for roadmap: yes*
