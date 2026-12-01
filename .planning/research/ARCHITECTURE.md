# Architecture Research

**Domain:** Healthcare E-Consultation Domain-Aware Sentiment Analysis & Clinical Explainability (NLP + XAI + Dashboard)
**Researched:** 2026-12-01
**Confidence:** HIGH

## Standard Architecture

### System Overview

A reproducible biomedical NLP system separates **offline experimentation (data ingestion, training, benchmarking)** from **online clinical inference (multilingual routing, sentiment + urgency prediction, SHAP attribution, dashboard rendering)** through a shared **Model & Artifact Registry** and a **Config-Driven Core Library**.

```
┌───────────────────────────────────────────────────────────────────────────┐
│                         PRESENTATION LAYER                                │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │  Streamlit Clinical Dashboard (app/)                                │  │
│  │  • Live E-Consultation Analyzer (Text / Sample / Batch)             │  │
│  │  • SHAP Token Attribution Viewer (st.components.v1.html + getjs())  │  │
│  │  • Urgency Triage Banner & Confidence Gauges                        │  │
│  │  • Benchmark Comparison Tab (BioBERT vs ClinicalBERT vs RoBERTa)    │  │
│  └──────────────────────────────┬──────────────────────────────────────┘  │
├─────────────────────────────────┼─────────────────────────────────────────┤
│                         INFERENCE & XAI LAYER                             │
│  ┌──────────────────┐   ┌───────▼──────────┐   ┌───────────────────────┐  │
│  │ Multilingual     │   │ Inference        │   │ SHAP Explainability   │  │
│  │ Router           ├──►│ Orchestrator     ├──►│ Wrapper               │  │
│  │ (EN / HI / OR)   │   │ (Sentiment +     │   │ (shap.Explainer +     │  │
│  └──────────────────┘   │  Urgency Scorer) │   │  HTML/Token Extractor)│  │
│                         └───────▲──────────┘   └───────────────────────┘  │
├─────────────────────────────────┼─────────────────────────────────────────┤
│                    ARTIFACT & MODEL REGISTRY (artifacts/)                 │
│  ┌──────────────────┐   ┌───────┴──────────┐   ┌───────────────────────┐  │
│  │ Fine-Tuned       │   │ Evaluation       │   │ Cached Sample Data &  │  │
│  │ Checkpoints      │   │ Metrics & Plots  │   │ Translation Glossaries│  │
│  │ (BioBERT, etc.)  │   │ (JSON, PNG/SVG)  │   │ (Offline/CPU Ready)   │  │
│  └────────▲─────────┘   └────────▲─────────┘   └───────────────────────┘  │
├───────────┼──────────────────────┼────────────────────────────────────────┤
│           │     OFFLINE TRAINING & BENCHMARKING LAYER                     │
│  ┌────────┴─────────┐   ┌────────┴─────────┐   ┌───────────────────────┐  │
│  │ Data Ingestion   │   │ Trainer Engine   │   │ Benchmark Runner &    │  │
│  │ & Preprocessing  ├──►│ (PyTorch / HF    ├──►│ Evaluator             │  │
│  │ (Kaggle/HF/Local)│   │  AdamW, lr=2e-5) │   │ (ROC-AUC, F1, CM)     │  │
│  └──────────────────┘   └──────────────────┘   └───────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| Component | Responsibility | Typical Implementation |
|-----------|----------------|------------------------|
| **Config & Seed Manager** | Centralizes hyperparameters (`max_len=128`, `lr=2e-5`, `batch_size=16`, `epochs=3`), device selection (`cuda`/`mps`/`cpu`), and deterministic seeding (`random`, `numpy`, `torch`) | YAML configs + Python `dataclasses` or `OmegaConf` |
| **Data Ingestion & Preprocessing** | Loads Cleveland Clinic (binary), UCI Drug Review (3-class), and built-in sample e-consultation CSV; cleans text, maps ratings to sentiment labels, performs stratified 80/20 splits | `pandas`, `datasets` (HF), `kagglehub`/`opendatasets` with offline fallback |
| **Model Factory & Trainer** | Instantiates `AutoTokenizer` + `AutoModelForSequenceClassification` (`BioBERT`, `ClinicalBERT`, `RoBERTa`), runs fine-tuning loop, saves checkpoints + tokenizer | `torch`, `transformers`, `AdamW`, linear warmup scheduler |
| **Benchmark & Evaluation Engine** | Evaluates any saved checkpoint on identical validation/test splits; computes Accuracy, Precision, Recall, Macro/Weighted F1, per-class & macro ROC-AUC, and Confusion Matrix plots | `scikit-learn`, `matplotlib`, `seaborn`, JSON metric reports |
| **Multilingual Router** | Detects input language (`en`, `hi`, `or`) via Unicode script ranges + `langdetect`; translates Hindi/Odia to English while preserving original text for display | Script detector + NMT (`IndicTrans2` / `Helsinki-NLP` / `deep-translator` + clinical glossary fallback) |
| **Urgency Detection Module** | Scores clinical urgency (Critical vs Non-Critical) using distress/pain/anxiety signals + sentiment probability features | Hybrid clinical lexicon/regex rules + calibrated scoring or lightweight classifier |
| **SHAP Explainability Wrapper** | Wraps HF `text-classification` pipeline (`top_k=None`) in `shap.Explainer`; extracts token-level Shapley values and renders standalone HTML/JSON | `shap.Explainer`, `shap.plots.text(..., display=False)`, `shap.getjs()` |
| **Clinical Dashboard** | Interactive web UI for clinicians and researchers; caches loaded models in memory, runs live analysis, renders SHAP HTML and benchmark charts | `streamlit` (`@st.cache_resource`, `st.components.v1.html`) |

## Recommended Project Structure

```
rm_project/
├── configs/                        # Reproducible YAML experiment configurations
│   ├── base.yaml                   # Shared defaults (seed=42, max_len=128, split=0.8)
│   ├── biobert_binary.yaml         # Phase 1: Cleveland Clinic binary config
│   ├── biobert_3class.yaml         # Phase 2: UCI Drug Review 3-class config
│   └── benchmark.yaml              # Side-by-side BioBERT vs ClinicalBERT vs RoBERTa
├── data/
│   ├── sample/                     # Committed lightweight offline demo dataset (~50-100 rows)
│   │   └── sample_consultations.csv
│   ├── raw/                        # Gitignored downloaded Kaggle/HF datasets
│   └── processed/                  # Gitignored deterministic train/val splits
├── artifacts/                      # Gitignored trained checkpoints & benchmark outputs
│   ├── models/                     # Saved HF model + tokenizer directories
│   └── reports/                    # metrics.json, roc_curves.png, confusion_matrix.png
├── src/
│   └── healthcare_sentiment/       # Installable Python package (pyproject.toml)
│       ├── __init__.py
│       ├── config.py               # Typed config loader + device/seed utilities
│       ├── data/
│       │   ├── __init__.py
│       │   ├── loaders.py          # Kaggle/HF downloaders + offline sample loader
│       │   └── preprocessing.py    # Text cleaning, label mapping, stratified 80/20 split, PyTorch Dataset
│       ├── models/
│       │   ├── __init__.py
│       │   ├── factory.py          # Registry for BioBERT, ClinicalBERT, RoBERTa
│       │   ├── trainer.py          # Fine-tuning loop (CPU/GPU/Colab compatible)
│       │   └── evaluator.py        # Metrics (Acc, P, R, F1, ROC-AUC) + Confusion Matrix/ROC plots
│       ├── benchmark/
│       │   ├── __init__.py
│       │   └── runner.py           # Runs identical split across all 3 models, aggregates comparison table
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── predictor.py        # Unified inference service (loads checkpoint, returns probs + label)
│       │   ├── multilingual.py     # EN/HI/OR detection + translation-to-English router
│       │   └── urgency.py          # Critical vs Non-Critical urgency detection & distress signals
│       └── explainability/
│           ├── __init__.py
│           └── shap_explainer.py   # SHAP Explainer wrapper + HTML/token attribution serializer
├── app/
│   └── dashboard.py                # Streamlit Clinical Dashboard (imports healthcare_sentiment)
├── scripts/                        # Thin CLI entry points (also runnable from Colab cells)
│   ├── prepare_data.py
│   ├── train.py
│   ├── run_benchmark.py
│   └── evaluate.py
├── notebooks/                      # Thin Colab runner notebooks importing src/
│   └── colab_runner.ipynb
├── tests/                          # Unit & integration tests (mocked/tiny models for fast CI)
│   ├── test_preprocessing.py
│   ├── test_multilingual.py
│   ├── test_urgency.py
│   └── test_shap_wrapper.py
├── pyproject.toml                  # Package metadata, dependencies, pytest config
└── README.md
```

### Structure Rationale

- **`src/healthcare_sentiment/` (Installable Package):** Installing the package in editable mode (`pip install -e .`) ensures identical imports across local CLI scripts, Streamlit dashboard, pytest, and Google Colab (`!pip install -e .`) without `sys.path` hacks.
- **`scripts/` + `notebooks/colab_runner.ipynb`:** Keeping all logic in `src/` and making scripts/notebooks thin wrappers prevents code duplication between local execution and Colab A100 runs.
- **`data/sample/` committed to git:** Guarantees instant offline/CPU demoability in the dashboard and tests even when Kaggle credentials or internet access are unavailable.
- **`artifacts/` separated from `src/`:** Keeps large model weights and generated plots out of source control while giving the dashboard a predictable path to discover trained checkpoints and benchmark results.

## Architectural Patterns

### Pattern 1: Translate-then-Explain (Multilingual Routing for Domain-Specific English Transformers)

**What:** Because `dmis-lab/biobert-base-cased-v1.1` is pre-trained exclusively on English biomedical corpora (PubMed/PMC), non-English inputs (Hindi, Odia) are detected by Unicode script range (`\u0900-\u097F` for Devanagari/Hindi, `\u0B00-\u0B7F` for Odia) + `langdetect` fallback, translated to English, and then passed to BioBERT and SHAP. Both the original text and the English translation are returned to the UI.
**When to use:** Whenever a domain-specific English transformer outperforms generic multilingual models (mBERT/XLM-R) on clinical terminology, and low-resource Indic languages (Odia) must be supported without retraining BioBERT.
**Trade-offs:** Preserves BioBERT's biomedical accuracy and allows token-level SHAP explanations on the translated English clinical terms; however, translation latency and minor idiom drift must be mitigated with a clinical symptom glossary and clear UI display of the translated text.

```python
from dataclasses import dataclass

@dataclass
class RoutedText:
    original_text: str
    detected_lang: str          # "en", "hi", "or"
    english_text: str           # Passed to BioBERT + SHAP
    translation_used: bool
    translation_backend: str    # "none", "nmt", "glossary_fallback"
```

### Pattern 2: Decoupled Inference + SHAP Wrapper (`top_k=None` Pipeline)

**What:** Wrap the fine-tuned model and tokenizer in a HuggingFace `pipeline("text-classification", ..., top_k=None)` so it returns probability distributions across all classes (Negative, Neutral, Positive). Pass this pipeline into `shap.Explainer(hf_pipeline)`. Expose a clean Python method returning both structured token attributions and safe HTML (`shap.plots.text(shap_values[0], display=False)`).
**When to use:** For all transformer explainability in both batch evaluation scripts and the interactive dashboard.
**Trade-offs:** `shap.Explainer` on transformers runs multiple masked forward passes per text (~1–3s on CPU for `max_len=128`). Decoupling SHAP from the base `Predictor` lets the dashboard display sentiment + urgency *immediately* and compute SHAP on-demand or with a loading spinner.

```python
import shap
from transformers import pipeline

def build_shap_explainer(model, tokenizer, device: int = -1):
    clf_pipe = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        top_k=None,           # Required so SHAP receives all class probabilities
        truncation=True,
        max_length=128,
        device=device,
    )
    return shap.Explainer(clf_pipe)
```

### Pattern 3: Graceful CPU/Offline Fallback & Resource Caching

**What:** Every model loader and data loader checks hardware (`torch.cuda.is_available()`) and local artifact availability. In the Streamlit dashboard, models and SHAP explainers are decorated with `@st.cache_resource` so weights are loaded once per session, and if fine-tuned weights are not yet present locally, the app can fall back to the base/sample mode with a clear status banner.
**When to use:** Essential for academic prototypes that run on both Google Colab GPUs (for training/benchmarking) and local CPU laptops (for live demos).
**Trade-offs:** Slightly more boilerplate in `factory.py` and `dashboard.py`, but eliminates out-of-memory crashes and demo failures.

## Data Flow

### 1. Offline Training & Benchmarking Flow

```
[Kaggle / HuggingFace / sample_consultations.csv]
        │
        ▼ (loaders.py + preprocessing.py: clean text, map labels, stratified 80/20 split)
[data/processed/{dataset}_{train,val}.csv]
        │
        ├──────────────────────────┬──────────────────────────┐
        ▼                          ▼                          ▼
[BioBERT Trainer]          [ClinicalBERT Trainer]     [RoBERTa Trainer]
(max_len=128, lr=2e-5)     (identical split & cfg)    (identical split & cfg)
        │                          │                          │
        ▼                          ▼                          ▼
[artifacts/models/biobert] [artifacts/models/clinbert] [artifacts/models/roberta]
        │                          │                          │
        └──────────────────────────┼──────────────────────────┘
                                   ▼ (benchmark/runner.py + evaluator.py)
               [artifacts/reports/benchmark_metrics.json + ROC/CM plots]
```

### 2. Online Clinical Inference & Explainability Flow

```
[Clinician / User Input (EN / HI / OR text)]
        │
        ▼
[Multilingual Router] ──► Detects language; translates HI/OR → EN (if needed)
        │
        ├─────────────────────────────────────┐
        ▼                                     ▼
[Sentiment Predictor (BioBERT)]       [Urgency Detector]
(Positive / Neutral / Negative        (Pain/Distress/Anxiety signals
 + class probabilities)                + negative confidence → Critical/Normal)
        │                                     │
        ▼                                     │
[SHAP Explainer Wrapper]                      │
(Token-level Shapley values + HTML)           │
        │                                     │
        └──────────────────┬──────────────────┘
                           ▼
             [Streamlit Clinical Dashboard]
             • Sentiment Badge & Probabilities
             • Critical Urgency Alert (if flagged)
             • Interactive SHAP Token Highlighting
             • Original + Translated Text (if HI/OR)
```

## Scaling Considerations

| Scale | Architecture Adjustments |
|-------|--------------------------|
| **Prototype / Academic Demo (1–5 concurrent users, CPU/Colab)** | Single-process Streamlit app with `@st.cache_resource` holding 1 active fine-tuned model + SHAP explainer in memory. Pre-computed benchmark JSON/PNGs loaded from `artifacts/reports/`. |
| **Departmental Pilot (10–100 users)** | Separate FastAPI inference microservice from Streamlit frontend; offload SHAP computation to an async background worker or cache repeated consultation hashes. |
| **Hospital Production (Out of Scope for v1)** | Requires ONNX/TensorRT quantization, HIPAA-compliant audit logging, HL7/FHIR integration, and dedicated GPU inference serving (e.g., Triton). |

### Scaling Priorities

1. **First bottleneck (SHAP CPU latency):** Computing `shap.Explainer` on a 128-token BioBERT model takes noticeable time on CPU. Fix by computing sentiment + urgency first, caching SHAP results per input text (`@st.cache_data`), and limiting `max_evals` when running on CPU.
2. **Second bottleneck (Memory footprint of 3 models):** Loading BioBERT, ClinicalBERT, and RoBERTa simultaneously in the dashboard consumes ~1.5–2 GB RAM. Fix by loading only the selected inference model in the live analyzer tab and reading pre-computed JSON/plots for the Benchmark Comparison tab.

## Anti-Patterns

### Anti-Pattern 1: Notebook-Coupled Pipeline Logic

**What people do:** Keep data cleaning, label mapping, training loops, and plotting inside a single Colab `.ipynb` file and copy-paste snippets into `app.py`.
**Why it's wrong:** Leads to train/serve skew (different tokenization or label mapping in the dashboard vs training), breaks reproducibility, and makes unit testing impossible.
**Do this instead:** Put all preprocessing, model loading, and evaluation inside `src/healthcare_sentiment/` and have both `scripts/` and `notebooks/colab_runner.ipynb` call the exact same package functions.

### Anti-Pattern 2: Loading Transformer Models Inside Streamlit's Main Script Body

**What people do:** Instantiate `AutoModelForSequenceClassification.from_pretrained(...)` and `shap.Explainer(...)` at the top level of `dashboard.py` without caching.
**Why it's wrong:** Streamlit reruns the entire script on every button click or slider change, reloading ~440MB weights on every interaction and crashing with OOM.
**Do this instead:** Wrap model, tokenizer, and SHAP explainer initialization in `@st.cache_resource` functions.

### Anti-Pattern 3: Data Leakage Across Split or Benchmark Models

**What people do:** Apply oversampling/undersampling before the 80/20 train/validation split, or evaluate BioBERT, ClinicalBERT, and RoBERTa on different random splits.
**Why it's wrong:** Inflates validation accuracy/ROC-AUC artificially and invalidates model benchmark comparisons.
**Do this instead:** Perform a single deterministic stratified 80/20 split (`seed=42`) saved to `data/processed/`, and pass the exact same validation split to all three benchmarked models.

### Anti-Pattern 4: Passing Default HuggingFace Pipeline (`top_k=1`) to SHAP

**What people do:** Create `pipeline("text-classification", model=model, tokenizer=tokenizer)` with default settings and pass it to `shap.Explainer`.
**Why it's wrong:** Returns only the top predicted label instead of all class probabilities, causing SHAP to fail or produce incomplete multi-class explanations.
**Do this instead:** Always pass `top_k=None` (or `return_all_scores=True` on older `transformers` versions) when constructing the pipeline for SHAP.

## Integration Points

### External Services & Data Sources

| Service / Source | Integration Pattern | Notes |
|------------------|---------------------|-------|
| **HuggingFace Hub** | `AutoTokenizer` / `AutoModelForSequenceClassification` / `datasets` | Pin model IDs (`dmis-lab/biobert-base-cased-v1.1`, `emilyalsentzer/Bio_ClinicalBERT`, `roberta-base`); cache locally after first download |
| **Kaggle Datasets** | `kagglehub` / `opendatasets` in `data/loaders.py` | Requires API credentials; must gracefully fall back to `data/sample/sample_consultations.csv` if unconfigured |
| **Translation Backend (HI/OR → EN)** | Pluggable interface in `inference/multilingual.py` | Support offline NMT (e.g., `Helsinki-NLP/opus-mt-hi-en` / `IndicTrans2`) or lightweight translator with clinical phrase glossary fallback |

### Internal Boundaries & Suggested Build Order

| Boundary | Communication | Build Order Implication |
|----------|---------------|-------------------------|
| `config` ↔ `data` ↔ `models` | Typed config objects + `DataFrame` / PyTorch `Dataset` | **Build 1st:** Package skeleton, config, seed manager, and deterministic data loaders/splits |
| `models/trainer` ↔ `models/evaluator` | Saved HF checkpoint directory + validation `DataLoader` | **Build 2nd:** Core BioBERT Phase 1 (binary) & Phase 2 (3-class) training and evaluation |
| `models` ↔ `benchmark` | Identical split + uniform `ModelSpec` registry | **Build 3rd:** Multi-model benchmark runner (BioBERT vs ClinicalBERT vs RoBERTa) |
| `inference/multilingual` ↔ `inference/predictor` ↔ `inference/urgency` | `RoutedText` dataclass → `PredictionResult` dataclass | **Build 4th:** Inference orchestrator, HI/OR multilingual router, and urgency detection module |
| `inference/predictor` ↔ `explainability/shap_explainer` | HF `pipeline(..., top_k=None)` → `ExplanationResult` (tokens, values, HTML) | **Build 5th:** SHAP token-level attribution wrapper |
| `src/healthcare_sentiment` ↔ `app/dashboard.py` | Direct Python package imports + `artifacts/reports/` | **Build 6th:** Streamlit Clinical Dashboard integrating live analysis, SHAP, urgency, and benchmark views |

## Sources

- [HuggingFace Transformers Sequence Classification & Pipeline Docs](https://huggingface.co/docs/transformers/tasks/sequence_classification)
- [SHAP Text Explainer Documentation (`shap.Explainer` + HuggingFace Pipelines)](https://shap.readthedocs.io/en/latest/example_notebooks/text_examples/sentiment_analysis/Using%20custom%20functions%20and%20tokenizers.html)
- [Streamlit Custom Components (`st.components.v1.html`) & Resource Caching (`@st.cache_resource`)](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource)
- [BioBERT: Pre-trained Biomedical Language Representation Model (`dmis-lab/biobert-base-cased-v1.1`)](https://huggingface.co/dmis-lab/biobert-base-cased-v1.1)

---
*Architecture research for: Healthcare E-Consultation Domain-Aware Sentiment Analysis*
*Researched: 2026-12-01*
