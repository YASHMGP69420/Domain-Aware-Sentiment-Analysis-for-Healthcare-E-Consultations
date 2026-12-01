<!-- GSD:project-start source:PROJECT.md -->

## Project

**Domain-Aware Sentiment Analysis for Healthcare E-Consultations**

A reproducible, domain-adaptive, and explainable NLP system for analyzing patient sentiment and clinical urgency in healthcare e-consultations and medical feedback. Built around biomedical transformers (`dmis-lab/biobert-base-cased-v1.1`) and SHAP token-level explainability, it provides both a modular Python training/benchmarking/evaluation pipeline and an interactive clinical dashboard for clinicians and researchers.

**Core Value:** Clinicians and researchers can accurately classify patient sentiment in medical text (including clinical jargon, distress, and mixed emotions) and inspect token-level SHAP explanations so every prediction is transparent and trustworthy.

### Constraints

- **Tech Stack**: Python 3.12+, PyTorch, HuggingFace Transformers, SHAP, Scikit-learn, Streamlit/Gradio — Must align with the research report and run on local CPU/GPU as well as Google Colab.
- **Domain Fidelity**: Must preserve biomedical tokenization (`dmis-lab/biobert-base-cased-v1.1`, WordPiece, max_len=128) and standard hyperparameters (AdamW, lr=2e-5) for reproducible baselines.
- **Offline/CPU Demoability**: Must include a lightweight sample dataset and graceful CPU fallback so the dashboard and inference work even without Kaggle credentials or an A100 GPU.

<!-- GSD:project-end -->

<!-- GSD:stack-start source:research/STACK.md -->

## Technology Stack

## Recommended Stack

### Core Technologies

| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| **Python** | `3.12+` | Runtime environment | Matches target local and Google Colab environments; full wheel support across PyTorch 2.x, Transformers 5.x, and SHAP 0.50+. |
| **PyTorch** (`torch`) | `2.15.0` (`>=2.10,<3`) | Deep learning backend | Industry-standard tensor/autograd engine for HuggingFace Transformers; clean CUDA 12.x and CPU wheel separation for local/Colab portability. |
| **Transformers** (`transformers`) | `5.24.1` (`>=5.0,<6`) | Biomedical & multilingual transformer fine-tuning/inference | Hosts `dmis-lab/biobert-base-cased-v1.1`, `emilyalsentzer/Bio_ClinicalBERT`, `FacebookAI/roberta-base`, and `facebook/nllb-200-distilled-600M` under a unified `AutoModel` / `Trainer` API. |
| **SHAP** (`shap`) | `0.54.1` (`>=0.50,<1`) | Token-level Explainable AI (XAI) | `shap>=0.50` dropped legacy `numba`/`llvmlite` blockers for Python 3.12+ and natively wraps HuggingFace tokenizers/pipelines via `shap.Explainer` and `shap.plots.text(..., display=False)`. |
| **Streamlit** (`streamlit`) | `1.67.0` (`>=1.60,<2`) | Interactive Clinical Dashboard | Best fit for multi-view clinical analytics (real-time consultation analyzer, urgency triage badges, SHAP HTML token highlights via `st.components.v1.html`, and benchmark Matplotlib/Seaborn charts). |
| **Scikit-learn** (`scikit-learn`) | `1.9.1` (`>=1.7,<2`) | Splits, class-imbalance weighting, and evaluation metrics | Standard implementation of stratified 80/20 splits, `compute_class_weight("balanced")` for the imbalanced 3-class UCI Drug Review dataset, macro/per-class ROC-AUC, F1, and confusion matrices. |

### Supporting Libraries

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| **HuggingFace Datasets** (`datasets`) | `5.2.0` (`>=5.0,<6`) | Dataset loading, tokenization mapping, Arrow caching | Loading UCI Drug Review / HuggingFace datasets and running batched `.map()` WordPiece tokenization (`max_length=128`). |
| **Accelerate** (`accelerate`) | `1.15.0` (`>=1.10,<2`) | Device placement & mixed-precision training | Required by `transformers.Trainer` for seamless CPU, single-GPU, and Colab T4/A100 execution without code changes. |
| **KaggleHub** (`kagglehub`) | `1.0.3` (`>=1.0,<2`) | Programmatic Kaggle dataset download | Downloading Cleveland Clinic Patient Feedback and Kaggle mirrors with built-in local caching (replaces legacy `kaggle` CLI). |
| **Lingua** (`lingua-language-detector`) | `2.2.0` (`>=2.1,<3`) | Offline language detection (`en`, `hi`, `or`) | Identifying English, Hindi (`hin_Deva`), and Odia (`ory_Orya`) on short or noisy e-consultation snippets where `langdetect` fails. |
| **Deep Translator** (`deep-translator`) | `1.11.4` (`>=1.11,<2`) | Lightweight online translation fallback | Low-RAM CPU demos when loading a 600M-parameter local NLLB model is impractical; use `facebook/nllb-200-distilled-600M` via `transformers` for offline translation. |
| **Pandas** (`pandas`) | `3.1.2` (`>=3.0,<4`) | Tabular preprocessing & benchmark aggregation | Cleaning review text, mapping 1–10 ratings to 3-class sentiment (`Negative`/`Neutral`/`Positive`), and exporting benchmark tables. |
| **NumPy** (`numpy`) | `2.5.5` (`>=2.2,<3`) | Numerical arrays & logit/probability math | Softmax/logit transforms for SHAP wrappers and metric arrays. |
| **SciPy** (`scipy`) | `>=1.14,<2` | Logit link function (`scipy.special.logit`) | Transforming clipped softmax probabilities into log-odds space for additive SHAP text explanations. |
| **Matplotlib** (`matplotlib`) | `3.11.2` (`>=3.10,<4`) | ROC-AUC curves & training/benchmark plots | Generating publication-grade ROC curves and metric bar charts embedded in Streamlit. |
| **Seaborn** (`seaborn`) | `0.13.2` (`>=0.13,<0.14`) | Confusion matrix heatmaps & class distributions | Clean annotated heatmaps for BioBERT vs ClinicalBERT vs RoBERTa error analysis. |

### Pre-Trained Model Registry (HuggingFace Hub)

| Role | Model ID | Tokenizer / Architecture | Why Selected |
|------|----------|--------------------------|--------------|
| **Primary Sentiment Backbone** | `dmis-lab/biobert-base-cased-v1.1` | WordPiece (cased), BERT-base | Preserves exact baseline from prior research (87.09% val acc, 0.94 macro ROC-AUC on UCI Drug Review); biomedical vocabulary handles clinical terminology. |
| **Clinical Benchmark 1** | `emilyalsentzer/Bio_ClinicalBERT` | WordPiece (cased), BERT-base | Pre-trained on MIMIC-III clinical notes; directly tests whether clinical-note pre-training outperforms PubMed-trained BioBERT on patient feedback. |
| **General-Domain Benchmark 2** | `FacebookAI/roberta-base` | Byte-level BPE, RoBERTa-base | Strong general-domain baseline to quantify the value of biomedical domain adaptation. *(Optional biomedical RoBERTa variant: `allenai/biomed_roberta_base`.)* |
| **Offline Multilingual Bridge** | `facebook/nllb-200-distilled-600M` | SentencePiece, Seq2Seq | Natively supports Odia (`ory_Orya`), Hindi (`hin_Deva`), and English (`eng_Latn`) offline, routing translated text to BioBERT so clinical SHAP explanations remain consistent. |
| **Multilingual Encoder Alternative** | `ai4bharat/indic-bert` (or `IndicBERTv2`) | SentencePiece, ALBERT/BERT | Use if fine-tuning a native multilingual classifier directly on Indic + English data without a translation step. |

### Development Tools

| Tool | Version | Purpose | Notes |
|------|---------|---------|-------|
| **uv** | Latest | Fast dependency & virtual environment management | Resolves Python 3.12+ lockfiles 10–100x faster than `pip`; standard `requirements.txt` export keeps Google Colab `pip install -r requirements.txt` seamless. |
| **Pytest** | `9.2.0` | Unit & integration testing | Test data loaders, SHAP wrapper shapes, urgency scoring thresholds, and CPU inference smoke tests. |
| **Ruff** | `0.17.4` | Linting & formatting | Replaces `flake8` + `black` + `isort` with a single fast tool. |

## Installation

# 1. PyTorch (choose CUDA 12.8 for GPU or CPU-only for lightweight local/CI)

# OR CPU-only:

# pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Core ML, Explainability & Dashboard

# 3. Data, Visualization, Kaggle & Multilingual Support

# 4. Dev dependencies

## Alternatives Considered

| Recommended | Alternative | When to Use Alternative |
|-------------|-------------|-------------------------|
| **Streamlit** (`1.67.0`) | **Gradio** (`6.32.0`) | Use Gradio if the primary goal is exposing a quick REST API endpoint alongside a single-form HuggingFace Spaces demo; Streamlit is superior for multi-tab clinical dashboards with benchmark plots and batch uploads. |
| **Translate-to-English (`NLLB-200`) + BioBERT** | **Direct Multilingual (`ai4bharat/indic-bert` or `xlm-roberta-base`)** | Use IndicBERT/XLM-R if you have labeled Hindi/Odia clinical training data; without labeled Indic clinical sentiment data, translating to English preserves BioBERT's biomedical accuracy and English SHAP interpretability. |
| **KaggleHub** (`1.0.3`) | **Kaggle CLI** (`kaggle`) | Use `kaggle` only if you need competition submissions or kernel management; `kagglehub` is cleaner and caches datasets automatically. |
| **Lingua** (`2.2.0`) | **fastText LID / langdetect** | Use `lingua` for short clinical texts and Odia script accuracy; `langdetect` frequently misclassifies short strings and lacks reliable Odia support. |

## What NOT to Use

| Avoid | Why | Use Instead |
|-------|-----|-------------|
| `shap < 0.50` | Older SHAP releases depend on `numba`/`llvmlite` pins that break or fail to build on Python 3.12+. | `shap>=0.50` (`0.54.1`) |
| `evaluation_strategy=` and `tokenizer=` in `transformers.Trainer` | Removed in `transformers` v5.x (`5.0+`), causing `TypeError: unexpected keyword argument`. | `eval_strategy=` and `processing_class=` |
| `from_pretrained(..., dtype="auto")` during BERT fine-tuning | `transformers` v5 defaults to `dtype="auto"`, which can cause silent half-precision `AdamW` weight updates if checkpoints are fp16/bf16. | Explicitly pass `dtype=torch.float32` (unless using `fp16=True`/`bf16=True` mixed precision in `TrainingArguments`) and `optim="adamw_torch"`. |
| `from transformers import AdamW` | Deprecated/removed in `transformers` v5 in favor of native PyTorch optimizers. | `torch.optim.AdamW` or `TrainingArguments(optim="adamw_torch")` |
| `langdetect` for Odia/Hindi | Unreliable on short medical feedback (<10 words) and poor support for Odia (`ory_Orya`) script. | `lingua-language-detector` (`2.2.0`) |
| Legacy `kaggle` package for dataset fetching | Requires manual zip extraction and verbose `KaggleApi().authenticate()` boilerplate. | `kagglehub.dataset_download(...)` |

## Stack Patterns by Variant

- Skip loading `facebook/nllb-200-distilled-600M` in memory; route non-English (`hi`/`or`) text through `deep-translator` (or an offline phrase dictionary fallback) and load pre-trained/fine-tuned BioBERT in `torch.float32` on CPU with `max_length=128`.
- Limit SHAP `max_evals` (e.g., `max_evals=200`) for interactive <2s response times on CPU.
- Enable `fp16=True` (T4) or `bf16=True` (A100) in `TrainingArguments` with `optim="adamw_torch"`, `learning_rate=2e-5`, `per_device_train_batch_size=16`, `num_train_epochs=3`, `eval_strategy="epoch"`.
- Run `facebook/nllb-200-distilled-600M` on GPU for fully offline Odia/Hindi → English translation.

## Version Compatibility

| Package A | Compatible With | Notes |
|-----------|-----------------|-------|
| `python@3.12+` | `torch@2.15.0`, `shap@0.54.1`, `transformers@5.24.1` | All recommended packages ship Python 3.12+ wheels; avoid `shap<0.50`. |
| `transformers@5.24.1` | `accelerate@1.15.0`, `datasets@5.2.0` | Use v5 `Trainer` signatures (`eval_strategy`, `processing_class`). |
| `shap@0.54.1` | `streamlit@1.67.0` | Render `shap.plots.text(shap_values[0], display=False)` inside `st.components.v1.html(html_str, height=300, scrolling=True)`. |
| `shap@0.54.1` | `gradio@6.32.0` | Render `shap.plots.text(shap_values[0], display=False)` inside `gr.HTML(...)`. |

## Sources

- PyPI & official package releases verified via web search (2026-12-01): `torch` (`2.15.0`), `transformers` (`5.24.1`), `datasets` (`5.2.0`), `accelerate` (`1.15.0`), `shap` (`0.54.1`), `streamlit` (`1.67.0`), `gradio` (`6.32.0`), `scikit-learn` (`1.9.1`), `pandas` (`3.1.2`), `numpy` (`2.5.5`), `matplotlib` (`3.11.2`), `seaborn` (`0.13.2`), `kagglehub` (`1.0.3`), `lingua-language-detector` (`2.2.0`), `deep-translator` (`1.11.4`), `pytest` (`9.2.0`), `ruff` (`0.17.4`) — **HIGH confidence**.
- HuggingFace Hub model IDs verified: `dmis-lab/biobert-base-cased-v1.1`, `emilyalsentzer/Bio_ClinicalBERT`, `FacebookAI/roberta-base`, `allenai/biomed_roberta_base`, `facebook/nllb-200-distilled-600M`, `ai4bharat/indic-bert` — **HIGH confidence**.
- `transformers` v5 breaking changes (`eval_strategy`, `processing_class`, `dtype="auto"`, `optim="adamw_torch"`) verified via HuggingFace v5 migration docs/guides — **HIGH confidence**.
- `shap.plots.text(..., display=False)` HTML embedding in Streamlit/Gradio verified via SHAP documentation and community references — **HIGH confidence**.

<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->

## Conventions

Conventions not yet established. Will populate as patterns emerge during development.
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->

## Architecture

Architecture not yet mapped. Follow existing patterns found in the codebase.
<!-- GSD:architecture-end -->

<!-- GSD:skills-start source:skills/ -->

## Project Skills

No project skills found. Add skills to any of: `.agents/skills/`, `.agents/skills/`, `.cursor/skills/`, `.github/skills/`, or `.codex/skills/` with a `SKILL.md` index file.
<!-- GSD:skills-end -->

<!-- GSD:workflow-start source:GSD defaults -->

## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `/gsd-fast` for a trivial task inline, with no subagents and no PLAN.md
- `/gsd-quick` for small fixes, doc updates, and ad-hoc tasks
- `/gsd-debug` for investigation and bug fixing
- `/gsd-execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->

<!-- GSD:profile-start -->

## Developer Profile

> Profile not yet configured. Run `/gsd-profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->
