# Domain-Aware Sentiment Analysis for Healthcare E-Consultations — Walkthrough & Defense Guide

> **Audience:** Examiners (Viva / End-Term Defense) and Developers onboarding onto the codebase.  
> **Core Stack:** Python 3.12+, PyTorch, HuggingFace `transformers`, `shap` (`PartitionExplainer`), `scikit-learn`, `lingua-language-detector`, `deep-translator` / `NLLB-200`, Streamlit.

---

## 1. Project Overview & Core Value

General-purpose sentiment analyzers fail on clinical and patient-feedback text because medical terminology (*"metastasis"*, *"bradycardia"*, *"chemotherapy"*, *"dosage"*), negation (*"no chest pain"*), and mixed emotions (*"the doctor was kind, though the wait was 3 hours"*) are misread as generic polarity.

This project delivers a **reproducible, domain-adaptive, and explainable NLP system** for healthcare e-consultations:
1. **Biomedical Sentiment Classification:** Fine-tunes `dmis-lab/biobert-base-cased-v1.1` (WordPiece, `max_length=128`, `AdamW`, `lr=2e-5`) on 3-class sentiment (`Negative`, `Neutral`, `Positive`).
2. **Token-Level Explainability (XAI):** Wraps the classifier with `shap.Explainer` (`PartitionExplainer` + `logit` link) and merges WordPiece `##` subwords into readable whole words so clinicians see *why* a prediction was made.
3. **Decoupled Clinical Urgency Triage:** Rules-based urgency detector (`HIGH`, `MEDIUM`, `LOW`) with negation awareness and clause-level chunking, independent of sentiment polarity.
4. **Multilingual Support (EN / HI / OR):** Offline language detection (`lingua-language-detector`) + translation to English (`deep-translator` online or `facebook/nllb-200-distilled-600M` offline) before BioBERT + SHAP so clinical explanations remain consistent.
5. **Interactive Clinical Dashboard:** Multi-tab Streamlit app (`app/dashboard.py`) with real-time analysis, urgency badges, SHAP HTML highlights, batch CSV triage, and model benchmark comparison.

---

## 2. End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    A["Raw Patient Text (EN / HI / OR)"] --> B["Language Detection (detect.py: lingua + Unicode script fallback)"]
    B -->|en| D["English Clinical Text"]
    B -->|hi / or| C["Translation Bridge (translate.py: deep-translator / NLLB-200 / phrase fallback)"]
    C --> D
    D --> E["Clinical Urgency Triage (detector.py: negation + clause chunking)"]
    D --> F["BioBERT Classifier (biobert.py / predict.py: WordPiece, max_len=128)"]
    F --> G["SHAP Explainer (shap_explainer.py: PartitionExplainer + logit link + ## merge)"]
    E --> H["Unified ClinicalResult (pipeline.py)"]
    F --> H
    G --> H
    H --> I["Streamlit Clinical Dashboard (app/dashboard.py) & CLI (scripts/)"]
```

---

## 3. File-by-File Map ("Where is What?")

### Core Package (`src/healthcare_sentiment/`)
- `src/healthcare_sentiment/config.py` — Typed `ProjectConfig` dataclasses loaded from YAML (`configs/base.yaml`), including `DataConfig`, `ModelConfig`, `TrainConfig`, `ExplainConfig`, `MultilingualConfig`.
- `src/healthcare_sentiment/pipeline.py` — End-to-end `ClinicalPipeline` orchestrating language detection → translation → urgency triage → BioBERT sentiment → optional SHAP explanation into a `ClinicalResult`.
- `src/healthcare_sentiment/data/loaders.py` — Dataset loaders for UCI Drug Review (`load_uci_drug_review`), Cleveland Clinic (`load_cleveland_clinic`), and offline sample data (`data/sample/sample_consultations.csv`).
- `src/healthcare_sentiment/data/preprocessing.py` — HTML unescaping, whitespace normalization, and 1–10 rating → 3-class sentiment mapping (`1–4` → `Negative`, `5–6` → `Neutral`, `7–10` → `Positive`).
- `src/healthcare_sentiment/data/splits.py` — Pre-split deduplication, stratified train/val/test splitting, and `compute_class_weight("balanced")` saved to `class_weights.json`.
- `src/healthcare_sentiment/models/biobert.py` — `BioBERTClassifier` loader/saver using `AutoTokenizer` (`do_lower_case=False`) and `AutoModelForSequenceClassification` (`torch.float32`).
- `src/healthcare_sentiment/models/trainer.py` — `transformers.Trainer` wrapper with `WeightedTrainer` (custom `CrossEntropyLoss` using `class_weights.json`), `eval_strategy="epoch"`, `processing_class=tokenizer`, and `optim="adamw_torch"`.
- `src/healthcare_sentiment/models/evaluate.py` — Macro/per-class F1, accuracy, ROC-AUC, and confusion matrix computation + Matplotlib/Seaborn plotters.
- `src/healthcare_sentiment/models/predict.py` — `SentimentPredictor` for single/batch inference with `torch.no_grad()` and softmax probabilities.
- `src/healthcare_sentiment/models/benchmark.py` — Multi-model benchmark runner comparing `dmis-lab/biobert-base-cased-v1.1`, `emilyalsentzer/Bio_ClinicalBERT`, and `FacebookAI/roberta-base`.
- `src/healthcare_sentiment/explainability/shap_explainer.py` — `ClinicalSHAPExplainer` using `shap.Explainer(..., algorithm="partition")` with clipped softmax + `scipy.special.logit`, WordPiece `##` subword merging, and `shap.plots.text(..., display=False)` HTML export.
- `src/healthcare_sentiment/urgency/detector.py` — `UrgencyDetector` for `HIGH` / `MEDIUM` / `LOW` clinical triage with negation handling (e.g., *"no chest pain"*) and clause-level chunking.
- `src/healthcare_sentiment/multilingual/detect.py` — `LanguageDetector` supporting `en`, `hi`, and `or` via `lingua-language-detector` with Devanagari/Odia Unicode script fallback.
- `src/healthcare_sentiment/multilingual/translate.py` — `Translator` supporting online `deep-translator`, offline `facebook/nllb-200-distilled-600M`, and a deterministic offline phrase fallback.

### CLI Scripts (`scripts/`)
- `scripts/prepare_data.py` — Downloads/loads datasets, runs preprocessing + deduplication + stratified splits, and writes `data/processed/` + `class_weights.json`.
- `scripts/train.py` — Trains `BioBERTClassifier` using `configs/base.yaml` and saves checkpoints + evaluation metrics.
- `scripts/predict.py` — Runs CLI sentiment inference on text or CSV files.
- `scripts/explain.py` — Generates SHAP token-level explanations and saves HTML visualizations.
- `scripts/benchmark.py` — Runs multi-model comparison (BioBERT vs. Bio_ClinicalBERT vs. RoBERTa-base) and outputs comparison tables/plots.

### App, Configs, Data, Artifacts & Tests
- `app/dashboard.py` — Interactive 4-tab Streamlit clinical dashboard (Live Consultation Analyzer, Batch Triage, Model Benchmarks, About/Methodology).
- `configs/base.yaml` — Central hyperparameters (`model_name: dmis-lab/biobert-base-cased-v1.1`, `max_length: 128`, `learning_rate: 2e-5`, `epochs: 3`, `batch_size: 16`).
- `data/` — `data/sample/sample_consultations.csv` (offline demo data), `data/raw/`, and `data/processed/`.
- `artifacts/` — Saved model checkpoints, `class_weights.json`, benchmark CSVs, and SHAP HTML outputs (generated at runtime).
- `tests/` — Pytest suite covering config, loaders, preprocessing, splits, models, evaluator, predictor, explainability, benchmark, urgency, multilingual, and dashboard.

---

## 4. "Why Is This Required?" — Key Design Decisions

| Decision | Why It Is Required |
| :--- | :--- |
| **Pre-split deduplication** (`splits.py`) | Prevents data leakage where identical patient reviews appear in both training and validation/test sets, which would artificially inflate accuracy. |
| **`do_lower_case=False`** (`biobert.py`) | `dmis-lab/biobert-base-cased-v1.1` is a **cased** biomedical model; lowercasing destroys clinical acronyms (*"BP"*, *"HIV"*, *"ICU"*) and proper drug names. |
| **`class_weights.json` + `WeightedTrainer`** (`trainer.py`) | The UCI Drug Review dataset is heavily skewed toward `Positive` and `Negative` with far fewer `Neutral` samples. Balanced class weights prevent the model from ignoring the minority `Neutral` class. |
| **Decoupled Urgency with negation & chunking** (`detector.py`) | Sentiment ≠ Clinical Urgency. A polite patient (*"Thank you, but I'm having severe chest pain"*) has `Positive/Neutral` sentiment yet `HIGH` urgency. Negation (*"no chest pain"*) prevents false-positive `HIGH` alerts. |
| **Translate-then-Explain for Hindi/Odia** (`translate.py` + `pipeline.py`) | Labeled Hindi/Odia clinical sentiment datasets are scarce. Translating `hi`/`or` → `en` lets us reuse BioBERT's biomedical representation and produce English SHAP highlights that clinicians can audit. |
| **`PartitionExplainer` + WordPiece `##` merging** (`shap_explainer.py`) | `PartitionExplainer` respects token coalition structure and runs in bounded evaluations (`max_evals=200` on CPU). Merging `##` subwords turns fragmented tokens (`["chemo", "##therapy"]`) into readable clinical words (`"chemotherapy"`). |

---

## 5. Complete How-to-Run Guide

### 1. Environment Setup (Local CPU or GPU)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Prepare Data (Offline Sample or Full UCI/Kaggle)
```bash
python scripts/prepare_data.py --config configs/base.yaml
```

### 3. Train BioBERT Baseline
```bash
python scripts/train.py --config configs/base.yaml
```
*(On Google Colab GPU, `TrainingArguments` automatically uses CUDA; `configs/base.yaml` keeps `lr=2e-5`, `max_length=128`, `epochs=3`.)*

### 4. Run Inference, SHAP Explanations & Benchmarks
```bash
python scripts/predict.py --text "The doctor explained everything clearly, no side effects."
python scripts/explain.py --text "Severe dizziness after taking the prescribed dosage."
python scripts/benchmark.py --config configs/base.yaml
```

### 5. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app/dashboard.py
```

### 6. Run Tests & Linter
```bash
python -m pytest -q
ruff check src/ scripts/ app/ tests/
```

---

## 6. Viva / End-Term Defense Q&A

1. **Q: Why did you choose `dmis-lab/biobert-base-cased-v1.1` over standard BERT or RoBERTa?**  
   **A:** BioBERT is pre-trained on PubMed abstracts and PMC full-text articles, giving its WordPiece vocabulary native coverage of biomedical terms (symptoms, drug names, clinical procedures) that general-domain models split into meaningless subwords.
2. **Q: Why is `do_lower_case=False` critical for BioBERT?**  
   **A:** BioBERT v1.1 is cased; lowercasing alters acronyms (e.g., *mg* vs *MG*, *BP*, *ICU*) and degrades token alignment with its pre-trained weights.
3. **Q: How do you handle class imbalance in the UCI Drug Review dataset?**  
   **A:** We compute balanced class weights via `sklearn.utils.class_weight.compute_class_weight("balanced")`, persist them in `class_weights.json`, and inject them into `WeightedTrainer`'s `CrossEntropyLoss`.
4. **Q: Why did you map 1–10 ratings to 3 classes instead of 5 or 10?**  
   **A:** Standardizing `1–4` (Negative), `5–6` (Neutral), and `7–10` (Positive) aligns with clinical triage needs and reduces label noise in borderline ratings.
5. **Q: Why is Clinical Urgency decoupled from Sentiment?**  
   **A:** A patient can express positive or polite sentiment while describing a life-threatening symptom (*"Thank you doctor, but I have severe chest pain"*). Coupling urgency to negative sentiment would miss critical cases.
6. **Q: How does `UrgencyDetector` avoid false alarms on negated symptoms?**  
   **A:** It splits text into clauses and checks negation cues (e.g., *"no"*, *"without"*, *"denies"*) within the local clause window before triggering `HIGH` or `MEDIUM` urgency.
7. **Q: Why use `shap.Explainer` (`PartitionExplainer`) instead of LIME or attention weights?**  
   **A:** Attention weights are not guaranteed to be faithful explanations. SHAP provides game-theoretic, locally accurate additive attributions, and `PartitionExplainer` with a `logit` link handles text coalitions efficiently.
8. **Q: Why merge WordPiece `##` subwords in SHAP output?**  
   **A:** Clinicians need word-level attributions (*"dizziness"*), not fragmented subword pieces (*"dizz"*, *"##iness"*). We sum/aggregate subword SHAP values back to whole words.
9. **Q: Why Translate-then-Explain for Hindi and Odia instead of training a separate multilingual model?**  
   **A:** Labeled Hindi/Odia clinical sentiment datasets are limited. Translating to English preserves BioBERT's biomedical accuracy and keeps SHAP explanations in English for clinical auditability.
10. **Q: What `transformers` v5 compatibility issues did you account for?**  
    **A:** In `transformers>=5.0`, `evaluation_strategy` and `tokenizer` in `Trainer` were replaced by `eval_strategy` and `processing_class`, and we explicitly set `torch.float32` + `optim="adamw_torch"`.
11. **Q: How does the system work offline or on a CPU-only machine?**  
    **A:** It includes `data/sample/sample_consultations.csv`, an offline phrase/fallback translator, bounded SHAP `max_evals=200`, and `torch.float32` CPU inference in `app/dashboard.py`.
