---
title: Healthcare Sentiment Dashboard
emoji: 🏥
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Domain-Aware Sentiment Analysis for Healthcare E-Consultations

An explainable, domain-adaptive NLP pipeline and interactive clinical dashboard for analyzing patient sentiment, clinical urgency, and token-level attributions in healthcare e-consultations (English, Hindi, and Odia).

## Key Capabilities

- **Biomedical Sentiment Classification:** Fine-tunes `dmis-lab/biobert-base-cased-v1.1` (WordPiece, `max_length=128`, `AdamW`, `lr=2e-5`) for 3-class sentiment (`Negative`, `Neutral`, `Positive`) with balanced class weighting (`class_weights.json`).
- **Token-Level Explainability (SHAP):** `ClinicalSHAPExplainer` (`PartitionExplainer` + `logit` link + WordPiece `##` subword merging) highlights which clinical words drove each prediction.
- **Decoupled Clinical Urgency Triage:** `UrgencyDetector` classifies `HIGH` / `MEDIUM` / `LOW` urgency with negation awareness and clause-level chunking, independent of sentiment polarity.
- **Multilingual Support (EN / HI / OR):** Offline language detection (`lingua-language-detector` + Unicode script fallback) and translation (`deep-translator` / `facebook/nllb-200-distilled-600M`) routed into BioBERT + SHAP.
- **Multi-Model Benchmarking:** Compares `dmis-lab/biobert-base-cased-v1.1`, `emilyalsentzer/Bio_ClinicalBERT`, and `FacebookAI/roberta-base`.
- **Interactive Clinical Dashboard:** Multi-tab Streamlit app (`app/dashboard.py`) with live consultation analysis, batch CSV triage, SHAP HTML highlights, and benchmark plots.

## Architecture Summary

```text
Patient Text (EN / HI / OR)
  ├──► Language Detection (multilingual/detect.py) ──► Translation (multilingual/translate.py)
  ├──► Clinical Urgency Triage (urgency/detector.py: negation + clause chunking)
  └──► BioBERT Sentiment (models/biobert.py) ──► SHAP Explainer (explainability/shap_explainer.py)
         └──► Unified ClinicalResult (pipeline.py) ──► Streamlit Dashboard (app/dashboard.py)
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare data (uses offline sample or full UCI/Kaggle datasets)
python scripts/prepare_data.py --config configs/base.yaml

# 3. Train BioBERT baseline
python scripts/train.py --config configs/base.yaml

# 4. Launch the interactive clinical dashboard
streamlit run app/dashboard.py

# 5. Run tests & linter
python -m pytest -q
ruff check src/ scripts/ app/ tests/
```

## Documentation

For the full file-by-file map, design rationale ("Why Is This Required?"), Colab/CPU runbook, and Viva / End-Term Defense Q&A, see **[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md)**.
