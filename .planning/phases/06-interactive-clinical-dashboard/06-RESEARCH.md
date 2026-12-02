# Phase 6: Interactive Clinical Dashboard - Research

**Researched:** 2026-12-02
**Domain:** Streamlit Clinical NLP Dashboard, SHAP HTML Embedding, Multilingual Inference UI, Benchmark Visualization
**Confidence:** HIGH

## Summary

Phase 6 builds the interactive Streamlit clinical dashboard (`app/dashboard.py`) on top of the completed Python backend (`ClinicalInferencePipeline`, `SentimentExplainer`, `sample_consultations.csv`, and `benchmark_metrics.json` / ROC / CM artifacts). All core backend modules—multilingual detection/translation (EN/HI/OR), urgency triage, BioBERT sentiment prediction, and SHAP WordPiece-merged token attributions—are already implemented and tested.

The primary engineering focus for Phase 6 is clean UI/backend decoupling, responsive CPU execution via `@st.cache_resource` / `@st.cache_data`, graceful offline/no-checkpoint fallback so the dashboard never crashes when a trained checkpoint or `benchmark_metrics.json` is absent, and strict adherence to the approved `06-UI-SPEC.md` visual, color, typography, and copywriting contract.

**Primary recommendation:** Implement `app/dashboard.py` with a 3-tab Streamlit layout (`Live Analyzer`, `Sample Explorer`, `Model Benchmarks`), caching `ClinicalInferencePipeline` and `SentimentExplainer` with `@st.cache_resource`, rendering SHAP HTML via `st.components.v1.html(..., height=300, scrolling=True)`, and testing all 3 tabs deterministically with `streamlit.testing.v1.AppTest`.

---

<user_constraints>
## User Constraints (from 06-UI-SPEC.md)

### Locked Design & Copywriting Contract
- **Component Library:** Streamlit 1.67.0 native widgets + `st.components.v1.html` (no external UI frameworks).
- **Color Palette:**
  - Dominant (60%): `#F8FAFC` (Main dashboard background and page canvas)
  - Secondary (30%): `#F1F5F9` (Sidebar, cards, sample explorer containers, tab panels)
  - Accent (10%): `#0F766E` (`Analyze Consultation` primary CTA button, active navigation tab underline, sentiment confidence probability bars)
  - Destructive: `#DC2626` (Critical urgency alert banner and negative/distress indicators only)
- **Typography:** `Inter, system-ui, -apple-system, sans-serif`; Label 14px (400), Body 16px (400), Heading 20px (600), Display 28px (600).
- **Spacing:** Multiples of 4px (`xs=4`, `sm=8`, `md=16`, `lg=24`, `xl=32`, `2xl=48`, `3xl=64`); 44px minimum touch target height for primary action buttons and tab triggers.
- **Copywriting:**
  - Primary CTA: `Analyze Consultation`
  - Empty state heading: `No consultation analyzed yet`
  - Empty state body: `Paste an English, Hindi, or Odia e-consultation above or select a sample case, then click Analyze Consultation.`
  - Error state: `Unable to run analysis: verify that a model checkpoint or offline fallback is available and try again.`
  - Destructive confirmation: `Clear Results: Clear the current consultation text and analysis output?`
- **UI States:**
  - Loading: `st.spinner("Analyzing sentiment, urgency, and SHAP attributions...")`
  - Long-text: `st.components.v1.html(html_str, height=300, scrolling=True)`
  - Multilingual: Display detected language badge and both original input text and English translation side-by-side when non-English input is analyzed.
</user_constraints>

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| **UI-01** | Clinician can paste or select an e-consultation (EN/HI/OR) in Streamlit to view predicted sentiment, confidence probabilities, Critical/Non-Critical urgency alert, and SHAP token highlights. | `ClinicalInferencePipeline.analyze(text)` returns `original_text`, `translated_text`, `source_language`, `translation_backend`, `sentiment`, and `urgency`. `SentimentExplainer.explain(translated_text)` returns `html` and `word_attributions` for `st.components.v1.html`. |
| **UI-02** | Clinician can browse and filter pre-loaded sample e-consultations (including mixed-sentiment and negation edge cases) and inspect pre-computed 3-model benchmark metrics and ROC/CM plots. | `data/sample/sample_consultations.csv` provides 42 EN/HI/OR rows with `id,text,language,sentiment_label,urgency_label,condition,notes`. `src/healthcare_sentiment/models/benchmark.py` outputs `benchmark_metrics.json`, `overlaid_roc_auc.png`, and `confusion_matrices.png`. |
</phase_requirements>

---

## Project Constraints (from GEMINI.md)

- **Tech Stack:** Python 3.12+, PyTorch, HuggingFace Transformers, SHAP, Scikit-learn, Streamlit (`>=1.60,<2`). Must run on local CPU/GPU as well as Google Colab.
- **Domain Fidelity:** Preserve biomedical tokenization (`dmis-lab/biobert-base-cased-v1.1`, WordPiece, `max_length=128`) and standard hyperparameters.
- **Offline/CPU Demoability:** Must include a lightweight sample dataset (`data/sample/sample_consultations.csv`) and graceful CPU fallback so the dashboard works even without Kaggle credentials, an A100 GPU, or a trained checkpoint on disk.

---

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Language detection, translation, urgency triage, BioBERT sentiment, SHAP | Backend (`src/healthcare_sentiment/`) | — | All ML/NLP logic already lives in `ClinicalInferencePipeline` and `SentimentExplainer`; UI must not duplicate NLP logic. |
| Dashboard state, layout, caching, user input, chart/HTML rendering | Frontend (`app/dashboard.py`) | — | Streamlit owns session state, `@st.cache_resource` / `@st.cache_data`, CSS theming, and widget wiring. |
| Sample CSV & pre-computed benchmark artifacts | Data / Artifacts (`data/sample/`, `reports/`) | Frontend (`app/dashboard.py`) | Read-only consumption via cached loaders with graceful empty/missing-file notices. |

---

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `streamlit` | `>=1.60,<2` (target `1.67.0`) | Interactive clinical dashboard & `AppTest` | Approved in `STACK.md` and `06-UI-SPEC.md`; native `st.components.v1.html` and `streamlit.testing.v1.AppTest`. |
| `pandas` | `>=3.0,<4` | Loading/filtering `sample_consultations.csv` & benchmark tables | Already in project stack. |
| `shap` | `>=0.50,<1` | `shap.plots.text(..., display=False)` HTML string | Already integrated in `SentimentExplainer`. |

### Installation (if missing in environment)
```bash
pip install "streamlit>=1.60,<2"
```

---

## Architecture Patterns

### Recommended Project Structure
```
app/
├── __init__.py          # (optional, if importing helpers in tests)
└── dashboard.py         # Main Streamlit entrypoint (streamlit run app/dashboard.py)
tests/
└── test_dashboard.py    # AppTest + helper unit tests
```

### Pattern 1: Cached Resource Initialization with Graceful Fallback
**What:** Load `ClinicalInferencePipeline` and `SentimentExplainer` inside `@st.cache_resource` so models are not reloaded on every Streamlit rerun. If no checkpoint directory exists on disk, instantiate `ClinicalInferencePipeline(checkpoint_dir=None)` so language detection, translation, and urgency triage still work offline without crashing.
**Example:**
```python
@st.cache_resource
def load_pipeline(checkpoint_dir: str | None) -> ClinicalInferencePipeline:
    if checkpoint_dir and Path(checkpoint_dir).exists():
        return ClinicalInferencePipeline(checkpoint_dir=checkpoint_dir)
    return ClinicalInferencePipeline(checkpoint_dir=None)
```

### Pattern 2: Tabbed Clinical Workspace
**What:** Organize `app/dashboard.py` into 3 clear tabs matching `UI-01` and `UI-02`:
1. **Live Analyzer:** Text area + `Analyze Consultation` primary CTA + `Clear Results` secondary/destructive confirmation + empty state + spinner + 2-column/card results (Predicted Sentiment & Confidence Bars, Critical/Non-Critical Urgency Alert, Multilingual Side-by-Side Original vs English Translation, and SHAP HTML via `st.components.v1.html(html_str, height=300, scrolling=True)`).
2. **Sample Explorer:** Load `data/sample/sample_consultations.csv` (`id,text,language,sentiment_label,urgency_label,condition,notes`), filter by `language`, `sentiment_label`, `urgency_label`, and `condition`/search text, and allow clicking a row/button to load its `text` into `st.session_state` for immediate analysis in `Live Analyzer`.
3. **Model Benchmarks:** Load `reports/benchmark_metrics.json` (if present), render comparative metrics table (`BioBERT`, `Bio_ClinicalBERT`, `RoBERTa-base`), and display `reports/overlaid_roc_auc.png` and `reports/confusion_matrices.png`. Show a clear informational notice if `benchmark_metrics.json` has not been generated yet.

### Anti-Patterns to Avoid
- **Instantiating `SentimentPredictor` or `SentimentExplainer` on every rerun:** Causes multi-second reloads and OOM on CPU. Always wrap in `@st.cache_resource`.
- **Crashing when `checkpoints/` or `reports/benchmark_metrics.json` is missing:** Must degrade gracefully with the documented error/empty-state UI.
- **Running `shap.plots.text(exp)` without `display=False`:** Triggers IPython/matplotlib display side effects instead of returning an HTML string for `st.components.v1.html`.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Token-level HTML highlighting | Custom regex/span HTML builder | `SentimentExplainer.explain(text)["html"]` + `st.components.v1.html(..., height=300, scrolling=True)` | `SentimentExplainer` already calls `shap.plots.text(exp, display=False)` and merges `##` WordPiece tokens. |
| Language detection & translation | Custom UI translation logic | `ClinicalInferencePipeline.analyze(text)` | Already handles Unicode pre-filtering, `lingua`, `deep-translator`/NLLB, and clinical glossary fallback. |
| Urgency scoring | Keyword `if/else` in `dashboard.py` | `ClinicalInferencePipeline.analyze(text).urgency` | Already handles negation/temporal guards and >128-token head+tail chunking. |

---

## Common Pitfalls

### Pitfall 1: `st.session_state` Desync Between Sample Explorer and Live Analyzer
**What goes wrong:** Selecting a sample in Tab 2 doesn't populate the text area in Tab 1, or `Clear Results` doesn't clear both the text area and the stored analysis result.
**How to avoid:** Store `consultation_text` and `analysis_result` in `st.session_state` and bind `st.text_area(..., key="consultation_text")`.

### Pitfall 2: SHAP Execution on Unchecked Empty or Checkpoint-less State
**What goes wrong:** Calling `SentimentExplainer.explain("")` raises `ValueError`, or calling it when `pipeline.sentiment_predictor is None` fails.
**How to avoid:** Guard `Analyze Consultation` with `if not text.strip():` warning and only invoke `SentimentExplainer` when `pipeline.sentiment_predictor is not None`.

### Pitfall 3: `AppTest` Hanging on Real HuggingFace Downloads
**What goes wrong:** `streamlit.testing.v1.AppTest.from_file("app/dashboard.py")` attempts to download HuggingFace weights during unit tests.
**How to avoid:** Mock `load_pipeline` / `load_explainer` (or use `monkeypatch`) in `tests/test_dashboard.py` so `AppTest` runs in <5s offline on CPU.

---

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| Python | Runtime | ✓ | 3.12+ | — |
| `pytest` | Test suite | ✓ | 9.2.0 | — |
| `streamlit` | Dashboard & `AppTest` | ✗ | — | Install via `pip install "streamlit>=1.60,<2"` in Wave 0 |

**Missing dependencies with no fallback:**
- `streamlit` is not currently installed in the active Python environment (`ModuleNotFoundError: No module named 'streamlit'`). Must be installed before running `dashboard.py` or `AppTest` tests.

---

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | `pytest` 9.2.0 + `streamlit.testing.v1.AppTest` |
| Config file | `pyproject.toml` |
| Quick run command | `pytest tests/test_dashboard.py -q` |
| Full suite command | `pytest -q` |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| UI-01 | Live Analyzer renders empty state, runs mocked `ClinicalInferencePipeline` + `SentimentExplainer`, displays sentiment/urgency/SHAP HTML, and handles errors gracefully | integration (`AppTest`) | `pytest tests/test_dashboard.py -k "live_analyzer" -q` | ❌ Wave 0 |
| UI-02 | Sample Explorer loads & filters `sample_consultations.csv`; Benchmark tab renders `benchmark_metrics.json` + plots or missing-artifact notice | integration (`AppTest`) | `pytest tests/test_dashboard.py -k "sample or benchmark" -q` | ❌ Wave 0 |

### Wave 0 Gaps
- [ ] Install `streamlit>=1.60,<2` in the active Python environment.
- [ ] Create `tests/test_dashboard.py` covering `AppTest` smoke tests for all 3 tabs, empty/error states, and sample filtering.

---

## Security Domain

### Applicable ASVS Categories
| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| V5 Input Validation | yes | Strip and validate non-empty consultation text; cap/handle long text safely via `max_length=128` (sentiment) and head+tail chunking (urgency). |
| V7 Error Handling | yes | Catch model/translation exceptions and display user-safe `st.error(...)` copy without leaking stack traces or filesystem paths. |

---

## Sources

### Primary (HIGH confidence)
- [06-UI-SPEC.md](file:///C:/Users/Yash/Documents/MY_PROJECTS/rm_project/.planning/phases/06-interactive-clinical-dashboard/06-UI-SPEC.md) — Approved UI design contract, colors, typography, spacing, copywriting.
- [pipeline.py](file:///C:/Users/Yash/Documents/MY_PROJECTS/rm_project/src/healthcare_sentiment/pipeline.py) — `ClinicalInferencePipeline` and `ClinicalInferenceResult` API.
- [shap_explainer.py](file:///C:/Users/Yash/Documents/MY_PROJECTS/rm_project/src/healthcare_sentiment/explainability/shap_explainer.py) — `SentimentExplainer` API and `html` output.
- [benchmark.py](file:///C:/Users/Yash/Documents/MY_PROJECTS/rm_project/src/healthcare_sentiment/models/benchmark.py) — `benchmark_metrics.json`, `overlaid_roc_auc.png`, `confusion_matrices.png` paths and schema.
- [sample_consultations.csv](file:///C:/Users/Yash/Documents/MY_PROJECTS/rm_project/data/sample/sample_consultations.csv) — Verified CSV schema (`id,text,language,sentiment_label,urgency_label,condition,notes`).

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — verified against `STACK.md` and `06-UI-SPEC.md`.
- Architecture: HIGH — directly maps to existing `ClinicalInferencePipeline`, `SentimentExplainer`, and `benchmark.py` APIs.
- Pitfalls: HIGH — grounded in Streamlit rerun/caching semantics and environment check.

**Research date:** 2026-12-02
**Valid until:** 2027-01-02
