# Phase 3: SHAP Token-Level Explainability - Research

**Researched:** 2026-12-01
**Domain:** Explainable AI (SHAP `PartitionExplainer`, HuggingFace `pipeline`, WordPiece subword merging)
**Confidence:** HIGH

## Summary

Phase 3 adds transparent, word-level SHAP attributions for BioBERT sentiment predictions (`XAI-01`, `XAI-02`) on top of the `SentimentPredictor` implemented in Phase 2 (`src/healthcare_sentiment/models/predict.py`). By wrapping the loaded `AutoModelForSequenceClassification` and `AutoTokenizer` in `transformers.pipeline("text-classification", ..., top_k=None)` and passing it to `shap.Explainer(pipe)`, SHAP automatically selects `PartitionExplainer` with `shap.maskers.Text(tokenizer)` [CITED: shap.readthedocs.io].

Because BioBERT (`dmis-lab/biobert-base-cased-v1.1`) uses a cased WordPiece tokenizer, clinical terms and drug names are frequently split into `##`-prefixed subwords (e.g., `["met", "##form", "##in"]`). Because Shapley values are additive, subword attributions can be deterministically merged into whole-word attributions by summing the SHAP values of `##` continuation tokens into their preceding root token. For responsive local CPU execution, `max_evals` must be capped (e.g., `150`–`200` on CPU) and `batch_size` configured on the HuggingFace pipeline.

**Primary recommendation:** Build a dedicated `SentimentExplainer` class (e.g., `src/healthcare_sentiment/explainability/shap_explainer.py`) that wraps `SentimentPredictor` with `pipeline("text-classification", top_k=None)`, caps `max_evals` on CPU, merges `##` WordPiece subwords into whole words, and returns both structured word attributions and `shap.plots.text(..., display=False)` HTML.

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| XAI-01 | User can generate token-level SHAP attributions (`PartitionExplainer` via `pipeline(..., top_k=None)`) for any sentiment prediction. | `shap.Explainer(pipeline("text-classification", model=..., tokenizer=..., top_k=None))` uses `PartitionExplainer` and returns per-token, per-class SHAP values. |
| XAI-02 | SHAP explainer merges `##` WordPiece subwords into whole words and caps CPU `max_evals` for responsive local execution. | Additive Shapley values allow summing `##` subword attributions into whole words; `max_evals` is capped when `device.type == "cpu"`. |
</phase_requirements>

## Project Constraints (from GEMINI.md)

- **Tech Stack:** Python 3.12+, PyTorch, HuggingFace Transformers (`>=5.0,<6`), SHAP (`>=0.50,<1`), Scikit-learn, Streamlit/Gradio.
- **Domain Fidelity:** Preserve biomedical tokenization (`dmis-lab/biobert-base-cased-v1.1`, WordPiece, `do_lower_case=False`, `max_length=128`).
- **Offline/CPU Demoability:** Must run cleanly on local CPU without requiring a GPU or internet access when using a local checkpoint.
- **Transformers v5 Compatibility:** Do not use removed v4 arguments (`return_all_scores=True` is replaced by `top_k=None` in `pipeline`).

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| SHAP `PartitionExplainer` & `##` subword merging | Core ML / Explainability (`src/healthcare_sentiment/explainability/`) | — | Keeps XAI logic decoupled from UI and reusable by CLI, tests, and Phase 6 Streamlit dashboard. |
| Checkpoint loading & device resolution | Model Inference (`src/healthcare_sentiment/models/predict.py`) | Explainability | Reuses `SentimentPredictor` (`model`, `tokenizer`, `device`, `max_length`, `id2label`) without duplicating checkpoint loading. |
| Interactive HTML rendering | Presentation (`app/dashboard.py` — Phase 6) | Explainability | Explainability module returns `shap.plots.text(..., display=False)` HTML string; Streamlit renders it via `st.components.v1.html`. |

## Standard Stack

All required libraries are already specified in `.planning/research/STACK.md` and `GEMINI.md`:

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `shap` | `>=0.50,<1` (`0.54.1`) | `PartitionExplainer` & `shap.plots.text` | Python 3.12+ compatible; natively wraps HuggingFace `pipeline` for hierarchical text masking. |
| `transformers` | `>=5.0,<6` (`5.24.1`) | `pipeline("text-classification", top_k=None)` | Provides standardized multi-class probability output expected by `shap.Explainer`. |
| `torch` | `>=2.10,<3` (`2.15.0`) | Tensor execution on CPU/GPU | Backend for `SentimentPredictor` and pipeline forward passes. |

## Architecture Patterns

### Recommended Project Structure
```
src/healthcare_sentiment/
├── explainability/
│   ├── __init__.py
│   └── shap_explainer.py    # SentimentExplainer, merge_wordpiece_attributions
scripts/
└── explain.py               # Optional CLI for single-text SHAP explanation
tests/
└── test_shap_explainer.py   # Offline unit tests using dummy_checkpoint
```

### Pattern 1: Wrapping `SentimentPredictor` with `pipeline(..., top_k=None)`
**What:** Reuse `SentimentPredictor.model`, `SentimentPredictor.tokenizer`, `SentimentPredictor.device`, and `SentimentPredictor.max_length` to construct the HuggingFace `pipeline` and `shap.Explainer`.
**When to use:** Always, so model weights are loaded once and `do_lower_case=False` / `max_length=128` stay consistent with inference.
**Example:**
```python
from transformers import pipeline
import shap

pipe = pipeline(
    "text-classification",
    model=predictor.model,
    tokenizer=predictor.tokenizer,
    top_k=None,
    truncation=True,
    max_length=predictor.max_length,
    device=predictor.device,
    batch_size=16,
)
explainer = shap.Explainer(pipe)
```

### Pattern 2: CPU `max_evals` Capping
**What:** Cap `max_evals` when running on CPU (e.g., `default_cpu_max_evals = 150`) while allowing higher or user-specified `max_evals` on GPU.
**Why:** `PartitionExplainer` on CPU can take 30–120s+ with unconstrained `max_evals`; capping at `150`–`200` keeps local explanations responsive (typically a few seconds).

### Pattern 3: Merging `##` WordPiece Subwords into Whole Words
**What:** Iterate over `(token, value)` pairs from `shap_values[0]`, skip special/empty tokens (`[CLS]`, `[SEP]`, `[PAD]`, `""`), and when a token starts with `##`, append `token[2:]` to the previous word and add its SHAP value to the previous word's SHAP value.
**Why:** WordPiece splits clinical terms (e.g., `met`, `##form`, `##in`), and Shapley values are additive, so summing subword attributions yields exact whole-word attributions.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Hierarchical text perturbation | Custom token masking / KernelSHAP loop | `shap.Explainer(pipe)` (`PartitionExplainer`) | Handles hierarchical coalition sampling and tokenizer-aware masking automatically. |
| Interactive token highlight HTML | Custom CSS/HTML span generator from scratch | `shap.plots.text(shap_values[0], display=False)` | Produces publication-grade interactive force/text plots ready for Streamlit `st.components.v1.html`. |

## Common Pitfalls

### Pitfall 1: `shap_values.values` Shape & Class Indexing
**What goes wrong:** Assuming `shap_values[0].values` is 1D. With `top_k=None` on a 3-class model, `shap_values[0].values` is 2D with shape `(num_tokens, num_classes)`.
**How to avoid:** Index the predicted class column (`shap_values[0].values[:, class_idx]`) using `shap_values.output_names` or `predictor.id2label` to extract attributions for the predicted sentiment.

### Pitfall 2: `return_all_scores=True` in `transformers` v5
**What goes wrong:** Passing `return_all_scores=True` to `pipeline("text-classification", ...)` raises `TypeError` or deprecation errors in `transformers` v5.
**How to avoid:** Always pass `top_k=None`.

### Pitfall 3: Special Tokens in Word-Level Output
**What goes wrong:** `[CLS]`, `[SEP]`, or empty whitespace strings appear in the merged word list.
**How to avoid:** Filter out `tokenizer.all_special_tokens` and empty/whitespace-only tokens before/during WordPiece merging.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | `pytest` (`9.2.0`) |
| Config file | `pyproject.toml` |
| Quick run command | `pytest tests/test_shap_explainer.py -q` |
| Full suite command | `pytest -q` |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| XAI-01 | `SentimentExplainer` generates token-level SHAP attributions via `PartitionExplainer` + `pipeline(..., top_k=None)` | unit | `pytest tests/test_shap_explainer.py -k "explain" -q` | ❌ Wave 0 |
| XAI-02 | `##` WordPiece subwords merge into whole words and CPU `max_evals` is capped | unit | `pytest tests/test_shap_explainer.py -k "merge or max_evals" -q` | ❌ Wave 0 |

### Sampling Rate
- **Per task commit:** `pytest tests/test_shap_explainer.py -q`
- **Per wave merge:** `pytest -q`
- **Phase gate:** Full suite green before `/gsd-verify-work`

### Wave 0 Gaps
- [ ] `tests/test_shap_explainer.py` — offline tests using `dummy_checkpoint` (with `##` subwords in vocab) covering `XAI-01` and `XAI-02`.

## Security Domain

| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| V5 Input Validation | yes | Reject empty/whitespace-only text or handle gracefully; validate `max_evals > 0` and `max_length=128`. |

## Sources

### Primary (HIGH confidence)
- [VERIFIED: src/healthcare_sentiment/models/predict.py:25-96] — `SentimentPredictor` API (`model`, `tokenizer`, `device`, `max_length`, `id2label`, `predict`).
- [VERIFIED: tests/test_predictor.py:20-55] — Offline `dummy_checkpoint` fixture pattern for fast CPU unit tests.
- [CITED: shap.readthedocs.io] — `shap.Explainer(pipeline(..., top_k=None))` uses `PartitionExplainer` and `shap.plots.text(..., display=False)`.
- [VERIFIED: .planning/research/PITFALLS.md:78-97] — SHAP subword fragmentation and CPU `max_evals` latency mitigation.

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — `shap`, `transformers`, and `torch` versions and APIs are already established in `STACK.md` and `GEMINI.md`.
- Architecture: HIGH — `SentimentPredictor` is already implemented and tested in Phase 2.
- Pitfalls: HIGH — WordPiece `##` merging, `top_k=None`, and CPU `max_evals` are well-documented.

**Research date:** 2026-12-01
**Valid until:** 2026-12-31
