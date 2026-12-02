# Phase 1: Foundation & Reproducible Data Pipeline - Research

**Researched:** 2026-12-01
**Domain:** Reproducible Biomedical NLP Data Pipeline, Python 3.12+ Packaging, Stratified Splitting & Offline Multilingual Corpus
**Confidence:** HIGH

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- **D-01:** Default UCI Drug Review loader to a **24K stratified subset** (matching the report's ~15K Positive / ~6.5K Negative / ~2.5K Neutral distribution) with a `--full` CLI/config flag to load the full 200K+ dataset.
- **D-02:** Map 1–10 patient ratings to 3-class sentiment using **1–4 Negative / 5–6 Neutral / 7–10 Positive**.
- **D-03:** Use a **transformer-safe default** that preserves original casing (required for cased `dmis-lab/biobert-base-cased-v1.1` with `do_lower_case=False`) and retains clinical negation words ("no", "not", "denies", "never") and meaningful punctuation.
- **D-04:** Perform **HTML entity unescaping (`html.unescape`), `<br />`/whitespace normalization, and exact-text deduplication BEFORE** performing the stratified 80/20 split to prevent train/validation leakage.
- **D-05:** Include **~36–45 curated e-consultations** covering English, Hindi (Devanagari), and Odia (Odia script) across Positive, Neutral, and Negative sentiments, including mixed-sentiment, clinical negation (e.g., *"denies chest pain"*), and Critical vs Non-Critical urgency edge cases.
- **D-06:** Use schema: `id, text, language, sentiment_label, urgency_label, condition, notes`.
- **D-07:** Structure as an **installable `src/healthcare_sentiment/` package** with `pyproject.toml`, `requirements.txt` (for Google Colab `pip install -r requirements.txt`), and `configs/*.yaml` — **Reversibility:** costly — downstream phases import `healthcare_sentiment.*` and load YAML configs.
- **D-08:** Persist deterministic 80/20 splits (Parquet/CSV) and `class_weights.json` to `data/processed/` so downstream training (Phase 2) and 3-model benchmarking (Phase 4) consume identical splits.

### the agent's Discretion
- Exact YAML key hierarchy, CLI entrypoint naming (e.g., `scripts/prepare_data.py`), and KaggleHub/HuggingFace mirror fallback order.

### Deferred Ideas (OUT OF SCOPE)
None — discussion stayed within phase scope.
</user_constraints>

## Project Constraints (from GEMINI.md)

- **Tech Stack**: Python 3.12+, PyTorch, HuggingFace Transformers, SHAP, Scikit-learn, Streamlit/Gradio — must run on local CPU/GPU as well as Google Colab. `[VERIFIED: GEMINI.md]`
- **Domain Fidelity**: Preserve biomedical tokenization (`dmis-lab/biobert-base-cased-v1.1`, WordPiece, `max_len=128`) and standard hyperparameters (`AdamW`, `lr=2e-5`) for reproducible baselines. `[VERIFIED: GEMINI.md]`
- **Offline/CPU Demoability**: Must include a lightweight sample dataset and graceful CPU fallback so the dashboard and inference work even without Kaggle credentials or an A100 GPU. `[VERIFIED: GEMINI.md]`
- **Stack Alignment**: Use `pandas>=3.0,<4`, `scikit-learn>=1.7,<2`, `datasets>=5.0,<6`, `kagglehub>=1.0,<2`, `pytest`, `ruff` (avoid legacy `kaggle` CLI). `[VERIFIED: GEMINI.md]`

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| DATA-01 | User can load and preprocess Cleveland Clinic (binary) and UCI Drug Review (3-class) datasets via HuggingFace/KaggleHub with HTML unescaping (`html.unescape`) and pre-split deduplication. | `loaders.py` + `preprocessing.py`: KaggleHub/HF/local CSV loaders with column normalization, `html.unescape()`, `<br />`/whitespace cleanup, casing preservation (`do_lower_case=False` safe), and `drop_duplicates(subset=["clean_text"])` before splitting. |
| DATA-02 | User can run the pipeline offline on CPU using a built-in `sample_consultations.csv` dataset with English, Hindi, and Odia examples. | Committed `data/sample/sample_consultations.csv` (~40 rows, UTF-8) with `en`/`hi`/`or` scripts, mixed sentiment, clinical negation, and urgency edge cases; `loaders.py` offline fallback when Kaggle/HF is unavailable or `--offline` is passed. |
| DATA-03 | Pipeline generates deterministic stratified 80/20 train/validation splits (`seed=42`) with class-weight computation for imbalanced 3-class training. | `splits.py`: `sklearn.model_selection.train_test_split(..., test_size=0.2, stratify=..., random_state=42)` + `sklearn.utils.class_weight.compute_class_weight("balanced", ...)` computed strictly on `y_train`, persisted to `data/processed/` as Parquet/CSV + `class_weights.json`. |
</phase_requirements>

## Summary

Phase 1 establishes the installable `src/healthcare_sentiment/` package, YAML-driven configuration and deterministic seeding (`seed=42`), dataset ingestion/preprocessing, and persisted 80/20 stratified splits in `data/processed/`. Because this is a greenfield repository (only `.planning/` and `GEMINI.md` exist), getting the package boundaries (`pyproject.toml`, `configs/*.yaml`, `data/{sample,raw,processed}/`) and data contracts right here prevents train/serve skew and data leakage across Phases 2–6.

Two technical realities shape Phase 1 implementation:
1. **Pre-split hygiene is critical for UCI Drug Review:** Raw `Drugs.com` reviews contain HTML entities (`&#039;`, `&quot;`, `&amp;`), `<br />` tags, and cross-posted duplicates, plus a ~6:1 Positive-to-Neutral skew. All HTML unescaping, whitespace normalization, and exact-text deduplication MUST execute *before* `train_test_split`, and `compute_class_weight("balanced", ...)` MUST be computed *only* on `y_train` so validation distribution never leaks into training weights.
2. **Dataset source resilience:** While UCI Drug Review (`drugsComTrain_raw.tsv` / `drugsComTest_raw.tsv` or Kaggle `jessicali9530/kuc-hackathon-winter-2018`) has a well-known schema (`drugName`, `condition`, `review`, `rating`), "Cleveland Clinic" patient feedback is not a single canonical HuggingFace dataset ID. Therefore, the Cleveland Clinic / binary feedback loader should support a configurable KaggleHub slug / local CSV path with flexible column mapping (`review`/`feedback`/`text` and `sentiment`/`rating`/`label`) and graceful fallback to the offline sample dataset when credentials or internet are absent.

**Primary recommendation:** Build `src/healthcare_sentiment/` with `pyproject.toml` (`src/` layout, `requires-python = ">=3.12"`), `configs/base.yaml`, a pure-Python preprocessing/splitting pipeline (`pandas` + `scikit-learn` + `pyyaml`), a curated 42-row UTF-8 `data/sample/sample_consultations.csv`, and a `scripts/prepare_data.py` CLI that persists deterministic Parquet/CSV splits and `class_weights.json` to `data/processed/`.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| **Config & Seed Management** | Core Library (`healthcare_sentiment.config`) | CLI (`scripts/prepare_data.py`) | Centralizes `seed=42`, `max_len=128`, label mappings, and file paths across all phases. |
| **Dataset Ingestion & Fallback** | Data / Storage (`healthcare_sentiment.data.loaders`) | External Sources (KaggleHub / HF Hub) | Abstracts remote downloads, local raw caching (`data/raw/`), and offline sample fallback. |
| **Text Cleaning & Deduplication** | Core Library (`healthcare_sentiment.data.preprocessing`) | — | Deterministic `html.unescape()`, `<br />` normalization, casing preservation, and pre-split dedup. |
| **Stratified Splitting & Class Weights** | Core Library (`healthcare_sentiment.data.splits`) | Data / Storage (`data/processed/`) | Produces identical 80/20 splits and `y_train`-only balanced weights for Phases 2 and 4. |
| **Offline Multilingual Sample** | Data / Storage (`data/sample/sample_consultations.csv`) | Core Library (`loaders.py`) | Guarantees CPU/offline demoability and CI testing without Kaggle credentials. |

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| **Python** | `3.12+` (verified host: `3.14.6`) | Runtime environment | Matches local and Google Colab targets; `pyproject.toml` sets `requires-python = ">=3.12"`. `[VERIFIED: host python --version]` |
| **pandas** | `3.1.2` (`>=3.0,<4`) | Tabular loading, dedup, rating mapping, CSV/Parquet I/O | Standard DataFrame engine; supports Parquet via `pyarrow`. `[VERIFIED: pip index versions pandas]` |
| **scikit-learn** | `1.9.1` (`>=1.7,<2`) | `train_test_split(..., stratify=...)`, `compute_class_weight("balanced")` | Industry-standard deterministic stratified splitting and inverse-frequency class weighting. `[VERIFIED: pip index versions scikit-learn]` |
| **pyyaml** | `6.0.4` (`>=6.0,<7`) | Loading `configs/*.yaml` via `yaml.safe_load` | Lightweight, zero-overhead config parsing without heavy framework lock-in. `[VERIFIED: pip index versions pyyaml]` |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| **kagglehub** | `1.0.3` (`>=1.0,<2`) | Programmatic Kaggle dataset download & local caching | Downloading UCI Drug Review / patient feedback datasets when Kaggle credentials are present. `[VERIFIED: pip index versions kagglehub]` |
| **datasets** | `5.2.0` (`>=5.0,<6`) | HuggingFace Hub dataset loading & TSV/CSV streaming | Loading HuggingFace mirrors of UCI Drug Review (`load_dataset`) or local TSVs. `[VERIFIED: pip index versions datasets]` |
| **pyarrow** | `26.0.1` (`>=18.0`) | Fast Parquet serialization for `data/processed/` splits | Persisting typed `train.parquet` / `val.parquet` alongside CSV exports. `[VERIFIED: pip index versions pyarrow]` |

### Development Tools
| Tool | Version | Purpose | Notes |
|------|---------|---------|-------|
| **pytest** | `9.2.0` (`>=8.0`) | Unit & integration tests | Tests preprocessing, dedup leakage, stratification, class weights, and offline sample schema. `[VERIFIED: pip index versions pytest]` |
| **ruff** | `0.17.6` (`>=0.15`) | Linting & formatting | Single fast linter/formatter configured in `pyproject.toml`. `[VERIFIED: pip index versions ruff]` |

**Installation:**
```bash
# Editable package install with dev tools (local CPU/dev)
python -m pip install -e ".[dev]"

# Google Colab / minimal runtime
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## Package Legitimacy Audit

Executed `gsd-tools.cjs query package-legitimacy check --ecosystem pypi pandas scikit-learn pyyaml kagglehub datasets pyarrow pytest ruff` and cross-checked with `python -m pip index versions <pkg>`.

| Package | Registry | Age / Latest | Downloads | Source Repo | Verdict | Disposition |
|---------|----------|--------------|-----------|-------------|---------|-------------|
| `pandas` | PyPI | `3.1.2` (2026-11-30) | N/A (PyPI API omits) | pandas.pydata.org | `[SUS]` (seam: `too-new`, `unknown-downloads`) | Approved — canonical data library; verified via `pip index versions` & `STACK.md` |
| `scikit-learn` | PyPI | `1.9.1` (2026-09-10) | N/A (PyPI API omits) | scikit-learn.org | `[SUS]` (seam: `unknown-downloads`) | Approved — canonical ML library; verified via `pip index versions` & `STACK.md` |
| `pyyaml` | PyPI | `6.0.4` (2026-11-20) | N/A (PyPI API omits) | pyyaml.org | `[SUS]` (seam: `too-new`, `unknown-downloads`) | Approved — standard YAML parser; verified via `pip index versions` |
| `kagglehub` | PyPI | `1.0.3` (2026-10-21) | N/A (PyPI API omits) | github.com/Kaggle/kagglehub | `[SUS]` (seam: `unknown-downloads`) | Approved — official Kaggle SDK; verified via `pip index versions` & `STACK.md` |
| `datasets` | PyPI | `5.2.0` (2026-11-09) | N/A (PyPI API omits) | github.com/huggingface/datasets | `[SUS]` (seam: `too-new`, `unknown-downloads`) | Approved — official HF library; verified via `pip index versions` & `STACK.md` |
| `pyarrow` | PyPI | `26.0.1` (2026-11-03) | N/A (PyPI API omits) | arrow.apache.org | `[SUS]` (seam: `too-new`, `unknown-downloads`) | Approved — Apache Arrow Python bindings; verified via `pip index versions` |
| `pytest` | PyPI | `9.2.0` (2026-10-27) | N/A (PyPI API omits) | github.com/pytest-dev/pytest | `[SUS]` (seam: `unknown-downloads`) | Approved — standard test runner; verified via `pip index versions` & `STACK.md` |
| `ruff` | PyPI | `0.17.6` (2026-11-19) | N/A (PyPI API omits) | docs.astral.sh/ruff | `[SUS]` (seam: `too-new`, `unknown-downloads`) | Approved — Astral linter/formatter; verified via `pip index versions` & `STACK.md` |

*Note:* PyPI's JSON API does not expose weekly download counts and several of these core libraries published minor/patch releases in Nov 2026, causing the automated seam to flag `unknown-downloads` / `too-new`. All 8 packages have `postinstall: null` and are standard, authoritative Python ecosystem libraries.

## Architecture Patterns

### System Architecture Diagram (Phase 1 Data Flow)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          DATA SOURCES                                   │
│  • UCI Drug Review (KaggleHub / HF / data/raw/)                         │
│  • Cleveland Clinic / Patient Feedback (KaggleHub / local CSV / sample) │
│  • Offline Sample: data/sample/sample_consultations.csv (EN/HI/OR)      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼ (loaders.py: schema normalization + fallback)
                   [Raw DataFrame: text, raw_label/rating, ...]
                                │
                                ▼ (preprocessing.py: BEFORE split!)
                   1. html.unescape(text)
                   2. <br /> → space, collapse whitespace, strip
                   3. Preserve casing (do_lower_case=False safe)
                   4. Map ratings (1-4→0/Neg, 5-6→1/Neu, 7-10→2/Pos)
                   5. Drop empty/null & exact-text deduplication
                                │
                                ▼ (splits.py: seed=42, test_size=0.2, stratify)
            ┌───────────────────┴───────────────────┐
            ▼                                       ▼
   [Train Split (80%)]                     [Val Split (20%)]
            │                                       │
            ▼ (compute_class_weight on y_train)     │
   [class_weights.json]                             │
            │                                       │
            └───────────────────┬───────────────────┘
                                ▼
     data/processed/{dataset}_{train,val}.{parquet,csv} + metadata.json
```

### Recommended Project Structure

```
rm_project/
├── pyproject.toml                       # PEP 621 package metadata, src/ layout, pytest & ruff config
├── requirements.txt                     # Colab-compatible pinned/bounded dependencies
├── .gitignore                           # Ignore data/raw/, data/processed/, artifacts/, __pycache__/
├── configs/
│   └── base.yaml                        # Shared defaults: seed=42, max_len=128, split_ratio=0.2, datasets
├── data/
│   ├── sample/
│   │   └── sample_consultations.csv     # Committed ~42-row EN/HI/OR offline dataset (D-05, D-06)
│   ├── raw/                             # Gitignored (.gitkeep)
│   └── processed/                       # Gitignored (.gitkeep)
├── src/
│   └── healthcare_sentiment/
│       ├── __init__.py                  # Package version & public exports
│       ├── config.py                    # YAML loader, dataclasses, set_seed(42), get_device()
│       └── data/
│           ├── __init__.py
│           ├── loaders.py               # UCI Drug Review, Cleveland Clinic, & sample_consultations loaders
│           ├── preprocessing.py         # clean_text(), map_uci_rating(), deduplicate_df()
│           └── splits.py                # stratified_split(), compute_balanced_weights(), save_processed()
├── scripts/
│   └── prepare_data.py                  # CLI entrypoint (--dataset, --full, --offline, --config)
└── tests/
    ├── conftest.py                      # Shared fixtures (tmp_path, sample DataFrames)
    ├── test_config.py                   # YAML loading & deterministic seeding
    ├── test_preprocessing.py            # HTML unescape, <br /> removal, casing, dedup-before-split
    ├── test_loaders.py                  # Rating mapping, 24K subset stratification, offline fallback
    ├── test_splits.py                   # 80/20 deterministic split, zero overlap, class_weights.json
    └── test_sample_dataset.py           # Schema, EN/HI/OR Unicode ranges, edge cases in sample CSV
```

### Pattern 1: Transformer-Safe Pre-Split Cleaning & Deduplication
**What:** Clean text with `html.unescape()`, normalize `<br />` tags and whitespace, preserve original casing and clinical negation words, and deduplicate on `clean_text` *before* splitting.
**When to use:** Every dataset ingestion path (UCI Drug Review, Cleveland Clinic, or custom CSV).
**Example:**
```python
import html
import re

_BR_TAG_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

def clean_text(text: str) -> str:
    """Unescape HTML entities and normalize whitespace while preserving casing and punctuation."""
    if not isinstance(text, str):
        return ""
    unescaped = html.unescape(text)
    no_br = _BR_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", no_br).strip()
```
*Why:* Preserves `CD4`, `mg`, `IV`, `"denies"`, `"no"`, `"not"` for `dmis-lab/biobert-base-cased-v1.1` (`do_lower_case=False`), while eliminating `&#039;`, `&quot;`, and `<br />` artifacts. `[CITED: .planning/research/PITFALLS.md]`

### Pattern 2: UCI Drug Review 24K Stratified Subset + 3-Class Rating Mapping
**What:** Map `rating` (1–10) to `{0: "Negative", 1: "Neutral", 2: "Positive"}` via `1–4 -> 0`, `5–6 -> 1`, `7–10 -> 2`. When `--full` is False (default), draw a deterministic stratified 24,000-row subset (`seed=42`) matching the dataset's natural class proportions (~15K Positive / ~6.5K Negative / ~2.5K Neutral).
**When to use:** Default `prepare_data.py --dataset uci_drug_review` execution (D-01, D-02).
**Example:**
```python
def map_uci_rating_to_sentiment(rating: float | int) -> int:
    """Map 1-10 UCI Drug Review rating to 0 (Negative), 1 (Neutral), 2 (Positive)."""
    r = float(rating)
    if r <= 4.0:
        return 0  # Negative
    if r <= 6.0:
        return 1  # Neutral
    return 2      # Positive
```

### Pattern 3: Cleveland Clinic / Binary Feedback Loader with Offline Fallback
**What:** Web search confirms there is no single canonical HuggingFace dataset named "Cleveland Clinic" (`search_web` verified). Therefore, `load_cleveland_clinic(...)` should:
1. Accept a configurable `local_path` or `kaggle_slug` from `configs/base.yaml`.
2. Normalize common column aliases (`review`/`feedback`/`comment`/`text` → `text`; `sentiment`/`label`/`rating` → `label` as `0`/`1`).
3. If `offline=True` or KaggleHub/local file is unavailable, fall back cleanly (with a logged warning) to a binary-mapped subset of `data/sample/sample_consultations.csv` (excluding Neutral rows) so CPU/offline pipelines never crash. `[VERIFIED: GEMINI.md Offline/CPU Demoability]`

### Pattern 4: Deterministic 80/20 Split & `y_train`-Only Class Weights
**What:** Split deduplicated DataFrame with `train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)`, assert `set(train["clean_text"]).isdisjoint(set(val["clean_text"]))`, and compute `compute_class_weight("balanced", classes=np.sort(y_train.unique()), y=y_train)` strictly on `y_train`. Persist `train.parquet`, `val.parquet`, `train.csv`, `val.csv`, and `class_weights.json` to `data/processed/<dataset_name>/`.

### Anti-Patterns to Avoid
- **Lowercasing in preprocessing:** Never call `.lower()` on review text — `biobert-base-cased-v1.1` requires original casing (`do_lower_case=False`).
- **Deduplicating after splitting:** Never run `drop_duplicates()` separately on `train` and `val`; cross-split duplicates cause severe data leakage.
- **Computing class weights on full dataset:** Computing `compute_class_weight` before `train_test_split` leaks validation class counts into training loss weights.
- **OS-default file encoding on Windows:** Never omit `encoding="utf-8"` when reading/writing `sample_consultations.csv` or processed files; Windows defaults to `cp1252`, which raises `UnicodeEncodeError`/`UnicodeDecodeError` on Devanagari (`hi`) and Odia (`or`) characters.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Stratified train/val split | Custom per-class slicing loops | `sklearn.model_selection.train_test_split(..., stratify=..., random_state=42)` | Handles arbitrary class counts, shuffling, and determinism cleanly. |
| Balanced class weights | Manual `N / (K * count)` division | `sklearn.utils.class_weight.compute_class_weight("balanced", ...)` | Exact scikit-learn formula, handles non-contiguous/sorted class arrays safely. |
| HTML entity unescaping | Manual `.replace("&#039;", "'")` chains | `html.unescape()` (Python stdlib) | Handles all named, decimal (`&#039;`), and hex (`&#x27;`) HTML5 entities. |
| Kaggle dataset downloading | Custom `requests` / `kaggle` CLI subprocess | `kagglehub.dataset_download(slug)` | Handles auth, zip extraction, and local caching automatically. |
| Config file parsing | Custom `.env`/regex parser | `yaml.safe_load()` (`pyyaml`) | Safe, typed nested structures with standard Python dict/dataclass mapping. |

## Common Pitfalls

### Pitfall 1: Pandas 3.x String / Copy-on-Write Behavior
**What goes wrong:** `pandas==3.1.2` enforces Copy-on-Write (CoW) and uses dedicated string dtypes, causing chained assignment (`df[mask]["col"] = ...`) to raise or silently no-op, and `NaN` values in text columns to break `.str` or `html.unescape()`.
**How to avoid:** Always use `.loc[mask, "col"] = ...`, call `df = df.copy()` after filtering, and sanitize text columns with `df[col].fillna("").astype(str)` before `clean_text()`.
**Warning signs:** `ChainedAssignmentError` or `AttributeError: 'float' object has no attribute ...` during preprocessing.

### Pitfall 2: Windows `cp1252` Encoding Errors on Hindi & Odia Text
**What goes wrong:** Opening `sample_consultations.csv` without `encoding="utf-8"` on Windows fails with `UnicodeDecodeError` or corrupts Devanagari (`\u0900-\u097F`) and Odia (`\u0B00-\u0B7F`) glyphs.
**How to avoid:** Pass `encoding="utf-8"` explicitly to every `pd.read_csv()`, `df.to_csv()`, and `Path.read_text()`/`write_text()` call.

### Pitfall 3: Subsetting 24K UCI Rows *After* Deduplication vs *Before*
**What goes wrong:** If you take 24K rows first and then deduplicate, you end up with fewer than 24K rows (e.g., 21.8K) and inconsistent counts.
**How to avoid:** Clean and deduplicate the full UCI Drug Review DataFrame first, *then* draw the stratified 24K subset (`train_test_split(..., train_size=24000, stratify=..., random_state=42)`), and *then* perform the 80/20 train/val split.

### Pitfall 4: Missing `Kaggle` Credentials Breaking Local/CI Runs
**What goes wrong:** Calling `kagglehub.dataset_download(...)` without `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY` raises an auth error.
**How to avoid:** Wrap remote downloads in `try/except`, check `data/raw/` for pre-downloaded files first, and provide `--offline` mode using `data/sample/sample_consultations.csv`.

## Code Examples

### Deterministic Seeding & Config (`src/healthcare_sentiment/config.py`)
```python
from dataclasses import dataclass, field
from pathlib import Path
import random
import numpy as np
import yaml

@dataclass
class DataConfig:
    seed: int = 42
    val_size: float = 0.2
    max_length: int = 128
    uci_subset_size: int = 24000
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    sample_path: Path = Path("data/sample/sample_consultations.csv")
    uci_kaggle_slug: str = "jessicali9530/kuc-hackathon-winter-2018"
    cleveland_kaggle_slug: str = ""  # Configurable slug or local CSV path

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    # torch.manual_seed added in Phase 2 when torch is imported

def load_config(path: str | Path = "configs/base.yaml") -> DataConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    data_sec = raw.get("data", {})
    return DataConfig(
        seed=int(raw.get("seed", 42)),
        val_size=float(data_sec.get("val_size", 0.2)),
        max_length=int(raw.get("model", {}).get("max_length", 128)),
        uci_subset_size=int(data_sec.get("uci_subset_size", 24000)),
        raw_dir=Path(data_sec.get("raw_dir", "data/raw")),
        processed_dir=Path(data_sec.get("processed_dir", "data/processed")),
        sample_path=Path(data_sec.get("sample_path", "data/sample/sample_consultations.csv")),
        uci_kaggle_slug=str(data_sec.get("uci_kaggle_slug", "jessicali9530/kuc-hackathon-winter-2018")),
        cleveland_kaggle_slug=str(data_sec.get("cleveland_kaggle_slug", "")),
    )
```

### Balanced Class Weights on `y_train` (`src/healthcare_sentiment/data/splits.py`)
```python
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

def compute_balanced_class_weights(y_train: np.ndarray | list[int]) -> dict[int, float]:
    """Compute balanced class weights strictly from training labels."""
    y_arr = np.asarray(y_train, dtype=int)
    classes = np.sort(np.unique(y_arr))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
    return {int(cls): round(float(w), 6) for cls, w in zip(classes, weights)}
```

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| Python | All Phase 1 modules | ✓ | `3.14.6` (Host) | `>=3.12` supported in `pyproject.toml` |
| `pip` | Package installation | ✓ | `26.1.2` | — |
| `uv` | Optional fast resolver | ✗ | — | Use `python -m pip` |
| `pytest` | Validation test suite | ✗ (not yet installed) | `9.2.0` on PyPI | Install via `python -m pip install -e ".[dev]"` |
| `kagglehub` / `datasets` | Remote dataset download | ✗ (not yet installed) | `1.0.3` / `5.2.0` on PyPI | Offline `sample_consultations.csv` fallback |

**Missing dependencies with fallback:**
- `uv` is not installed on this Windows host; use `python -m pip` (and optionally `python -m venv .venv`).
- `pytest`, `pandas`, `scikit-learn`, `pyyaml`, `pyarrow`, `kagglehub`, `datasets`, `ruff` are not yet installed in the global Python 3.14 environment; Wave 0 / Plan 1 installs them via `python -m pip install -e ".[dev]"`.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | `pytest` (`9.2.0`) |
| Config file | `pyproject.toml` (`[tool.pytest.ini_options]`, `testpaths = ["tests"]`) |
| Quick run command | `python -m pytest tests/ -q` |
| Full suite command | `python -m pytest tests/ -v --tb=short` |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| DATA-01 | `clean_text()` unescapes HTML entities, strips `<br />`, preserves casing/negations, and deduplicates *before* splitting | unit | `python -m pytest tests/test_preprocessing.py -x` | ❌ Wave 0 |
| DATA-01 | UCI Drug Review rating mapping (`1-4 -> 0`, `5-6 -> 1`, `7-10 -> 2`), 24K stratified subset, and Cleveland Clinic schema normalization | unit | `python -m pytest tests/test_loaders.py -x` | ❌ Wave 0 |
| DATA-02 | `data/sample/sample_consultations.csv` loads offline on CPU, has 36–45 rows, exact schema `id,text,language,sentiment_label,urgency_label,condition,notes`, and valid EN/HI/OR scripts | unit | `python -m pytest tests/test_sample_dataset.py -x` | ❌ Wave 0 |
| DATA-03 | Deterministic stratified 80/20 split (`seed=42`), zero train/val text overlap, and `compute_balanced_class_weights` on `y_train` persisted to `data/processed/` | unit + integration | `python -m pytest tests/test_splits.py -x` | ❌ Wave 0 |

### Sampling Rate
- **Per task commit:** `python -m pytest tests/ -q`
- **Per wave merge:** `python -m pytest tests/ -v --tb=short && python -m ruff check src tests scripts`
- **Phase gate:** Full suite green + `python scripts/prepare_data.py --dataset sample --offline` smoke test passes before `/gsd-verify-work`

### Wave 0 Gaps
- [ ] `pyproject.toml` — package metadata (`src/healthcare_sentiment`), dependencies, `[tool.pytest.ini_options]`, `[tool.ruff]`
- [ ] `tests/conftest.py` — shared synthetic DataFrames (with HTML entities, duplicates, imbalanced ratings)
- [ ] `tests/test_config.py`, `tests/test_preprocessing.py`, `tests/test_loaders.py`, `tests/test_splits.py`, `tests/test_sample_dataset.py`

## Security Domain

### Applicable ASVS Categories
| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| V2 Authentication | no | Kaggle credentials managed externally by `kagglehub` (`~/.kaggle/kaggle.json` or env vars); never committed or logged |
| V3 Session Management | no | Stateless CLI/library pipeline |
| V4 Access Control | no | Local file-system pipeline |
| V5 Input Validation | yes | Use `yaml.safe_load()` (never `yaml.load`); validate required CSV columns and rating ranges; `html.unescape()` used strictly for text normalization (never rendered as raw HTML) |
| V6 Cryptography | no | Deterministic PRNG (`seed=42`) for reproducible ML splits only |

### Known Threat Patterns for Python Data Pipelines
| Pattern | STRIDE | Standard Mitigation |
|---------|--------|---------------------|
| Arbitrary code execution via YAML | Tampering / EoP | Always use `yaml.safe_load()` in `config.py` |
| PII/PHI leakage in logs | Information Disclosure | Log only row counts, class distributions, and column names—never log raw patient review text |

## Sources

### Primary (HIGH confidence)
- `C:/Users/Yash/Documents/MY_PROJECTS/rm_project/GEMINI.md` — Project constraints and stack versions
- `C:/Users/Yash/Documents/MY_PROJECTS/rm_project/.planning/phases/01-foundation-reproducible-data-pipeline/01-CONTEXT.md` — Locked Phase 1 decisions (D-01 through D-08)
- `C:/Users/Yash/Documents/MY_PROJECTS/rm_project/.planning/research/ARCHITECTURE.md` & `PITFALLS.md` — Package layout and pre-split deduplication guardrails
- PyPI package index (`python -m pip index versions <pkg>`) — Verified latest versions for `pandas==3.1.2`, `scikit-learn==1.9.1`, `pyyaml==6.0.4`, `kagglehub==1.0.3`, `datasets==5.2.0`, `pyarrow==26.0.1`, `pytest==9.2.0`, `ruff==0.17.6`

### Secondary (MEDIUM confidence)
- WebSearch: UCI Drug Review (`Drugs.com`) TSV schema (`Unnamed: 0`, `drugName`, `condition`, `review`, `rating`, `date`, `usefulCount`) and Kaggle `kuc-hackathon-winter-2018` reference
- WebSearch: `sklearn.utils.class_weight.compute_class_weight("balanced", ...)` dictionary mapping pattern
- WebSearch: Confirmation that no single canonical HuggingFace dataset named "Cleveland Clinic" patient feedback exists, motivating configurable KaggleHub/local CSV loading with offline fallback

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — All 8 package versions verified directly against PyPI via `pip index versions`
- Architecture: HIGH — Package layout, schemas, and split boundaries are locked by `01-CONTEXT.md` and `ARCHITECTURE.md`
- Pitfalls: HIGH — Pre-split dedup, casing preservation, `y_train`-only class weights, and Windows UTF-8 encoding are well-documented

**Research date:** 2026-12-01
**Valid until:** 2026-12-31 (30 days for stable Python data-pipeline stack)
