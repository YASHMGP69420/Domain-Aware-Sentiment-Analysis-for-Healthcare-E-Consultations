# Phase 1: Foundation & Reproducible Data Pipeline - Context

**Gathered:** 2026-12-01
**Status:** Ready for planning

<domain>
## Phase Boundary

Deliver an installable Python 3.12+ package skeleton (`src/healthcare_sentiment/`), YAML configuration/seed management, KaggleHub/HuggingFace loaders for Cleveland Clinic (binary) and UCI Drug Review (3-class) datasets with pre-split HTML unescaping and deduplication, a built-in offline multilingual sample dataset (`sample_consultations.csv`), and deterministic stratified 80/20 train/validation splits (`seed=42`) with balanced class weights.

</domain>

<decisions>
## Implementation Decisions

### UCI Drug Review Subset & Rating Mapping
- **D-01:** Default UCI Drug Review loader to a **24K stratified subset** (matching the report's ~15K Positive / ~6.5K Negative / ~2.5K Neutral distribution) with a `--full` CLI/config flag to load the full 200K+ dataset.
- **D-02:** Map 1–10 patient ratings to 3-class sentiment using **1–4 Negative / 5–6 Neutral / 7–10 Positive**.

### Text Preprocessing & Casing
- **D-03:** Use a **transformer-safe default** that preserves original casing (required for cased `dmis-lab/biobert-base-cased-v1.1` with `do_lower_case=False`) and retains clinical negation words ("no", "not", "denies", "never") and meaningful punctuation.
- **D-04:** Perform **HTML entity unescaping (`html.unescape`), `<br />`/whitespace normalization, and exact-text deduplication BEFORE** performing the stratified 80/20 split to prevent train/validation leakage.

### Offline Sample Dataset (`sample_consultations.csv`)
- **D-05:** Include **~36–45 curated e-consultations** covering English, Hindi (Devanagari), and Odia (Odia script) across Positive, Neutral, and Negative sentiments, including mixed-sentiment, clinical negation (e.g., *"denies chest pain"*), and Critical vs Non-Critical urgency edge cases.
- **D-06:** Use schema: `id, text, language, sentiment_label, urgency_label, condition, notes`.

### Project & Config Layout
- **D-07:** Structure as an **installable `src/healthcare_sentiment/` package** with `pyproject.toml`, `requirements.txt` (for Google Colab `pip install -r requirements.txt`), and `configs/*.yaml` — **Reversibility:** costly — downstream phases import `healthcare_sentiment.*` and load YAML configs.
- **D-08:** Persist deterministic 80/20 splits (Parquet/CSV) and `class_weights.json` to `data/processed/` so downstream training (Phase 2) and 3-model benchmarking (Phase 4) consume identical splits.

### the agent's Discretion
- Exact YAML key hierarchy, CLI entrypoint naming (e.g., `scripts/prepare_data.py`), and KaggleHub/HuggingFace mirror fallback order.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Project & Requirements
- `.planning/PROJECT.md` — Core constraints (`dmis-lab/biobert-base-cased-v1.1`, WordPiece `max_len=128`, `seed=42`, offline/CPU demoability)
- `.planning/REQUIREMENTS.md` — `DATA-01`, `DATA-02`, `DATA-03` acceptance criteria
- `.planning/ROADMAP.md` — Phase 1 scope and success criteria

### Research & Architecture
- `.planning/research/STACK.md` — Python 3.12+, `kagglehub==1.0.3`, `datasets==5.2.0`, `scikit-learn==1.9.1`, `pandas==3.1.2`
- `.planning/research/ARCHITECTURE.md` — `src/healthcare_sentiment/` package layout and `data/processed/` boundaries
- `.planning/research/PITFALLS.md` — UCI Drug Review HTML entities, duplicate leakage, and `do_lower_case=False` guardrails

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- Greenfield repository — no existing source code yet (`.planning/` and `GEMINI.md` only).

### Established Patterns
- Installable `src/healthcare_sentiment/` package with `configs/` and `data/{raw,processed,sample}/`.

### Integration Points
- Phase 2 (`BioBERT Sentiment & Evaluation`) and Phase 4 (`Multi-Model Benchmark Comparison`) will read persisted splits and `class_weights.json` from `data/processed/`.
- Phase 5 (`Clinical Urgency & Multilingual Inference`) and Phase 6 (`Interactive Clinical Dashboard`) will consume `data/sample/sample_consultations.csv`.

</code_context>

<specifics>
## Specific Ideas

- Sample dataset should include realistic Indian telemedicine/e-consultation examples in English, Hindi, and Odia, plus clinical negation and mixed-sentiment cases.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---

*Phase: 1-Foundation & Reproducible Data Pipeline*
*Context gathered: 2026-12-01*
