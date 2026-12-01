# Phase 1: Foundation & Reproducible Data Pipeline - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-12-01
**Phase:** 1-Foundation & Reproducible Data Pipeline
**Areas discussed:** UCI Drug Review subset & rating mapping, Text preprocessing & casing, Offline sample dataset design, Project & config layout

---

## UCI Drug Review subset & rating mapping

| Option | Description | Selected |
|--------|-------------|----------|
| 24K stratified subset by default (15K Pos / 6.5K Neg / 2.5K Neu) + --full flag | Matches report's Colab baseline and runs fast | ✓ |
| Full 200K+ dataset by default | Maximum training data, slower on CPU/T4 | |
| Small 5K dev subset by default + --full flag | Fastest local CPU iteration | |

| Option | Description | Selected |
|--------|-------------|----------|
| 1–4 Negative / 5–6 Neutral / 7–10 Positive | Standard Drugs.com 3-class mapping matching ~15K/6.5K/2.5K skew | ✓ |
| 1–3 Negative / 4–7 Neutral / 8–10 Positive | Wider Neutral band | |
| Configurable in YAML with 1–4 / 5–6 / 7–10 default | | |

**User's choice:** 24K stratified subset default + `--full` flag; 1–4 Negative / 5–6 Neutral / 7–10 Positive mapping.

---

## Text preprocessing & casing

| Option | Description | Selected |
|--------|-------------|----------|
| Preserve casing + keep negation & clinical punctuation | Matches cased BioBERT (do_lower_case=False) and preserves "no pain" / "not effective" | ✓ |
| Strict report mode (lowercase + strip punctuation/stopwords) | Matches literal report text, risks hurting cased BioBERT & negation | |
| Transformer-safe default + optional --clean-mode classic flag | | |

| Option | Description | Selected |
|--------|-------------|----------|
| HTML unescape + whitespace normalization + deduplication before splitting | Recommended | ✓ |
| Also strip URLs, HTML tags (<br />), and control characters before splitting | | |

**User's choice:** Preserve casing & negation words; unescape HTML, normalize whitespace, and deduplicate before splitting.

---

## Offline sample dataset design

| Option | Description | Selected |
|--------|-------------|----------|
| ~36–45 curated e-consultations (EN/HI/OR, all 3 sentiments, mixed/negation & critical urgency) | Recommended | ✓ |
| ~15–20 minimal smoke-test rows (EN/HI/OR) | | |
| ~100+ rows for mini offline training + dashboard testing | | |

| Option | Description | Selected |
|--------|-------------|----------|
| id, text, language, sentiment_label, urgency_label, condition, notes | Recommended | ✓ |
| Minimal: text, language, sentiment_label, urgency_label | | |

**User's choice:** ~36–45 curated EN/HI/OR e-consultations with full schema (`id, text, language, sentiment_label, urgency_label, condition, notes`).

---

## Project & config layout

| Option | Description | Selected |
|--------|-------------|----------|
| Installable src/healthcare_sentiment/ + pyproject.toml + requirements.txt + configs/*.yaml | Clean modular package, works locally and via pip install -e . in Colab | ✓ |
| Flat scripts/ directory + requirements.txt + config.py | Simpler, no package install step | |

| Option | Description | Selected |
|--------|-------------|----------|
| Save processed train/val Parquet or CSV + class_weights.json to data/processed/ | Recommended | ✓ |
| Compute splits on-the-fly in memory only | | |

**User's choice:** Installable `src/healthcare_sentiment/` package with `pyproject.toml`, `requirements.txt`, `configs/*.yaml`, and persisted splits + `class_weights.json` in `data/processed/`.

---

## the agent's Discretion

- Exact YAML key hierarchy, CLI entrypoint naming, and KaggleHub/HuggingFace mirror fallback order.

## Deferred Ideas

None.
