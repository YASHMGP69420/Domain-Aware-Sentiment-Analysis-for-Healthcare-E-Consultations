# Phase 05: Clinical Urgency & Multilingual Inference - Research

**Researched:** 2026-12-02
**Domain:** Clinical Urgency Triage (Negation/Temporal Guards, Head+Tail Chunking) & Multilingual Inference (EN/HI/OR Detection + Translation)
**Confidence:** HIGH

## Summary

Phase 05 adds two decoupled capabilities on top of the existing Phase 2 `SentimentPredictor` (`src/healthcare_sentiment/models/predict.py`):
1. **Clinical Urgency Detection (`URG-01`, `URG-02`)**: Classifying any e-consultation as `Critical` or `Non-Critical` with an urgency score independent of sentiment polarity (`Positive`, `Neutral`, `Negative`). Because clinical text frequently contains negated red flags (e.g., *"Patient denies chest pain or dyspnea today"*) or late-appearing critical symptoms beyond BioBERT's 128-token window, the urgency module must apply negation/temporal guards and head+tail >128-token chunking.
2. **Multilingual Detection & Translation-Backed Inference (`LANG-01`, `LANG-02`)**: Detecting English (`en`), Hindi (`hi`, Devanagari `\u0900-\u097F`), and Odia (`or`, Odia `\u0B00-\u0B7F`) via Unicode script pre-filtering + `lingua-language-detector`, then translating Hindi and Odia inputs to English (via `facebook/nllb-200-distilled-600M` offline, `deep-translator` online, or a built-in clinical glossary fallback for offline/CPU demoability) while preserving both `original_text` and `translated_text` for BioBERT sentiment inference and SHAP explanation.

**Primary recommendation:** Implement `src/healthcare_sentiment/urgency/` (rule+lexicon urgency scorer with negation/temporal window guards and head+tail token chunking) and `src/healthcare_sentiment/multilingual/` (Unicode pre-filter + `lingua` detector + tiered NLLB-200 / `deep-translator` / clinical glossary translator), then expose a unified `ClinicalInferencePipeline` that returns sentiment, urgency, language metadata, and both original/translated text.

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| URG-01 | System classifies each e-consultation as Critical vs Non-Critical with an urgency score independent of sentiment polarity. | Decoupled `UrgencyClassifier` scoring clinical red-flag concepts/phrases without reading sentiment labels. |
| URG-02 | Urgency module applies negation/temporal guards and head+tail >128-token chunking so negated symptoms don't false-trigger and late-appearing red flags aren't truncated. | Negation/temporal cue windowing (e.g., `denies`, `no`, `without`, `resolved`, `last year`) + head+tail chunking (first 64 + last 64 tokens when >128). |
| LANG-01 | System detects English, Hindi (Devanagari `\u0900-\u097F`), and Odia (`\u0B00-\u0B7F`) using Unicode pre-filtering + `lingua-language-detector`. | Fast Unicode script-range ratio check (`\u0900-\u097F` -> `hi`, `\u0B00-\u0B7F` -> `or`) with `lingua` fallback for Latin/mixed/ambiguous inputs. |
| LANG-02 | System translates Hindi and Odia inputs to English (NLLB-200 / `deep-translator` + clinical glossary fallback) and preserves both original and translated text for BioBERT + SHAP. | Tiered `ClinicalTranslator`: `nllb-200-distilled-600M` (offline GPU/CPU) -> `deep-translator` (online) -> deterministic clinical phrase glossary fallback (offline CPU), returning `TranslationResult(original_text, translated_text, source_language, backend)`. |
</phase_requirements>

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Language detection (`en`/`hi`/`or`) | Multilingual Pipeline (`multilingual/detect.py`) | — | Pure text preprocessing before translation or model inference. |
| Translation (`hi`/`or` -> `en`) | Multilingual Pipeline (`multilingual/translate.py`) | Clinical Glossary Fallback | Preserves BioBERT English biomedical vocabulary and English SHAP token attributions. |
| Clinical Urgency Scoring | Urgency Module (`urgency/detector.py`) | — | Decoupled from sentiment polarity; inspects translated English text with negation/temporal guards and head+tail chunking. |
| Sentiment Inference | `SentimentPredictor` (`models/predict.py`) | — | Consumes `translated_text` (or `original_text` if `en`) with `max_length=128`. |

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `lingua-language-detector` | `>=2.1,<3` (`2.2.0` in STACK.md) | Offline language detection (`en`, `hi`, `or`) | Accurate on short/noisy clinical text where `langdetect` fails `[CITED: .planning/research/STACK.md]`. |
| `deep-translator` | `>=1.11,<2` (`1.11.4` in STACK.md) | Lightweight online translation fallback | Low-RAM CPU demos when loading 600M NLLB-200 is impractical `[CITED: .planning/research/STACK.md]`. |
| `transformers` | `>=5.0,<6` (installed) | `facebook/nllb-200-distilled-600M` offline translation | Natively supports `ory_Orya`, `hin_Deva`, `eng_Latn` `[CITED: .planning/research/STACK.md]`. |
| `torch` | `>=2.10,<3` (installed) | Tensor backend for BioBERT & NLLB-200 | Already in `pyproject.toml` `[VERIFIED: pyproject.toml:17]`. |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| `re` / `unicodedata` | stdlib | Unicode script range pre-filtering (`\u0900-\u097F`, `\u0B00-\u0B7F`) | Always run before `lingua` for deterministic, zero-latency Devanagari/Odia detection. |

**Installation gap found:** `lingua-language-detector` and `deep-translator` are **not yet** in `pyproject.toml` `[VERIFIED: pyproject.toml:10-24]` and `import lingua` raised `ModuleNotFoundError` in the active Python 3.14.6 environment. Planner must add `lingua-language-detector>=2.1,<3` and `deep-translator>=1.11,<2` to `pyproject.toml` dependencies.

## Package Legitimacy Audit

| Package | Registry | Age | Downloads | Source Repo | Verdict | Disposition |
|---------|----------|-----|-----------|-------------|---------|-------------|
| `lingua-language-detector` | PyPI | Established | High | `pemistahl/lingua-py` | `[ASSUMED]` | Listed in `STACK.md`; add to `pyproject.toml` |
| `deep-translator` | PyPI | Established | High | `nidhaloff/deep-translator` | `[ASSUMED]` | Listed in `STACK.md`; add to `pyproject.toml` |

*(Note: `gsd-tools` legitimacy seam was not invoked in this session; both packages are already locked in `.planning/research/STACK.md` and `GEMINI.md`.)*

## Architecture Patterns

### System Architecture Diagram

```
Raw Input Text (EN / HI / OR)
       │
       ▼
┌──────────────────────────────┐
│ LanguageDetector             │
│ 1. Unicode script ratio      │
│    \u0900-\u097F -> "hi"     │
│    \u0B00-\u0B7F -> "or"     │
│ 2. Lingua (EN/HI/OR) fallback│
└──────────────┬───────────────┘
               │ (lang, confidence)
               ▼
┌──────────────────────────────┐
│ ClinicalTranslator           │
│ if lang == "en": passthrough │
│ else: NLLB-200 ->            │
│   deep-translator ->         │
│   clinical glossary fallback │
└──────────────┬───────────────┘
               │ TranslationResult(original_text, translated_text, source_language, backend)
       ┌───────┴───────────────────────┐
       ▼                               ▼
┌────────────────────────┐   ┌──────────────────────────────┐
│ SentimentPredictor     │   │ UrgencyDetector              │
│ (BioBERT, max_len=128) │   │ 1. Head+Tail chunking (>128) │
│ -> label, probs        │   │ 2. Red-flag pattern matching │
└────────────────────────┘   │ 3. Negation & temporal guard │
                             │ -> Critical / Non-Critical   │
                             └──────────────────────────────┘
```

### Pattern 1: Decoupled Urgency Detection with Negation/Temporal Guards & Head+Tail Chunking
**What:** Score urgency solely on clinical red-flag evidence in `translated_text`, completely independent of `SentimentPredictor` output.
**When to use:** Every e-consultation inference call.
**Key mechanics:**
- **Head+Tail Chunking (`URG-02`):** If whitespace/word-piece token count exceeds 128, evaluate both the first 64 tokens (head) and last 64 tokens (tail) — or evaluate sliding/head+tail windows — so late-appearing red flags (e.g., *"wait was long... however I now have crushing chest pain"*) are never truncated.
- **Negation Guards (`URG-02`):** Check a pre-match window (e.g., 5 tokens before a matched red flag) for clinical negation cues (`no`, `not`, `denies`, `denied`, `without`, `negative for`, `absent`, `ruled out`, `neither`, `nor`). Also handle clause boundaries (`.` `,` `;` `but` `however`) so negation doesn't bleed across clauses.
- **Temporal/Resolved Guards (`URG-02`):** Check a surrounding window for historical/resolved cues (`resolved`, `years ago`, `months ago`, `history of`, `past`, `previously`, `no longer`) so past resolved events do not trigger `Critical`.
- **Output:** `UrgencyResult(label="Critical"|"Non-Critical", score=float [0,1], matched_flags=list[str], negated_flags=list[str], chunk_strategy="full"|"head_tail")`.

### Pattern 2: Unicode Pre-Filter + Lingua Language Detection (`LANG-01`)
**What:** Count characters in Devanagari (`\u0900-\u097F`) and Odia (`\u0B00-\u0B7F`) blocks. If a non-trivial script ratio (e.g., `>= 0.15` of alphabetic characters or `>= 3` script characters) is present, return `"hi"` or `"or"` immediately. Otherwise, invoke `lingua.LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.HINDI, Language.ODIA).build()` (note: verify `Language.ODIA` vs `Language.ORIYA` enum name in `lingua` at implementation time).

### Pattern 3: Tiered Translation with Original+Translated Preservation (`LANG-02`)
**What:** Return a structured `TranslationResult` dataclass containing `original_text`, `translated_text`, `source_language`, and `backend` (`"passthrough"`, `"nllb-200"`, `"deep-translator"`, `"glossary"`).
**Why:** Offline/CPU environments and unit tests must never fail if NLLB-200 weights aren't downloaded or internet is unavailable. A built-in clinical phrase/keyword glossary covering `data/sample/sample_consultations.csv` Hindi/Odia terms guarantees deterministic offline/CPU demoability.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Statistical language ID for Latin/romanized text | Custom n-gram frequency tables | `lingua-language-detector` | Handles short strings and mixed scripts reliably. |
| Neural machine translation | Custom seq2seq model | `facebook/nllb-200-distilled-600M` / `deep-translator` | Odia (`ory_Orya`) and Hindi (`hin_Deva`) are already supported out of the box. |

## Common Pitfalls

### Pitfall 1: Negation Bleeding Across Clauses
**What goes wrong:** `"No fever today, but severe chest pain started"` — a naive `"no" in sentence` check suppresses `"chest pain"`.
**How to avoid:** Restrict negation scope to the same clause (stop at `,`, `;`, `.`, `but`, `however`, `although`) and within a 4–6 token lookback window.

### Pitfall 2: Loading NLLB-200 (600M params) Eagerly on CPU
**What goes wrong:** Downloading/loading `facebook/nllb-200-distilled-600M` (~2.4 GB) on every import or unit test stalls CPU runs.
**How to avoid:** Lazy-load NLLB-200 only when explicitly requested (`backend="nllb"` or `auto` with local cache), and default CPU/offline demos to `deep-translator` -> `glossary` fallback.

### Pitfall 3: Losing Original Text After Translation
**What goes wrong:** Overwriting `text` with `translated_text` prevents the Streamlit UI from displaying the patient's original Hindi/Odia consultation alongside the English translation and SHAP highlights.
**How to avoid:** Always return both `original_text` and `translated_text` in `TranslationResult` and `ClinicalInferenceResult`.

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | `lingua-language-detector` and `deep-translator` install cleanly on Python 3.14.6 | Standard Stack | May need `pip install` verification; fallback to Unicode + glossary still works. |
| A2 | `lingua` enum uses `Language.ODIA` (or `Language.ORIYA`) | Pattern 2 | Minor import adjustment during implementation. |

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| Python | Runtime | ✓ | 3.14.6 | — |
| `pytest` | Testing | ✓ | 9.2.0 | — |
| `lingua-language-detector` | `LANG-01` | ✗ | — | Install via `pip` / add to `pyproject.toml`; Unicode pre-filter works standalone |
| `deep-translator` | `LANG-02` | ✗ | — | Install via `pip` / add to `pyproject.toml`; clinical glossary fallback works offline |

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | `pytest` 9.2.0 |
| Config file | `pyproject.toml` (`[tool.pytest.ini_options]`, `testpaths = ["tests"]`) |
| Quick run command | `pytest tests/test_urgency.py tests/test_multilingual.py -q` |
| Full suite command | `pytest -q` |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| URG-01 | Critical vs Non-Critical independent of sentiment | unit | `pytest tests/test_urgency.py -k "independent" -x` | ❌ Wave 0 |
| URG-02 | Negation/temporal guards & head+tail >128 chunking | unit | `pytest tests/test_urgency.py -k "negation or temporal or chunk" -x` | ❌ Wave 0 |
| LANG-01 | EN/HI/OR detection via Unicode + Lingua | unit | `pytest tests/test_multilingual.py -k "detect" -x` | ❌ Wave 0 |
| LANG-02 | HI/OR translation + original/translated preservation | unit | `pytest tests/test_multilingual.py -k "translate" -x` | ❌ Wave 0 |

### Wave 0 Gaps
- [ ] `tests/test_urgency.py` — covers `URG-01`, `URG-02`
- [ ] `tests/test_multilingual.py` — covers `LANG-01`, `LANG-02`

## Security Domain

| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| V5 Input Validation | yes | Validate non-empty strings, handle malformed/empty Unicode gracefully without crashing |

## Sources

### Primary (HIGH confidence)
- `src/healthcare_sentiment/models/predict.py` — `SentimentPredictor` API and `max_length=128` contract
- `data/sample/sample_consultations.csv` — 42 EN/HI/OR clinical examples including negation, mixed sentiment, and critical urgency cases
- `.planning/research/STACK.md` — Locked stack decisions for `lingua-language-detector`, `deep-translator`, and `facebook/nllb-200-distilled-600M`

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH - aligned with `STACK.md` and `pyproject.toml`
- Architecture: HIGH - clean modular separation (`urgency/` and `multilingual/`)
- Pitfalls: HIGH - clause-scoped negation and lazy NLLB loading are well-understood

**Research date:** 2026-12-02
**Valid until:** 2027-01-01 (30 days)
