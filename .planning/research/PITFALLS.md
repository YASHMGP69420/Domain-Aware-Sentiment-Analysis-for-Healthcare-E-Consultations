# Pitfalls Research

**Domain:** Healthcare E-Consultation Domain-Aware Sentiment Analysis, Clinical Urgency Detection, SHAP Explainability & Multilingual (English/Hindi/Odia) NLP
**Researched:** 2026-12-01
**Confidence:** HIGH

## Critical Pitfalls

### Pitfall 1: BioBERT `do_lower_case` Silent Lowercasing & Tokenizer Mismatch Across Benchmarks

**What goes wrong:**
`dmis-lab/biobert-base-cased-v1.1` is a cased biomedical model, yet legacy HuggingFace tokenizer configs or careless `AutoTokenizer.from_pretrained(...)` calls without explicit `do_lower_case=False` have historically caused silent lowercasing or inconsistent casing behavior. Worse, when benchmarking BioBERT vs. ClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`) vs. RoBERTa (`roberta-base`), developers often reuse tokenization/special-token assumptions (`[CLS]`/`[SEP]` WordPiece vs. `<s>`/`</s>` byte-level BPE with `Ġ` space prefixes), corrupting inputs or invalidating side-by-side comparisons.

**Why it happens:**
BioBERT and ClinicalBERT inherit BERT's 30k WordPiece vocabulary, while RoBERTa uses byte-level BPE. Developers treat `AutoTokenizer` as a drop-in black box across all three models without verifying `do_lower_case`, special token IDs, or subword fragmentation on drug names and clinical acronyms (e.g., `CD` vs. `Cd`, `mg` vs. `MG`, `IV` vs. `iv`).

**How to avoid:**
1. Explicitly instantiate BioBERT's tokenizer with `AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1", do_lower_case=False)` and assert `tokenizer.do_lower_case is False` in unit tests.
2. Never share token IDs, `vocab_size`, or hardcoded `[CLS]`/`[SEP]` strings across model families—always bind each model to its own `AutoTokenizer` inside a unified `BenchmarkModelConfig` wrapper.
3. Log out-of-vocabulary subword fragmentation rates per model on sample clinical jargon so benchmark deltas are interpreted with tokenizer differences in mind.

**Warning signs:**
- BioBERT's `tokenizer.tokenize("CD4 T-cell")` produces lowercase `["cd", "##4", ...]` tokens.
- RoBERTa benchmark runs throw `IndexError` or silently drop separator tokens when custom collators assume `[CLS]`/`[SEP]`.

**Phase to address:**
Phase 2 (BioBERT Sentiment Pipeline) and Phase 4 (Model Benchmark Comparison).

---

### Pitfall 2: UCI Drug Review HTML Pollution, Duplicate Leakage & Neutral-Class Collapse

**What goes wrong:**
Raw UCI Drug Review text (`Drugs.com`) contains unescaped HTML entities (`&#039;`, `&quot;`, `&amp;`, `<br />`), exact/near-duplicate reviews across conditions or drug variants, and severe 10-star rating skew (15K Positive / 6.5K Negative / 2.5K Neutral). Models trained without deduplication and unescaping memorize leaked test samples, while models evaluated on raw accuracy collapse on the minority Neutral class (predicting mostly Positive/Negative) and look deceptively strong.

**Why it happens:**
The dataset was web-scraped and includes formatting artifacts and cross-posted reviews. Meanwhile, patients rarely write "average" 5–6 star reviews, creating a 6:1 Positive-to-Neutral imbalance. Standard `CrossEntropyLoss` and `train_test_split` without pre-split deduplication or stratification amplify both leakage and majority-class bias.

**How to avoid:**
1. Run `html.unescape()` and strip HTML tags/control characters *before* any tokenization or deduplication.
2. Deduplicate on normalized review text (`df.drop_duplicates(subset=["clean_review"])`) *before* the 80/20 stratified train/validation split—never after.
3. Do not rely on overall Accuracy alone: track **Macro-F1**, **per-class F1**, and **per-class ROC-AUC** (specifically monitoring Neutral ROC-AUC, which was 0.89 vs. 0.97 Positive in the Colab prototype).
4. Use inverse-frequency class weights (`compute_class_weight("balanced", ...)`) or focal loss in `CrossEntropyLoss` to prevent Neutral-class collapse, and verify on the validation split.
5. For the small Cleveland Clinic binary dataset (which hit 100% accuracy / 1.00 ROC-AUC in 3 epochs), treat it strictly as a smoke-test / secondary domain check with early stopping and weight decay, not as proof of generalization.

**Warning signs:**
- SHAP highlights `&#`, `039`, or `quot` as top sentiment tokens.
- Validation accuracy > 87% while Neutral recall/F1 is < 0.55.
- Cleveland Clinic Phase 1 hits 1.00 ROC-AUC within epoch 1–2 (memorization/overfitting).

**Phase to address:**
Phase 1 (Reproducible Data Pipeline) and Phase 2 (BioBERT Sentiment Pipeline).

---

### Pitfall 3: `max_length=128` Silent Truncation of Late-Appearing Adverse Effects

**What goes wrong:**
Patient e-consultations and drug reviews frequently start with positive or neutral context (*"I started taking this medication 3 weeks ago for chronic migraines and at first it helped..."*) and place critical negative side effects, dosage failures, or distress signals at the end (*"...but yesterday I developed severe chest tightness and blurred vision."*). With `max_length=128` tokens (mandated for reproducible baseline parity), WordPiece fragmentation of drug names consumes the budget early and silently truncates the decisive tail of the text.

**Why it happens:**
`tokenizer(..., truncation=True, max_length=128)` defaults to right-side truncation (`truncation_side="right"`), discarding everything past ~80–100 English words (even fewer for medical jargon or Indic scripts).

**How to avoid:**
1. Keep `max_length=128` for the reproducible baseline benchmark (per project constraints), **but** explicitly measure and log the % of truncated samples in UCI Drug Review and sample e-consultations.
2. For inference/urgency detection on long e-consultations (>128 tokens), implement a **sliding-window / head+tail chunking** strategy (e.g., first 64 + last 64 tokens, or chunk-level max-pooling for urgency risk) so critical late-appearing distress is never silently dropped.
3. Surface a visible UI warning in the dashboard whenever an input exceeds 128 tokens and was chunked or truncated.

**Warning signs:**
- Long patient messages with severe symptoms in the final sentence are classified as Positive or Non-Urgent.
- SHAP explanation plots stop mid-sentence without highlighting the tail of the user's input.

**Phase to address:**
Phase 2 (BioBERT Sentiment Pipeline) and Phase 5 (Urgency Detection Module).

---

### Pitfall 4: SHAP Subword Fragmentation, OOD Masking & CPU Latency Timeouts

**What goes wrong:**
Passing raw BioBERT subwords into `shap.maskers.Text` produces fractured, clinically meaningless attributions (`"un"`, `"##believ"`, `"##able"` or split drug names), and perturbing individual subwords creates out-of-distribution sequences that distort transformer attention. Worse, running SHAP's default explainer on a CPU-only machine or Streamlit Cloud can take 30–120+ seconds per consultation, freezing the UI.

**Why it happens:**
SHAP perturbs human-interpretable units (words), whereas BioBERT/RoBERTa operate on WordPiece/BPE subwords. Furthermore, `shap.Explainer` on a transformer requires dozens to hundreds of forward passes per text sample; without `PartitionExplainer`, batching, or `max_evals` caps, CPU inference stalls.

**How to avoid:**
1. Wrap the HuggingFace `pipeline("text-classification", model=..., tokenizer=..., top_k=None)` with `shap.Explainer(pipe)` (which uses `PartitionExplainer` + tokenizer-aware hierarchical grouping) rather than KernelSHAP.
2. Use the model's native `tokenizer.mask_token` in `shap.maskers.Text(tokenizer)` and aggregate subword `##` attributions back to whole-word spans before rendering custom clinical highlights, or validate `shap.plots.text(..., display=False)`.
3. Cap `max_evals` (e.g., `max_evals=150–250` on CPU vs. higher on GPU) and enforce `batch_size` in the pipeline wrapper to keep CPU latency under ~3–8 seconds for typical 128-token inputs.
4. Cache both the loaded explainer (`@st.cache_resource`) and computed SHAP values (`@st.cache_data`) so Streamlit widget reruns never recompute SHAP.

**Warning signs:**
- SHAP highlights `##ing`, `##ed`, or isolated prefixes with contradictory red/blue scores.
- Clicking a UI button in Streamlit triggers a 60s+ hang while SHAP re-runs.

**Phase to address:**
Phase 3 (SHAP Explainable AI) and Phase 7 (Interactive Clinical Dashboard).

---

### Pitfall 5: Clinical Urgency False Negatives from Negation, Hedging & Dual Sentiment

**What goes wrong:**
Treating urgency detection as a simple threshold on Negative sentiment—or relying on naive keyword matching—causes dangerous **false negatives** (missing acute crises) and **false positives** (flagging resolved history):
- **Negation scope errors:** *"Patient denies suicidal ideation, but feels hopeless and trapped"* or *"It is not uncommon to experience severe chest pain"* misclassified because `"denies"` / `"not"` suppresses the entire sentence.
- **Hedging / Uncertainty:** *"Possible pulmonary embolism"* or *"Might be having an allergic reaction"* down-ranked because `"possible"` / `"might"` softens polarity.
- **Dual sentiment in medical feedback:** *"This medication caused terrible nausea for days, but it completely cured my infection and saved my life"* mixes severe side-effect keywords with Positive overall sentiment.

**Why it happens:**
Sentiment polarity (happy/unhappy with treatment) and clinical urgency (acute physiological/psychological risk requiring escalation) are orthogonal axes. Standard sentiment classifiers optimize for overall review rating, not acute symptom assertion status or temporal immediacy (*"had chest pain in 2019"* vs. *"having crushing chest pain right now"*).

**How to avoid:**
1. Decouple **Sentiment Classification** (Positive/Neutral/Negative) from **Urgency Detection** (Critical vs. Non-Critical) as separate heads/modules—never derive urgency solely from `sentiment == "Negative"`.
2. Combine a domain-trained classifier or contextual assertion/negation check with high-recall clinical red-flag patterns (acute pain, dyspnea, suicidal ideation, anaphylaxis) and explicit negation/temporal guards (distinguishing *"no chest pain"* from *"worsening chest pain"*).
3. Optimize the urgency module for **Recall / Sensitivity** (asymmetric penalty for false negatives) and expose confidence + matched risk signals transparently in the UI.

**Warning signs:**
- *"I'm fine, just can't breathe properly since morning"* scored as Neutral/Non-Urgent.
- *"No fever, no chills, no chest pain"* flagged as Critical due to `"chest pain"` keyword match.

**Phase to address:**
Phase 5 (Urgency Detection Module).

---

### Pitfall 6: Hindi & Odia Language Detection Failures, Code-Mixing & Translation-SHAP Drift

**What goes wrong:**
Standard Python language detectors (`langdetect`) frequently throw `LangDetectException` on short clinical phrases or confuse **Odia (`ଓଡ଼ିଆ`)** with Bengali/Assamese, and both `langdetect` and `fasttext` misclassify **Romanized Hindi/Odia** (*"bahut dard ho raha hai"*, *"mote bahut jor re pain heuchi"*) as English or Indonesian. Furthermore, if Hindi/Odia text is translated to English before running BioBERT + SHAP, two silent bugs appear:
1. Machine translation can drop or invert clinical negations/idioms.
2. SHAP attributions are computed on the *translated English tokens*, NOT the original Hindi/Odia tokens the clinician/patient actually wrote—making token highlighting impossible to map back 1:1 to the source text unless handled explicitly.

**Why it happens:**
Low-resource Indic scripts (especially Odia, Unicode block `U+0B00–U+0B7F`) are underrepresented in general-purpose n-gram detectors, and Indic healthcare e-consultations heavily mix English medical terms (*"fever"*, *"tablet"*, *"BP"*) with Hindi/Odia syntax.

**How to avoid:**
1. Implement a **deterministic Unicode script pre-filter** before any statistical detector:
   - Devanagari (`\u0900-\u097F`) → Hindi (`hi`)
   - Odia (`\u0B00-\u0B7F`) → Odia (`or`)
   - Latin-only → run lightweight Hinglish/Odianglish indicator check or English fallback.
2. If using a **Translate-then-BioBERT** architecture for v1 (to preserve BioBERT domain fidelity), explicitly display *both* the original Hindi/Odia input and the English translation in the UI, and clarify that SHAP token highlights correspond to the English clinical translation (or use a multilingual transformer like `XLM-RoBERTa` / `IndicBERT` for native-script inference with a clear accuracy tradeoff note).
3. Include a curated offline Hindi & Odia test suite (including negated and code-mixed medical sentences) so multilingual routing works without internet/API dependencies if an offline translator/model is cached.

**Warning signs:**
- Odia text (`ମୁଁ ବହୁତ ଅସୁସ୍ଥ ଅନୁଭବ କରୁଛି`) detected as `bn` (Bengali) or `en`.
- Code-mixed Hinglish (*"sir pet me bahut pain hai"*) routed straight to English BioBERT with degraded confidence and garbled SHAP tokens.
- UI tries to overlay English SHAP indices onto Hindi/Odia character offsets, crashing or highlighting random characters.

**Phase to address:**
Phase 6 (Multilingual Support: English, Hindi, Odia) and Phase 7 (Interactive Clinical Dashboard).

---

## Technical Debt Patterns

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|-------------------|----------------|-----------------|
| Hardcoding Kaggle/Colab `/content/drive/...` paths | Quick notebook execution | Breaks local CPU/GPU runs and CI/CD completely | Never — use `pathlib` + config-driven data paths + built-in sample fallback |
| Deriving Urgency strictly from `Negative` probability > 0.8 | Zero extra training data needed | High false-negative rate on stoic/hedged acute symptoms; false positives on mild side-effect complaints | Never for final Urgency module; only as a temporary baseline feature |
| Computing SHAP synchronously on every Streamlit rerun | Simple 5-line script | 30–120s UI freeze on CPU; browser timeouts | Never — always cache model (`@st.cache_resource`) and results (`@st.cache_data`) |
| Relying on live Google Translate unofficial scraping (`googletrans`) | Zero local model download | Frequent HTTP 429/IP blocks, broken offline demos, non-reproducible results | Never in production/v1 demo — use local HuggingFace NMT (`IndicTrans2` / `NLLB-200` / `Helsinki-NLP`) or multilingual transformer with graceful fallback |
| Saving only model weights without `tokenizer` and `label2id` mapping | Smaller checkpoint | Label index swaps (`0=Negative` vs `0=Positive`) between BioBERT, ClinicalBERT, and RoBERTa | Never — always `save_pretrained()` both model and tokenizer with explicit `id2label` |

## Integration Gotchas

| Integration | Common Mistake | Correct Approach |
|-------------|----------------|------------------|
| **SHAP + Streamlit** | Calling `shap.plots.text(sv)` directly, expecting it to render like Matplotlib | Pass `display=False` to `shap.plots.text(sv, display=False)`, wrap with `f"<head>{shap.getjs()}</head><body>{html}</body>"`, and render via `streamlit.components.v1.html(..., height=..., scrolling=True)` |
| **Kaggle / HuggingFace Datasets** | Failing with `OSError` / auth error when `kaggle.json` is missing or offline | Wrap dataset loaders with `try/except` fallback to the built-in lightweight e-consultation sample CSV so CPU/offline demos never crash |
| **HuggingFace `pipeline` + SHAP** | Passing `return_all_scores=True` (deprecated in newer `transformers`) | Use `top_k=None` in `transformers.pipeline("text-classification", ...)` so all class probabilities are returned cleanly for multi-class SHAP |
| **PyTorch CPU/GPU Portability** | Hardcoding `.cuda()` or `fp16=True` in `TrainingArguments` | Detect `torch.cuda.is_available()`, guard `fp16=torch.cuda.is_available()`, and load saved checkpoints with `map_location=torch.device("cpu")` fallback |

## Performance Traps

| Trap | Symptoms | Prevention | When It Breaks |
|------|----------|------------|----------------|
| Uncapped SHAP `max_evals` on CPU | Single consultation analysis takes >60s; Streamlit times out | Use `PartitionExplainer` via HF `pipeline`, cap `max_evals=150–200`, batch perturbations | Immediately on any CPU-only laptop or Colab CPU runtime |
| Loading 3 benchmark models + NMT model simultaneously in RAM | `OutOfMemoryError` (OOM) in 12–16 GB RAM / Colab free tier | Lazy-load models on demand in dashboard, `del model; torch.cuda.empty_cache()` between benchmark runs | >2 transformer models loaded concurrently in 8–16 GB RAM |
| Tokenizing entire UCI Drug Review (~160K–215K rows) in Python loop | 15+ min preprocessing bottleneck | Use `datasets.Dataset.map(..., batched=True)` or batched tokenizer calls | >20K reviews |

## Security & Clinical Safety Mistakes

| Mistake | Risk | Prevention |
|---------|------|------------|
| Presenting sentiment/urgency scores as medical diagnosis in UI | Clinician or user over-trusts automated triage on false negatives | Display explicit **"Research Prototype — Not a Medical Device / Clinical Decision Support Only"** disclaimer and surface raw confidence + SHAP evidence |
| Logging full patient consultation text in plain-text debug logs | Accidental exposure of sensitive health narratives (PII/PHI) | Redact or truncate text in application logs; process inputs in-memory only without persisting user submissions to disk |
| Unsanitized HTML injection in custom SHAP/Streamlit renderers | XSS if patient feedback contains `<script>` or raw HTML tags | Escape user text with `html.escape()` before building custom HTML attribution spans |

## UX Pitfalls

| Pitfall | User Impact | Better Approach |
|---------|-------------|-----------------|
| Showing raw WordPiece `##` tokens in clinician dashboard | Clinicians see `["chest", "tight", "##ness"]` with split colors and distrust the explanation | Merge `##` subword SHAP scores back to word-level spans (sum of subword Shapley values) for clean word-level highlighting |
| Hiding Neutral class uncertainty | High-confidence-looking predictions on ambiguous mixed feedback | Display full 3-class probability bar (Positive / Neutral / Negative) alongside the winning label |
| Freezing UI with no progress indicator during SHAP/translation | User clicks "Analyze" multiple times, queuing duplicate heavy runs | Wrap inference + SHAP in `st.spinner(...)` and disable/debounce duplicate submissions via `st.session_state` |

## "Looks Done But Isn't" Checklist

- [ ] **Reproducible Data Pipeline:** HTML entities unescaped AND duplicates removed *before* 80/20 split — verify `len(set(train_texts) & set(val_texts)) == 0`.
- [ ] **BioBERT Casing:** `do_lower_case=False` explicitly verified — verify `"CD4"` does not tokenize as `["cd", "##4"]`.
- [ ] **3-Class Evaluation:** Macro-F1 and per-class ROC-AUC reported (not just Accuracy) — verify Neutral class F1 and ROC-AUC are explicitly logged.
- [ ] **Model Benchmark:** BioBERT, ClinicalBERT, and RoBERTa evaluated on the *exact same* deduplicated validation split with their *own* tokenizers and `id2label` mappings verified.
- [ ] **SHAP Explainability:** Works on local CPU without timeout, handles `max_length=128` cleanly, and renders inside Streamlit via `shap.getjs()` + `components.html` (not raw HTML text).
- [ ] **Urgency Detection:** Tested against negated (*"no chest pain"*), hedged (*"possible reaction"*), and stoic/resigned clinical phrasing — verify zero obvious false negatives on crisis test cases.
- [ ] **Multilingual (Hindi/Odia):** Tested with native Devanagari (`U+0900–U+097F`), native Odia (`U+0B00–U+0B7F`), and code-mixed medical inputs; UI clearly aligns SHAP highlights with the analyzed text.
- [ ] **Offline/CPU Demoability:** Dashboard starts and analyzes the built-in sample e-consultation dataset with zero internet/Kaggle credentials and no GPU.

## Recovery Strategies

| Pitfall | Recovery Cost | Recovery Steps |
|---------|---------------|----------------|
| Duplicate leakage discovered after training | MEDIUM | Deduplicate raw dataset before split, regenerate split indices with fixed seed, re-run 3-epoch fine-tuning (~10–20 min on GPU) |
| Neutral class collapse (low Neutral F1) | LOW | Re-run fine-tuning with `compute_class_weight("balanced")` in `CrossEntropyLoss` without changing data pipeline |
| SHAP too slow on CPU during live demo | LOW | Lower `max_evals` to 100–150, pre-compute and cache SHAP explanations for all built-in sample e-consultations |
| `langdetect` misclassifying Odia in demo | LOW | Drop in deterministic Unicode range check (`\u0B00-\u0B7F` / `\u0900-\u097F`) in front of detector |

## Pitfall-to-Phase Mapping

| Pitfall | Prevention Phase | Verification |
|---------|------------------|--------------|
| HTML artifacts, duplicate leakage & class imbalance | Phase 1 (Data Pipeline) | Zero train/val text overlap; zero `&quot;`/`&#039;` tokens; stratified class counts logged |
| BioBERT `do_lower_case=False` & `max_length=128` truncation | Phase 2 (BioBERT Pipeline) | Unit test asserting `tokenizer.do_lower_case is False` and truncation rate logged |
| SHAP subword fragmentation & CPU latency | Phase 3 (SHAP Explainability) | Word-level aggregated attribution test + CPU latency benchmark (<10s for 128 tokens) |
| Benchmark tokenizer/`id2label` mismatch | Phase 4 (Model Benchmark) | Automated assertion that each model uses its own tokenizer and identical validation split |
| Urgency negation/hedging false negatives | Phase 5 (Urgency Detection) | Curated adversarial test suite (negation, hedging, dual sentiment, acute crisis) passes |
| Odia/Hindi detection & translation-SHAP misalignment | Phase 6 (Multilingual Support) | Unit tests for Devanagari, Odia Unicode, and code-mixed medical inputs |
| Streamlit `shap.plots.text` rendering & rerun hangs | Phase 7 (Clinical Dashboard) | End-to-end CPU smoke test on built-in sample dataset with cached SHAP & no UI freeze |

## Sources

- HuggingFace Transformers & BioBERT tokenizer casing behavior (`dmis-lab/biobert-base-cased-v1.1` `do_lower_case` issue & WordPiece vs. RoBERTa BPE differences)
- SHAP documentation & `PartitionExplainer` / `shap.maskers.Text` subword grouping and `shap.getjs()` Streamlit integration patterns
- UCI Drug Review (`Drugs.com`) dataset documentation and published NLP preprocessing post-mortems (HTML entity artifacts, duplicate reviews, 10-star rating skew)
- Clinical NLP assertion/negation literature (NegEx, contextual assertion, hedging, and false-negative risks in clinical urgency/triage)
- Indic NLP / Odia (`U+0B00–U+0B7F`) language detection and machine translation literature (`langdetect` vs. Unicode/fastText, IndicTrans2 / NLLB-200, code-mixing)

---
*Pitfalls research for: Healthcare E-Consultation Domain-Aware Sentiment Analysis*
*Researched: 2026-12-01*
