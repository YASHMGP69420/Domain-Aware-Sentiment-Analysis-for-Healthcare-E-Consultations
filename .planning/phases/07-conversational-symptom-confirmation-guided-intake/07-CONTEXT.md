# Phase 7: Conversational Symptom Confirmation & Guided Intake - Context

**Gathered:** 2026-12-02
**Status:** Ready for planning

<domain>
## Phase Boundary

Extend the Streamlit clinical dashboard with a guided, multi-turn symptom-confirmation chatbot that aligns with the core project intentions in `PROJECT.md`: offline/CPU demoability, English/Hindi/Odia support, independent clinical urgency triage, BioBERT sentiment classification, and token-level SHAP explainability.

</domain>

<decisions>
## Implementation Decisions

### Chat Engine & Offline Fidelity
- **100% offline rule-based clinical intake tree:** Use deterministic, symptom-aware follow-up rules (covering duration, severity, associated red-flag symptoms, and medication/treatment context) with zero external API keys or extra LLM weights so the chatbot runs reliably offline on CPU and Google Colab.
- **Multilingual compatibility:** Route user chat messages through the existing `LanguageDetector` and `ClinicalTranslator` (EN/HI/OR) so non-English users can also use the guided intake and receive translated/clear responses.

### Dashboard Layout & Copy
- **Dedicated "Guided Symptom Chat" tab:** Add a new `"Guided Symptom Chat"` tab alongside the existing `"Message Analyzer"` tab in `app/dashboard.py` (preserving single-text paste analysis while offering interactive chat).
- **Third-party friendly copy:** Keep the plain-English writing style with technical terms in brackets (e.g., `Needs Routine Attention (Non-Critical Triage)`, `Message Tone (Predicted Sentiment)`, `Why This Result Was Given (Token-Level SHAP Explanation)`), plus a clear disclaimer that the tool is an informational triage/sentiment assistant and not a medical diagnosis.

### Conversation Depth & Analysis Integration
- **2–3 targeted follow-up turns + confirmation summary:** When a user enters a brief or symptom-bearing message (e.g., `"I have fever"`), ask 2–3 focused clarifying questions:
  1. Duration & progression (how long / getting better or worse)
  2. Severity & red-flag check (e.g., chest pain, shortness of breath, high fever, severe dizziness)
  3. Medication / treatment context (optional: whether they took medicine or are reporting side effects)
- **Confirm & Analyze:** Present a concise confirmed symptom summary to the user, then run the full `ClinicalInferencePipeline` (`UrgencyDetector` + `BioBERT` + symptom-aware calibration) and `SentimentExplainer` (simplified SHAP takeaway, inline word highlights, top-words bar chart, and collapsed raw SHAP plot) on the enriched consultation text.

</decisions>

<specifics>
## Specific Ideas

- Quick-reply chips/buttons or easy text input in `st.chat_message` / `st.chat_input` so third-party users can answer follow-ups effortlessly.
- Ability to reset/start a new consultation chat at any time.

</specifics>

<canonical_refs>
## Canonical References

- `.planning/PROJECT.md` — Core value, offline/CPU constraint, BioBERT + SHAP + Urgency + EN/HI/OR architecture.
- `src/healthcare_sentiment/pipeline.py` — Unified `ClinicalInferencePipeline` and symptom sentiment calibration.
- `src/healthcare_sentiment/urgency/detector.py` — `UrgencyDetector` clinical lexicon, negation/temporal guards.
- `app/dashboard.py` — Existing Streamlit tabs and simplified SHAP rendering.

</canonical_refs>
