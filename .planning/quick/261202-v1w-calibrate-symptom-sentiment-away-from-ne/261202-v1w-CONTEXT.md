# Quick Task 261202-v1w: calibrate symptom sentiment away from neutral and make UI copy user-friendly with technical terms in brackets - Context

**Gathered:** 2026-12-02
**Status:** Ready for planning

<domain>
## Task Boundary

Calibrate symptom-only sentiment away from `Neutral` (e.g. `"I have fever"`) and rewrite the Streamlit dashboard UI copy so it reads naturally for a third-party non-technical end user, keeping technical terms in brackets.

</domain>

<decisions>
## Implementation Decisions

### Symptom sentiment calibration
- Symptom-aware calibration to `Negative`: When `UrgencyDetector` detects active clinical symptom/urgency cues (`urgency.matched_flags` is non-empty) and the sentiment model predicts `Neutral`, calibrate the reported sentiment label to `Negative` (representing patient concern/symptom distress) while preserving the raw model probabilities and noting the calibration cleanly in the UI/details.

### Audience & UI copy style
- Everyday plain-English tool for non-technical users, with technical terms kept in brackets:
  - `Needs Routine Attention (Non-Critical Triage)`
  - `Urgent Attention Needed (Critical Triage)`
  - `Message Tone (Predicted Sentiment)`
  - `Why This Result Was Given (Token-Level SHAP Explanation)`
  - Similar plain-English phrasing with bracketed technical terms for urgency score, detected language/translation, confidence scores, and SHAP support/oppose legends.

### Dashboard scope
- Simplify the Live Analyzer thoroughly for everyday third-party users, and give the tab names and section headers across Sample Explorer and Model Benchmarks friendlier plain-English titles with technical terms in brackets.

</decisions>

<specifics>
## Specific Ideas

- Ensure `"I have fever"` no longer displays as `Neutral` sentiment and clearly shows routine/non-critical attention rather than appearing critical or indifferent.

</specifics>

<canonical_refs>
## Canonical References

No external specs — requirements fully captured in decisions above

</canonical_refs>
