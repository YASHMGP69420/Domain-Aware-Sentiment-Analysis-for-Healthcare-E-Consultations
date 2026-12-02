# Phase 8: Free Voice-to-Text Input - Context

**Gathered:** 2026-12-02
**Status:** Ready for planning

<domain>
## Phase Boundary

Add free, zero-API-key voice-to-text input to the Streamlit clinical dashboard so users can speak their symptoms or feedback in English, Hindi, or Odia and seamlessly feed the transcribed text into the existing analysis and guided-chat flows.

</domain>

<decisions>
## Implementation Decisions

### Roadmap Placement
- **Separate Phase 8 (`Free Voice-to-Text Input`):** Keep Phase 7 focused on the Guided Symptom Chat and implement voice-to-text cleanly as Phase 8.

### Free Speech-to-Text Engine
- **Streamlit `st.audio_input` + free `SpeechRecognition` (Google Web Speech) with optional offline `faster-whisper` fallback:** Zero paid API keys required; lightweight by default and supports English (`en-IN` / `en-US`), Hindi (`hi-IN`), and Odia (`or-IN`) audio, with `faster-whisper` available when running offline.
- **Language hint alignment:** Default spoken language hint to the selected dashboard UI language (`en`, `hi`, `or`) or allow switching spoken language cleanly.

### User Flow & Reviewability
- **Mic recorder fills the editable text box:** Recording with `st.audio_input` transcribes directly into the editable consultation text area (or chat input draft) so the user can review and correct any speech-recognition errors before clicking Analyze / Send.

### Dashboard Scope & Localization
- **Both Message Analyzer & Guided Symptom Chat:** Provide voice recording wherever users enter symptoms/feedback, with all voice UI labels, status messages, and errors fully localized in `app/i18n.py` for English, Hindi, and Odia.

</decisions>

<specifics>
## Specific Ideas

- Graceful handling when microphone/audio is empty, unintelligible, or offline without `faster-whisper` installed (clear plain-English / localized user-friendly message).

</specifics>

<canonical_refs>
## Canonical References

- `.planning/PROJECT.md` — Offline/CPU demoability, EN/HI/OR multilingual support, zero paid API dependencies.
- `app/dashboard.py` — Streamlit `Message Analyzer` (and Phase 7 `Guided Symptom Chat`) input flows.
- `app/i18n.py` — EN/HI/OR UI localization catalog.

</canonical_refs>
