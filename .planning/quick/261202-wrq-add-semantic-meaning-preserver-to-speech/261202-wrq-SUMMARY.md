---
phase: quick
plan: 261202-wrq
subsystem: multilingual
tags: [speech, asr, semantic-preserver, homophone-repair, clinical-nlp]
requires: []
provides:
  - "N-best clinical domain-fit ranking in SpeechTranscriber._transcribe_google"
  - "Safe contextual clinical homophone repair (_repair_clinical_homophones)"
affects:
  - src/healthcare_sentiment/multilingual/speech.py
  - tests/test_speech.py
tech-stack:
  added: []
  patterns:
    - "N-best candidate scoring combining ASR confidence with clinical vocabulary fit"
    - "Word-boundary contextual regex repair for common clinical ASR homophones"
key-files:
  created: []
  modified:
    - src/healthcare_sentiment/multilingual/speech.py
    - tests/test_speech.py
decisions:
  - "Request show_all=True on recognize_google with TypeError fallback for backward-compatible mocks"
  - "Combine ASR confidence (default 0.5) with clinical domain-fit bonus (0.25 per matched term, capped at 1.0)"
metrics:
  duration: 2 min
  completed_date: 2026-12-02
status: complete
---

# Quick Task 261202-wrq: Add Semantic Meaning Preserver to SpeechTranscriber Summary

**Added n-best clinical domain-fit candidate ranking and safe contextual homophone repair to `SpeechTranscriber._transcribe_google`.**

## Changes Made

- **`src/healthcare_sentiment/multilingual/speech.py`**:
  - Added `_CLINICAL_HOMOPHONE_REPAIRS` and `_repair_clinical_homophones(text)` for safe, word-boundary contextual repairs (`have favor` -> `have fever`, `just pain` -> `chest pain`, `head egg` -> `headache`, `soar throat` -> `sore throat`, `shortness of bread` -> `shortness of breath`).
  - Added `_CLINICAL_FIT_PATTERNS` and `_score_clinical_fit(text)` aligned with `UrgencyDetector` clinical vocabulary.
  - Added `_select_best_transcript(raw_result)` supporting both `dict` (`{"alternative": [...]}`) and `str` responses.
  - Updated `SpeechTranscriber._transcribe_google` to call `recognizer.recognize_google(audio, language=locale, show_all=True)` with a `TypeError` fallback to `recognizer.recognize_google(audio, language=locale)`.
- **`tests/test_speech.py`**:
  - Updated `_install_fake_speech_recognition` to accept `show_all: bool = False` and return `str | dict`.
  - Added `test_nbest_clinical_ranking_selects_clinical_candidate` and `test_contextual_homophone_repair_and_non_clinical_preservation`.

## Verification

- `python -m pytest tests/test_speech.py -q`: `10 passed in 0.07s`
- `python -m ruff check src/healthcare_sentiment/multilingual/speech.py tests/test_speech.py`: `All checks passed!`

## Deviations from Plan

None - plan executed as written.

## Self-Check: PASSED
