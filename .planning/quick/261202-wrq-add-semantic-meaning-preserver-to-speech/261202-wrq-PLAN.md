---
phase: quick
plan: 261202-wrq
type: execute
wave: 1
depends_on: []
files_modified:
  - src/healthcare_sentiment/multilingual/speech.py
  - tests/test_speech.py
autonomous: true
requirements:
  - QUICK-261202-WRQ
must_haves:
  truths:
    - "SpeechTranscriber requests n-best alternatives via recognize_google(..., show_all=True) and handles both dict (with alternative list) and str responses"
    - "Candidate transcripts are ranked by clinical/semantic domain fit combined with ASR confidence so the best-fitting clinical sentence is selected"
    - "Safe contextual homophone repair fixes common clinical ASR errors (e.g., 'have favor' -> 'have fever', 'just pain' -> 'chest pain', 'head egg' -> 'headache') without corrupting unrelated text"
  artifacts:
    - path: "src/healthcare_sentiment/multilingual/speech.py"
      provides: "Semantic meaning preserver (candidate ranking + contextual homophone repair) integrated into SpeechTranscriber._transcribe_google"
    - path: "tests/test_speech.py"
      provides: "Unit tests for n-best clinical ranking, backward-compatible str handling, and contextual homophone repair"
  key_links:
    - from: "src/healthcare_sentiment/multilingual/speech.py"
      to: "src/healthcare_sentiment/urgency/detector.py"
      via: "Clinical symptom/red-flag vocabulary alignment for domain-fit scoring"
---

<objective>
Add a semantic meaning preserver to `SpeechTranscriber` so Google Web Speech n-best alternatives are ranked by clinical/semantic domain fit + confidence and repaired for common clinical ASR homophones.

Purpose: Prevent ASR homophone errors (e.g., "have favor", "just pain", "head egg") or suboptimal top-1 hypotheses from degrading downstream clinical urgency detection and sentiment analysis.
Output: Updated `src/healthcare_sentiment/multilingual/speech.py` and `tests/test_speech.py`.
</objective>

<context>
@src/healthcare_sentiment/multilingual/speech.py
@src/healthcare_sentiment/urgency/detector.py
@tests/test_speech.py
</context>

<tasks>

<task type="auto" tdd="true">
  <name>Task 1: Add semantic meaning preserver (n-best clinical ranking + contextual homophone repair) to SpeechTranscriber</name>
  <files>src/healthcare_sentiment/multilingual/speech.py</files>
  <behavior>
    - `_transcribe_google` calls `recognizer.recognize_google(audio, language=locale, show_all=True)` and gracefully falls back to `recognizer.recognize_google(audio, language=locale)` if a mock/recognizer raises `TypeError` for `show_all`.
    - Handles both `dict` responses (`{"alternative": [{"transcript": ..., "confidence": ...}, ...]}`) and `str` responses.
    - Applies safe contextual homophone repair (case-preserving/clean) for common clinical ASR confusions such as `"have favor"` -> `"have fever"`, `"just pain"` -> `"chest pain"`, `"head egg"` -> `"headache"`, `"soar throat"` -> `"sore throat"`, `"shortness of bread"` -> `"shortness of breath"`, using word-boundary/context-aware patterns.
    - Ranks repaired candidates by combining ASR confidence (defaulting sensibly when absent) with clinical/semantic domain-fit score (e.g., matching clinical symptom/urgency terms) so the best-fitting clinical transcript is chosen.
  </behavior>
  <action>
    In `src/healthcare_sentiment/multilingual/speech.py`:
    1. Add a compiled contextual homophone repair table (`_CLINICAL_HOMOPHONE_REPAIRS`) with word-boundary regexes and replacements (including `"have favor"` -> `"have fever"`, `"just pain"` -> `"chest pain"`, `"head egg"` -> `"headache"`, `"soar throat"` -> `"sore throat"`, `"shortness of bread"` -> `"shortness of breath"`).
    2. Add a clinical domain-fit scoring helper (`_score_clinical_fit(text: str) -> float`) that scores candidates using clinical symptom/urgency terms (aligned with `UrgencyDetector` / clinical vocabulary) and add a candidate selection helper (`_select_best_transcript(raw_result: Any) -> str`) that:
       - Extracts `(transcript, confidence)` pairs from `dict["alternative"]` (or wraps a `str` as a single candidate).
       - Applies `_repair_clinical_homophones` to each candidate.
       - Scores each candidate using ASR confidence + clinical domain-fit bonus and returns the highest-scoring non-empty transcript.
    3. Update `_transcribe_google` to call `recognizer.recognize_google(audio, language=locale, show_all=True)` (with `TypeError` fallback to `recognizer.recognize_google(audio, language=locale)` for backward-compatible mocks) and pass the result through `_select_best_transcript`.
  </action>
  <verify>
    <automated>pytest tests/test_speech.py -v</automated>
  </verify>
  <done>`SpeechTranscriber._transcribe_google` supports `show_all=True` n-best dicts and `str` mocks, ranks candidates by clinical fit + confidence, and repairs contextual clinical homophones.</done>
</task>

<task type="auto">
  <name>Task 2: Add unit tests for n-best clinical ranking and contextual homophone repair</name>
  <files>tests/test_speech.py</files>
  <action>
    In `tests/test_speech.py`:
    1. Update `_install_fake_speech_recognition` so `Recognizer.recognize_google` accepts `show_all: bool = False` and can return either a `str` or a `dict` (`{"alternative": [...]}`).
    2. Add tests verifying:
       - When `recognize_google(..., show_all=True)` returns multiple alternatives, the candidate with better clinical/semantic domain fit is selected over a slightly higher-confidence non-clinical alternative.
       - Contextual homophone repair converts `"I have favor and just pain"` -> `"I have fever and chest pain"` and `"severe head egg"` -> `"severe headache"`.
       - Unrelated non-clinical phrases (e.g., `"I have a favor to ask"`) are not corrupted.
       - Backward-compatible `str` return from `recognize_google` continues to work.
  </action>
  <verify>
    <automated>pytest tests/test_speech.py -v</automated>
  </verify>
  <done>All existing and new tests in `tests/test_speech.py` pass.</done>
</task>

</tasks>

<verification>
Run `pytest tests/test_speech.py -v` from the repo root and confirm all tests pass.
</verification>

<success_criteria>
- `SpeechTranscriber` uses `recognize_google(..., show_all=True)` with backward-compatible `str` handling.
- N-best candidates are ranked by clinical/semantic domain fit + confidence.
- Safe contextual homophone repair fixes `"have favor"`, `"just pain"`, and `"head egg"` without corrupting unrelated phrases.
- `pytest tests/test_speech.py -v` passes with 0 failures.
</success_criteria>

<output>
After completion, create `.planning/quick/261202-wrq-add-semantic-meaning-preserver-to-speech/261202-wrq-SUMMARY.md`.
</output>
