# Phase 8: Free Voice-to-Text Input - Research

**Researched:** 2026-12-02
**Domain:** Streamlit `st.audio_input` + Free Speech-to-Text (`SpeechRecognition` / `faster-whisper`) + EN/HI/OR Localization
**Confidence:** HIGH

## Summary

Phase 8 adds zero-API-key voice-to-text input to the Streamlit clinical dashboard (`app/dashboard.py`) so clinicians and patients can record symptoms or feedback in English, Hindi, or Odia and populate the editable consultation text area before running sentiment/urgency/SHAP analysis. In this environment, Python `3.14.6` and Streamlit `1.68.0` are installed (`st.audio_input` is available natively, defaulting to `sample_rate=16000` and returning an `UploadedFile` `BytesIO` subclass of `audio/wav` bytes). Neither `SpeechRecognition` nor `faster-whisper` is currently installed, though `pip install --dry-run` confirms prebuilt wheels are available on PyPI for Python `3.14.6` on Windows (`SpeechRecognition 3.18.0` and `faster-whisper 1.2.1` with `ctranslate2 4.9.1`).

Because Phase 7 (`Guided Symptom Chat`) has not been implemented in `app/dashboard.py` yet (the dashboard currently has 3 tabs: `tab_live`, `tab_samples`, `tab_benchmarks`), the cleanest architecture is a two-layer design: (1) a pure-Python transcription module `src/healthcare_sentiment/multilingual/speech.py` (no Streamlit dependency) implementing tiered `SpeechRecognition` (`recognize_google` with `en-IN` / `hi-IN` / `or-IN`) → optional offline `faster-whisper` fallback, and (2) a reusable Streamlit voice-recorder helper `_render_voice_recorder(target_state_key=..., key_prefix=..., lang=...)` wired into `Message Analyzer` (`target_state_key="consultation_text"`) now and immediately reusable by Phase 7's chat input draft later.

**Primary recommendation:** Build `src/healthcare_sentiment/multilingual/speech.py` with `SpeechRecognition` (`recognize_google`) as the primary zero-key engine and optional `faster-whisper` CPU fallback, and wire it into `app/dashboard.py` via an `on_change` / SHA-256 audio-hash guard that writes transcripts to `st.session_state["consultation_text"]` before `st.text_area` instantiates so manual edits are never clobbered.

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- **Separate Phase 8 (`Free Voice-to-Text Input`):** Keep Phase 7 focused on the Guided Symptom Chat and implement voice-to-text cleanly as Phase 8.
- **Streamlit `st.audio_input` + free `SpeechRecognition` (Google Web Speech) with optional offline `faster-whisper` fallback:** Zero paid API keys required; lightweight by default and supports English (`en-IN` / `en-US`), Hindi (`hi-IN`), and Odia (`or-IN`) audio, with `faster-whisper` available when running offline.
- **Language hint alignment:** Default spoken language hint to the selected dashboard UI language (`en`, `hi`, `or`) or allow switching spoken language cleanly.
- **Mic recorder fills the editable text box:** Recording with `st.audio_input` transcribes directly into the editable consultation text area (or chat input draft) so the user can review and correct any speech-recognition errors before clicking Analyze / Send.
- **Both Message Analyzer & Guided Symptom Chat:** Provide voice recording wherever users enter symptoms/feedback, with all voice UI labels, status messages, and errors fully localized in `app/i18n.py` for English, Hindi, and Odia.

### the agent's Discretion
*(None specified in 08-CONTEXT.md beyond implementation details of the locked decisions.)*

### Deferred Ideas (OUT OF SCOPE)
*(None specified in 08-CONTEXT.md.)*
</user_constraints>

## Project Constraints (from GEMINI.md)

- **Tech Stack**: Python 3.12+, PyTorch, HuggingFace Transformers, SHAP, Scikit-learn, Streamlit/Gradio — must run on local CPU/GPU as well as Google Colab.
- **Offline/CPU Demoability**: Must include graceful CPU/offline fallback so the dashboard works without paid API keys, Kaggle credentials, or GPU.
- **Streamlit Best Practices** (from bundled Streamlit `1.68.0` skill):
  - Never use `use_container_width`; use `width="stretch"` or `width="content"`.
  - Real labels on input widgets (use `label_visibility="collapsed"` if hidden, never empty `""`).
  - Do not assign to read-only widget keys (`st.audio_input` key is read-only in `st.session_state`) or mutate `st.session_state[widget_key]` after that widget has been instantiated in the same run (`StreamlitWidgetAlreadyInstantiatedError`).
  - In `AppTest`, patch helper modules imported by the app script (`healthcare_sentiment.multilingual.speech`), not `app.dashboard` directly.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Microphone capture & WAV upload | Browser / Client (`st.audio_input`) | Frontend Server (Streamlit `UploadedFile`) | Browser MediaRecorder captures 16 kHz WAV and streams bytes to Streamlit server. |
| Audio decoding & STT dispatch | API / Backend (`src/healthcare_sentiment/multilingual/speech.py`) | — | Pure Python module keeps `SpeechRecognition` / `faster-whisper` testable without Streamlit. |
| Session-state draft population | Frontend Server (`app/dashboard.py`) | — | `on_change` callback / pre-widget hash guard updates `st.session_state["consultation_text"]` safely. |
| EN/HI/OR voice UI localization | Frontend Server (`app/i18n.py`) | — | Reuses existing offline `TRANSLATIONS` catalog and parity tests. |

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `streamlit` | `1.68.0` (installed; `pyproject.toml`: `>=1.60,<2`) | Native `st.audio_input` microphone recorder & `AppTest` `AudioInput.upload` | Built-in 16 kHz WAV recorder; zero custom JS/HTML needed `[VERIFIED: python -c / streamlit docs st.audio_input]`. |
| `SpeechRecognition` | `3.18.0` (`>=3.10,<4`) `[WARNING: flagged as suspicious — verify before using.]` | Free Google Web Speech API (`recognize_google`) wrapper for `en-IN`/`en-US`/`hi-IN`/`or-IN` | Zero API key required; accepts in-memory `io.BytesIO` WAV via `sr.AudioFile` `[CITED: github.com/Uberi/speech_recognition]`. |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| `faster-whisper` | `1.2.1` (`>=1.0,<2`) `[WARNING: flagged as suspicious — verify before using.]` | Optional offline CPU speech-to-text fallback (`WhisperModel(..., device="cpu", compute_type="int8")`) | Install as optional extra (`[project.optional-dependencies] voice-offline`) for air-gapped/offline CPU environments `[CITED: github.com/SYSTRAN/faster-whisper]`. |
| `wave` (stdlib) | Python `3.14.6` stdlib | Synthetic WAV generation in unit & `AppTest` suites | Zero external dependency for creating valid 16 kHz PCM WAV bytes in `io.BytesIO` `[VERIFIED: python -c]`. |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| `SpeechRecognition` (`recognize_google`) + optional `faster-whisper` | Always bundling `faster-whisper` in core dependencies | `faster-whisper` pulls `ctranslate2`, `onnxruntime`, `av`, and downloads Whisper model weights (~150 MB–1.5 GB), which bloats lightweight installs; keeping it optional preserves fast CPU setup. |
| `st.audio_input` | Third-party `streamlit-mic-recorder` | Unnecessary third-party component; native `st.audio_input` is built into Streamlit `1.68.0` and supported by `AppTest`. |

**Installation:**
```bash
pip install "SpeechRecognition>=3.10,<4"
# Optional offline CPU fallback:
pip install "faster-whisper>=1.0,<2"
```

**Version verification:**
- `pip index versions SpeechRecognition` → `SpeechRecognition (3.18.0)` (`[VERIFIED: pip index versions]`)
- `pip index versions faster-whisper` → `faster-whisper (1.2.1)` (`[VERIFIED: pip index versions]`)
- `pip install --dry-run SpeechRecognition faster-whisper` on Python `3.14.6` (`win_amd64`) → resolved `speechrecognition-3.18.0-py3-none-any.whl`, `standard-aifc-3.13.0`, `standard-chunk-3.13.0`, `audioop-lts-0.2.2-cp313-abi3-win_amd64.whl`, `faster_whisper-1.2.1-py3-none-any.whl`, `ctranslate2-4.9.1-cp314-cp314-win_amd64.whl`, `onnxruntime-1.32.0-cp314-cp314-win_amd64.whl`, `av-19.0.2-cp312-abi3-win_amd64.whl` (`[VERIFIED: pip install --dry-run]`).

## Package Legitimacy Audit

> Checked via `gsd-tools.cjs query package-legitimacy check --ecosystem pypi SpeechRecognition faster-whisper`.

| Package | Registry | Age | Downloads | Source Repo | Verdict | Disposition |
|---------|----------|-----|-----------|-------------|---------|-------------|
| `SpeechRecognition` | PyPI | Latest release `2026-11-29` (`too-new`) | `unknown-downloads` | `https://github.com/Uberi/speech_recognition#readme` | `[SUS]` | Flagged — planner must add `checkpoint:human-verify` before install |
| `faster-whisper` | PyPI | Latest release `2025-10-31` | `unknown-downloads` | `https://github.com/SYSTRAN/faster-whisper` | `[SUS]` | Flagged — planner must add `checkpoint:human-verify` before install (optional extra) |

**Packages removed due to [SLOP] verdict:** none
**Packages flagged as suspicious [SUS]:** `SpeechRecognition` [WARNING: flagged as suspicious — verify before using.], `faster-whisper` [WARNING: flagged as suspicious — verify before using.] — both point to their canonical upstream GitHub repositories (`Uberi/speech_recognition` and `SYSTRAN/faster-whisper`), and the PyPI `SUS` signal stems from `unknown-downloads` / recent `2026-11-29` release date. Planner must gate installation behind a `checkpoint:human-verify` task.

## Architecture Patterns

### System Architecture Diagram
```
[Browser Mic] --> st.audio_input (16 kHz audio/wav UploadedFile)
                        |
                        v (on_change / SHA-256 hash guard)
             [speech.py: transcribe_audio()]
               |-- empty/silent bytes? --> SpeechResult(status="empty")
               |-- SpeechRecognition installed & online?
               |     |-- recognize_google(audio, language="en-IN"|"hi-IN"|"or-IN")
               |     |     |-- success --> populate st.session_state["consultation_text"]
               |     |     |-- UnknownValueError --> SpeechResult(status="unintelligible")
               |     |     |-- RequestError (offline) --+
               |     v                                  |
               +-- faster-whisper installed? <----------+
                     |-- yes --> WhisperModel.transcribe(BytesIO, language="en"|"hi"|"or")
                     |-- no  --> SpeechResult(status="unavailable") --> friendly localized warning
                        |
                        v
             st.text_area(..., key="consultation_text")  <-- clinician/patient edits before Analyze
```

### Recommended Project Structure
```
src/healthcare_sentiment/multilingual/
├── __init__.py       # Re-export SpeechTranscriber, TranscriptionResult, transcribe_audio
├── detect.py         # Existing EN/HI/OR language detector
├── translate.py      # Existing tiered translator
└── speech.py         # NEW: Pure-Python STT (SpeechRecognition + optional faster-whisper)
app/
├── dashboard.py      # Wire _render_voice_recorder() into _render_live_analyzer()
└── i18n.py           # Add EN/HI/OR voice UI labels, status, and error messages
tests/
├── test_speech.py    # NEW: Pure pytest unit tests with synthetic wave BytesIO & mocked STT
└── test_dashboard.py # Add AppTest tests using at.audio_input(...).upload("test.wav", ...)
```

### Pattern 1: Pre-Widget `on_change` / Hash-Guarded State Sync
**What:** In `app/dashboard.py:311-316`, the editable message box uses `key="consultation_text"`:
```python
    st.text_area(
        t("message_input_label", lang),
        key="consultation_text",
        height=140,
        placeholder=t("message_input_placeholder", lang),
    )
```
In `app/dashboard.py:601`, `main()` initializes `st.session_state.setdefault("consultation_text", "")`.
Because Streamlit raises `StreamlitWidgetAlreadyInstantiatedError` if you assign `st.session_state["consultation_text"]` *after* `st.text_area(..., key="consultation_text")` is called on the same run (`[CITED: streamlit references/session-state.md:204]`), and because `st.audio_input`'s own `key` is read-only (`[CITED: streamlit references/session-state.md:233]`), place the voice recorder *above* `st.text_area` (or handle transcription in `on_change`) and guard with a SHA-256 digest of the uploaded audio bytes (`st.session_state[f"{key_prefix}_last_hash"]`).

**Why:**
1. When a new recording arrives, its SHA-256 differs from `last_hash` → transcribe once, write transcript to `st.session_state[target_state_key]` *before* `st.text_area` renders, and save `last_hash`.
2. When the user edits the text area, clicks `Analyze`, or switches UI language, the audio widget still holds the same bytes, so `sha256 == last_hash` → skips re-transcription and **never clobbers manual edits**.
3. When the user clears the audio widget (`audio_file is None`), reset `last_hash = None` without clearing `consultation_text`.

### Pattern 2: Phase 7 (`Guided Symptom Chat`) Reusability
Phase 7 is not yet in `app/dashboard.py` (which currently defines 3 tabs at lines 635–641: `tab_live`, `tab_samples`, `tab_benchmarks`). By parameterizing `_render_voice_recorder(target_state_key: str, key_prefix: str, lang: str = "en")`, Phase 8 integrates into `Message Analyzer` with `target_state_key="consultation_text", key_prefix="live_voice"`, and Phase 7 can later call `_render_voice_recorder(target_state_key="chat_draft", key_prefix="chat_voice", lang=lang)` with zero duplication.

### Pattern 3: Language Hint Alignment
Default the spoken language selector (`"en"`, `"hi"`, `"or"`) to the active dashboard UI language `lang` (falling back cleanly if `ui_language` changes), while allowing the user to switch spoken language independently (e.g., UI in English, patient speaking Hindi). Map codes inside `speech.py`:
- `"en"` → Google Web Speech `"en-IN"` (configurable `"en-US"`), Whisper `"en"`
- `"hi"` → Google Web Speech `"hi-IN"`, Whisper `"hi"`
- `"or"` → Google Web Speech `"or-IN"`, Whisper `"or"`

### Anti-Patterns to Avoid
- **Assigning to `st.session_state["consultation_text"]` after `st.text_area(..., key="consultation_text")`:** Raises `StreamlitWidgetAlreadyInstantiatedError` on the rerun.
- **Assigning to `st.audio_input`'s own session-state key:** Raises `StreamlitValueAssignmentNotAllowedError` because media/file input keys are read-only.
- **Re-transcribing on every rerun without a byte-hash guard:** Loops network calls to Google Web Speech on every button click and overwrites user edits in the text area.
- **Patching `app.dashboard` in `AppTest`:** `AppTest.from_file` executes `dashboard.py` from source, bypassing monkeypatches on `app.dashboard`; patch `healthcare_sentiment.multilingual.speech` instead (`[CITED: streamlit references/testing.md:351]`).

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Browser microphone capture & WAV encoding | Custom HTML/JS `MediaRecorder` component | `st.audio_input(..., sample_rate=16000)` | Native Streamlit widget handles permissions, 16 kHz resampling, WAV headers, and `AppTest` support. |
| WAV container parsing for STT | Manual RIFF header byte-slicing | `sr.AudioFile(io.BytesIO(wav_bytes))` / `WhisperModel.transcribe(io.BytesIO(wav_bytes))` | Both libraries natively accept `BytesIO` WAV streams. |
| Language-specific UI strings | Inline `if lang == "hi": ...` in `dashboard.py` | `app/i18n.py` `TRANSLATIONS` + `t()` | Enforced by `tests/test_i18n.py` key & placeholder parity tests. |

## Common Pitfalls

### Pitfall 1: `st.audio_input` `UploadedFile` Stream Position
**What goes wrong:** Reading `audio_file.read()` or passing `audio_file` to multiple backends leaves the `BytesIO` cursor at EOF, causing the fallback engine (`faster-whisper`) to receive 0 bytes.
**How to avoid:** Read `wav_bytes = audio_file.getvalue()` once and pass fresh `io.BytesIO(wav_bytes)` wrappers to `SpeechRecognition` and `faster-whisper`.

### Pitfall 2: Offline / Unintelligible / Empty Audio Crashes
**What goes wrong:** `sr.UnknownValueError`, `sr.RequestError` (no internet), missing `SpeechRecognition` / `faster-whisper` packages, or empty/too-short WAV buffers raise unhandled exceptions in Streamlit.
**How to avoid:** Return a structured `@dataclass(frozen=True) class TranscriptionResult` with `status: Literal["ok", "empty", "unintelligible", "offline_unavailable", "error"]`, `text: str`, `backend: str`, `language: LanguageCode`, and `error_detail: str | None = None`, and map each non-`"ok"` status to a localized `st.warning` / `st.info` message in `app/i18n.py`.

### Pitfall 3: `faster-whisper` Model Re-loading on Every Transcription
**What goes wrong:** Instantiating `WhisperModel("small", device="cpu", compute_type="int8")` inside `transcribe_audio()` reloads weights on every call.
**How to avoid:** Cache the `WhisperModel` instance lazily inside `SpeechTranscriber` (or via `@st.cache_resource` in `dashboard.py`).

### Pitfall 4: Existing `test_dashboard.py` Monkeypatch Pattern
**What goes wrong:** In `tests/test_dashboard.py:136`, `monkeypatch.setattr(dashboard_module, ...)` does not affect `AppTest.from_file(DASHBOARD_PATH)` because `AppTest` executes the script file directly.
**How to avoid:** Keep all STT logic in `healthcare_sentiment.multilingual.speech` and patch `healthcare_sentiment.multilingual.speech.transcribe_audio` (or `SpeechTranscriber.transcribe`) in `AppTest` tests.

## Code Examples

### Pure-Python Tiered Transcription (`speech.py`)
```python
# Pattern verified against SpeechRecognition sr.AudioFile(BytesIO) & faster-whisper WhisperModel.transcribe(BytesIO)
import io
from dataclasses import dataclass
from typing import Literal

SPEECH_GOOGLE_LANG_MAP = {"en": "en-IN", "hi": "hi-IN", "or": "or-IN"}
SPEECH_WHISPER_LANG_MAP = {"en": "en", "hi": "hi", "or": "or"}

@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: Literal["en", "hi", "or"]
    backend: Literal["google", "faster-whisper", "none"]
    status: Literal["ok", "empty", "unintelligible", "offline_unavailable", "error"]
    error_detail: str | None = None
```

### Synthetic WAV Bytes for Unit & `AppTest` Suites
```python
import io
import struct
import wave

def make_synthetic_wav_bytes(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))
    return buf.getvalue()
```

### `AppTest` Audio Upload Simulation
```python
# Verified from streamlit.testing.v1.element_tree.AudioInput.upload
wav_bytes = make_synthetic_wav_bytes()
at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15).run()
at.audio_input(key="live_voice_audio").upload("recording.wav", wav_bytes).run()
assert at.session_state["consultation_text"] == "Severe chest pain"
```

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| Python | Runtime | ✓ | `3.14.6` | — |
| Streamlit | `st.audio_input`, `AppTest` | ✓ | `1.68.0` | — |
| `wave` (stdlib) | Test WAV synthesis | ✓ | stdlib | — |
| `SpeechRecognition` | Primary free STT (`recognize_google`) | ✗ | `3.18.0` on PyPI | Install via `pip install "SpeechRecognition>=3.10,<4"` |
| `faster-whisper` | Optional offline CPU STT | ✗ | `1.2.1` on PyPI | Graceful localized message when offline without `faster-whisper` |

**Missing dependencies with no fallback:**
- `SpeechRecognition` is not yet installed in the local Python environment and must be added to `pyproject.toml` / `requirements.txt` and installed (after `checkpoint:human-verify` due to `[SUS]` verdict).

**Missing dependencies with fallback:**
- `faster-whisper` is optional; when absent and offline, `speech.py` returns `status="offline_unavailable"` and the dashboard displays a localized user-friendly message.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | `pytest` (run via `python -m pytest` so CWD is on `sys.path`) |
| Config file | `pyproject.toml` (`[tool.pytest.ini_options] testpaths = ["tests"]`) |
| Quick run command | `python -m pytest tests/test_speech.py tests/test_i18n.py tests/test_dashboard.py -q` |
| Full suite command | `python -m pytest -q` |

### Phase Requirements → Test Map
*(Phase 8 requirements are `TBD` in `.planning/ROADMAP.md:129`; mapped to Phase 8 scope behaviors.)*

| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| VOICE-01 | `SpeechTranscriber` decodes WAV bytes via `SpeechRecognition` (`en-IN`/`hi-IN`/`or-IN`) | unit | `python -m pytest tests/test_speech.py -k google -q` | ❌ Wave 0 |
| VOICE-02 | Falls back to `faster-whisper` on `RequestError` or returns `offline_unavailable` | unit | `python -m pytest tests/test_speech.py -k fallback -q` | ❌ Wave 0 |
| VOICE-03 | Handles empty audio and `UnknownValueError` gracefully | unit | `python -m pytest tests/test_speech.py -k error -q` | ❌ Wave 0 |
| VOICE-04 | `st.audio_input` populates `consultation_text` without clobbering manual edits | `AppTest` | `python -m pytest tests/test_dashboard.py -k voice -q` | ❌ Wave 0 |
| VOICE-05 | All voice UI keys localized with placeholder parity in EN/HI/OR | unit | `python -m pytest tests/test_i18n.py -q` | ✅ Existing |

### Sampling Rate
- **Per task commit:** `python -m pytest tests/test_speech.py tests/test_i18n.py -q`
- **Per wave merge:** `python -m pytest tests/test_speech.py tests/test_i18n.py tests/test_dashboard.py -q`
- **Phase gate:** Full suite green before `/gsd-verify-work`

### Wave 0 Gaps
- [ ] `tests/test_speech.py` — unit tests for `SpeechTranscriber` with synthetic WAV bytes and mocked `speech_recognition` / `faster_whisper`
- [ ] `tests/test_dashboard.py` — `AppTest` cases for `at.audio_input(...).upload(...)` and manual-edit preservation

## Security Domain

### Applicable ASVS Categories
| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| V2 Authentication | no | — |
| V3 Session Management | no | Streamlit per-tab `st.session_state` |
| V4 Access Control | no | — |
| V5 Input Validation | yes | Validate non-empty audio bytes, enforce WAV/byte-size bounds before STT |
| V6 Cryptography | no | SHA-256 used only for non-secret audio deduplication |

### Known Threat Patterns for Voice-to-Text
| Pattern | STRIDE | Standard Mitigation |
|---------|--------|---------------------|
| Oversized audio upload DoS | Denial of Service | Rely on Streamlit `server.maxUploadSize` and reject empty/excessive audio buffers cleanly |
| Privacy disclosure on Google Web Speech | Information Disclosure | Document that `recognize_google` sends audio to Google's free web endpoint; provide offline `faster-whisper` option for sensitive/air-gapped use |

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | `SpeechRecognition` (`recognize_google`) accurately transcribes `or-IN` (Odia) in production | Summary / Standard Stack | Odia accuracy depends on Google Web Speech backend; mitigated by editable text box review before Analyze |
| A2 | `faster-whisper` `"small"` or `"base"` CPU int8 latency is acceptable for short e-consultations | Architecture Patterns | Longer clips on CPU may take several seconds; mitigated by keeping `faster-whisper` as optional offline fallback |

## Sources

### Primary (HIGH confidence)
- `streamlit docs st.audio_input` (Streamlit `1.68.0` local CLI docs) — signature, `sample_rate=16000`, `UploadedFile` (`BytesIO`, `audio/wav`).
- `streamlit/.agents/skills/developing-with-streamlit/references/session-state.md` & `testing.md` — `on_change`, read-only media keys, `AppTest` `AudioInput.upload`, module patching rule.
- `pip index versions` & `pip install --dry-run` on Python `3.14.6` (`win_amd64`) — `SpeechRecognition 3.18.0`, `faster-whisper 1.2.1`, `ctranslate2 4.9.1`.
- Codebase reads: `app/dashboard.py`, `app/i18n.py`, `src/healthcare_sentiment/multilingual/detect.py`, `translate.py`, `tests/test_dashboard.py`, `tests/test_i18n.py`.

### Secondary (MEDIUM confidence)
- WebSearch verified: `SpeechRecognition` `sr.AudioFile(io.BytesIO(...))` and `recognize_google(..., language="en-IN"|"hi-IN"|"or-IN")`; `faster-whisper` `WhisperModel.transcribe(io.BytesIO(...))`.

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — verified PyPI versions and Python 3.14 Windows wheels via `pip install --dry-run`, plus Streamlit `1.68.0` local docs.
- Architecture: HIGH — verified exact `st.session_state["consultation_text"]` key and `AppTest` patching semantics in repo and Streamlit references.
- Pitfalls: HIGH — verified `StreamlitWidgetAlreadyInstantiatedError` and `AppTest.from_file` module isolation directly.

**Research date:** 2026-12-02
**Valid until:** 2027-01-01
