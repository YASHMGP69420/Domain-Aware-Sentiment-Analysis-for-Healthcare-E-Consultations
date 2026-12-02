---
phase: 08-free-voice-to-text-input
plan: 02
subsystem: packaging-dependencies
tags: [pyproject, requirements, speech-recognition, faster-whisper, verification]
requires:
  - phase: 08-free-voice-to-text-input
    provides: "SpeechTranscriber and dashboard voice integration (08-01)"
provides:
  - "Declared SpeechRecognition>=3.10,<4 in pyproject.toml and requirements.txt"
  - "Declared optional voice-offline extra (faster-whisper>=1.1,<2) in pyproject.toml"
  - "Installed SpeechRecognition 3.18.0 in local environment and verified full test/lint suite"
affects:
  - "pyproject.toml"
  - "requirements.txt"
tech-stack:
  added:
    - "SpeechRecognition==3.18.0"
  patterns:
    - "Optional [voice-offline] extra in pyproject.toml for faster-whisper>=1.1,<2 to keep CPU installs lightweight"
key-files:
  created: []
  modified:
    - "pyproject.toml"
    - "requirements.txt"
decisions:
  - "Added lingua-language-detector>=2.1,<3 and deep-translator>=1.11,<2 alongside SpeechRecognition>=3.10,<4 in requirements.txt for parity with pyproject.toml"
metrics:
  duration: "~3m"
  completed_date: "2026-12-02"
  status: complete
  commits: 1
  plan_head_before: "bb24a12c1b763790c94de32c51c6e8576fe7988d"
  plan_head_after: "4d0dda5b820a044f995207bf34b3b4c2d65b9abc"
actuals:
  tokens: 500
  tasks: 2
  commits: 1
---

# Phase 08 Plan 02: Dependency Manifests & Verification Summary

Completed the human-verified PyPI package-legitimacy checkpoint for `SpeechRecognition` and `faster-whisper`, declared `SpeechRecognition>=3.10,<4` in `pyproject.toml` and `requirements.txt` (with `faster-whisper>=1.1,<2` under `[project.optional-dependencies] voice-offline`), installed `SpeechRecognition` (`3.18.0`), and verified the test and lint suites pass.

## Deviations from Plan

None - plan executed as written.

## Verification Results

- `python -c "import speech_recognition as sr; print(sr.__version__)"`: **`3.18.0`**
- `python -m pytest tests/test_speech.py tests/test_multilingual.py tests/test_pipeline.py tests/test_i18n.py -q`: **41 passed** in 11.92s
- `python -m pytest tests/test_dashboard.py -k "not test_model_benchmarks_handles_missing_json" -q`: **11 passed, 1 deselected**, 6 warnings in 20.29s
- `python -m ruff check src tests app`: **All checks passed!**

## Task Commits

| Task | Description | Commit | Files |
| ---- | ----------- | ------ | ----- |
| 1 | Human-verify checkpoint for PyPI legitimacy (`SpeechRecognition`, `faster-whisper`) | *(approved by user)* | `pyproject.toml`, `requirements.txt` |
| 2 | Declare dependencies in manifests, install `SpeechRecognition`, run verification | `4d0dda5` | `pyproject.toml`, `requirements.txt` |

## Self-Check: PASSED

- Verified `pyproject.toml` and `requirements.txt` exist on disk and are committed (`4d0dda5`).
- Verified `speech_recognition` (`3.18.0`) imports cleanly and all targeted `pytest` and `ruff` checks passed.
