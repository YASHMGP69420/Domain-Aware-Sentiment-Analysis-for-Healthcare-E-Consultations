---
phase: "1"
slug: "foundation-reproducible-data-pipeline"
status: draft
nyquist_compliant: false
wave_0_complete: false
created: "2026-12-01"
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | `pytest` (`9.2.0`) |
| **Config file** | `pyproject.toml` (`[tool.pytest.ini_options]`, `testpaths = ["tests"]`) — Wave 0 installs |
| **Quick run command** | `python -m pytest tests/ -q` |
| **Full suite command** | `python -m pytest tests/ -v --tb=short` |
| **Estimated runtime** | ~5 seconds |

---

## Sampling Rate

- **After every task commit:** Run `python -m pytest tests/ -q`
- **After every plan wave:** Run `python -m pytest tests/ -v --tb=short && python -m ruff check src tests scripts`
- **Before `/gsd-verify-work`:** Full suite must be green + `python scripts/prepare_data.py --dataset sample --offline` smoke test passes
- **Max feedback latency:** 10 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 1-01-01 | 01 | 1 | DATA-02 | T-01-01 | `yaml.safe_load()` only; no raw text in logs | unit | `python -m pytest tests/test_config.py -x` | ❌ W0 | ⬜ pending |
| 1-01-02 | 01 | 1 | DATA-01 | T-01-02 | `html.unescape()` for normalization only, never raw HTML | unit | `python -m pytest tests/test_preprocessing.py -x` | ❌ W0 | ⬜ pending |
| 1-02-01 | 02 | 2 | DATA-01 | — | Schema validation on loaded DataFrames | unit | `python -m pytest tests/test_loaders.py -x` | ❌ W0 | ⬜ pending |
| 1-02-02 | 02 | 2 | DATA-02 | — | UTF-8 EN/HI/OR sample dataset validation | unit | `python -m pytest tests/test_sample_dataset.py -x` | ❌ W0 | ⬜ pending |
| 1-02-03 | 02 | 2 | DATA-03 | — | Zero train/val text leakage; `y_train`-only class weights | unit+int | `python -m pytest tests/test_splits.py -x` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `pyproject.toml` — package metadata (`src/healthcare_sentiment`), dependencies, `[tool.pytest.ini_options]`, `[tool.ruff]`
- [ ] `tests/conftest.py` — shared synthetic DataFrames (with HTML entities, duplicates, imbalanced ratings)
- [ ] `tests/test_config.py`, `tests/test_preprocessing.py`, `tests/test_loaders.py`, `tests/test_splits.py`, `tests/test_sample_dataset.py`
- [ ] `python -m pip install -e ".[dev]"` — installs `pytest` and `ruff`

---

## Manual-Only Verifications

All phase behaviors have automated verification.

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 10s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
