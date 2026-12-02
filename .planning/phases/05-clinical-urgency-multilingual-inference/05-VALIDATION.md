---
phase: "5"
slug: "clinical-urgency-multilingual-inference"
status: draft
nyquist_compliant: false
wave_0_complete: false
created: "2026-12-02"
---

# Phase 5 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | `pytest` (`9.2.0`) |
| **Config file** | `pyproject.toml` (`[tool.pytest.ini_options]`, `testpaths = ["tests"]`) |
| **Quick run command** | `python -m pytest tests/test_urgency.py tests/test_multilingual.py -q` |
| **Full suite command** | `python -m pytest tests/ -v --tb=short` |
| **Estimated runtime** | ~5 seconds (offline glossary/Unicode + mocked NLLB/deep-translator) |

---

## Sampling Rate

- **After every task commit:** Run `python -m pytest tests/ -q`
- **After every plan wave:** Run `python -m pytest tests/ -v --tb=short && python -m ruff check src tests scripts`
- **Before `/gsd-verify-work`:** Full suite green
- **Max feedback latency:** 10 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 5-01-01 | 01 | 1 | URG-01, URG-02 | — | Clause-scoped negation/temporal guards, head+tail >128-token chunking | unit | `python -m pytest tests/test_urgency.py -x` | ❌ W0 | ⬜ pending |
| 5-02-01 | 02 | 1 | LANG-01, LANG-02 | — | Unicode `\u0900-\u097F`/`\u0B00-\u0B7F` + `lingua` + tiered translation | unit | `python -m pytest tests/test_multilingual.py -x` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `pyproject.toml` & `requirements.txt` updated with `lingua-language-detector>=2.1,<3` and `deep-translator>=1.11,<2`
- [ ] `tests/test_urgency.py` & `tests/test_multilingual.py`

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
