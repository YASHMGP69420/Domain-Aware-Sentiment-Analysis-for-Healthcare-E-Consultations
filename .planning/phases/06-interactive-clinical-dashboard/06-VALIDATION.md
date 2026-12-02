---
phase: "6"
slug: "interactive-clinical-dashboard"
status: draft
nyquist_compliant: false
wave_0_complete: false
created: "2026-12-02"
---

# Phase 6 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | `pytest` (`9.2.0`) + `streamlit.testing.v1.AppTest` |
| **Config file** | `pyproject.toml` (`[tool.pytest.ini_options]`, `testpaths = ["tests"]`) |
| **Quick run command** | `python -m pytest tests/test_dashboard.py -q` |
| **Full suite command** | `python -m pytest tests/ -v --tb=short` |
| **Estimated runtime** | ~5 seconds (mocked pipeline/explainer in `AppTest`) |

---

## Sampling Rate

- **After every task commit:** Run `python -m pytest tests/ -q`
- **After every plan wave:** Run `python -m pytest tests/ -v --tb=short && python -m ruff check src tests scripts app`
- **Before `/gsd-verify-work`:** Full suite green
- **Max feedback latency:** 10 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 6-01-01 | 01 | 1 | UI-01, UI-02 | — | Live EN/HI/OR analyzer, urgency alert, SHAP HTML, sample explorer, benchmark tab | unit+int | `python -m pytest tests/test_dashboard.py -x` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `pyproject.toml` & `requirements.txt` updated with `streamlit>=1.60,<2`
- [ ] `tests/test_dashboard.py` using `streamlit.testing.v1.AppTest`

---

## Manual-Only Verifications

All phase behaviors have automated verification via `AppTest`, plus optional `streamlit run app/dashboard.py` visual check.

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 10s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
