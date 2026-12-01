---
phase: "2"
slug: "biobert-sentiment-evaluation"
status: draft
nyquist_compliant: false
wave_0_complete: false
created: "2026-12-01"
---

# Phase 2 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | `pytest` (`9.2.0`) |
| **Config file** | `pyproject.toml` (`[tool.pytest.ini_options]`, `testpaths = ["tests"]`) |
| **Quick run command** | `python -m pytest tests/ -q` |
| **Full suite command** | `python -m pytest tests/ -v --tb=short` |
| **Estimated runtime** | ~5 seconds (offline tiny `BertConfig` dummy model) |

---

## Sampling Rate

- **After every task commit:** Run `python -m pytest tests/ -q`
- **After every plan wave:** Run `python -m pytest tests/ -v --tb=short && python -m ruff check src tests scripts`
- **Before `/gsd-verify-work`:** Full suite green + `--fast-dev` smoke test passes
- **Max feedback latency:** 10 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 2-01-01 | 01 | 1 | SENT-01 | — | Explicit `do_lower_case=False`, `dtype=torch.float32`, `adamw_torch` | unit | `python -m pytest tests/test_models.py -x` | ❌ W0 | ⬜ pending |
| 2-01-02 | 01 | 1 | SENT-02 | — | Macro-F1, per-class/macro ROC-AUC, CM plots | unit | `python -m pytest tests/test_evaluator.py -x` | ❌ W0 | ⬜ pending |
| 2-02-01 | 02 | 2 | SENT-03 | — | Checkpoint inference (`SentimentPredictor` + `scripts/predict.py`) | unit+int | `python -m pytest tests/test_predictor.py -x` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `pyproject.toml` & `requirements.txt` updated with `torch`, `transformers`, `accelerate`, `matplotlib`, `seaborn`
- [ ] `tests/test_models.py`, `tests/test_evaluator.py`, `tests/test_predictor.py` using tiny `BertConfig` dummy model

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
