---
phase: 261202-uur
plan: 01
type: execute
wave: 1
depends_on: []
files_modified:
  - src/healthcare_sentiment/explainability/shap_explainer.py
  - src/healthcare_sentiment/explainability/__init__.py
  - app/dashboard.py
  - tests/test_explainability.py
  - tests/test_dashboard.py
autonomous: true
requirements:
  - QUICK-261202-UUR

must_haves:
  truths:
    - "Live Analyzer displays a plain-English 1-line summary ('Why this was rated <Label>: ...') above the token highlights."
    - "Live Analyzer renders clean color-coded whole-word inline highlights from word_attributions with a concise Supports vs Opposes legend and keeps near-zero/neutral tokens unhighlighted."
    - "Live Analyzer displays a compact horizontal bar chart of the top 6–8 contributing words."
    - "The raw shap.plots.text HTML widget is tucked inside a collapsed st.expander('Advanced: Raw SHAP Plot', expanded=False)."
  artifacts:
    - path: src/healthcare_sentiment/explainability/shap_explainer.py
      provides: "Word-attribution filtering, plain-language summary, and HTML highlight helpers"
      exports:
        - "get_top_word_attributions"
        - "summarize_word_attributions"
        - "render_highlighted_words_html"
    - path: app/dashboard.py
      provides: "Simplified Token-Level SHAP Explanation UI in _render_live_analyzer"
    - path: tests/test_explainability.py
      provides: "Unit tests for summary, top-word filtering, and HTML highlight escaping/filtering"
    - path: tests/test_dashboard.py
      provides: "AppTest coverage for simplified SHAP summary, inline highlights, bar chart, and collapsed raw SHAP expander"
  key_links:
    - from: app/dashboard.py
      to: src/healthcare_sentiment/explainability/shap_explainer.py
      via: "Imports get_top_word_attributions, summarize_word_attributions, render_highlighted_words_html"
      pattern: "summarize_word_attributions|get_top_word_attributions|render_highlighted_words_html"
---

<objective>
Make the token-level SHAP explanation in the Streamlit clinical dashboard simple to view and understand for clinicians and researchers.

Purpose: Replace the raw `shap.plots.text` iframe as the primary view with a plain-English 1-line takeaway, clean noise-filtered whole-word inline highlights with a clear Supports/Opposes legend, and a compact top-words horizontal bar chart, while keeping the raw SHAP plot accessible inside a collapsed expander.
Output: Pure formatting/summarization helpers in `src/healthcare_sentiment/explainability/shap_explainer.py`, updated `_render_live_analyzer` in `app/dashboard.py`, and unit + AppTest coverage in `tests/test_explainability.py` and `tests/test_dashboard.py`.
</objective>

<context>
@.planning/quick/261202-uur-make-the-token-level-shap-explanantion-s/261202-uur-CONTEXT.md
@src/healthcare_sentiment/explainability/shap_explainer.py
@src/healthcare_sentiment/explainability/__init__.py
@app/dashboard.py
@tests/test_explainability.py
@tests/test_dashboard.py
</context>

<tasks>

<task type="auto" tdd="true">
  <name>Task 1: Add plain-language summary, top-word filtering, and inline highlight HTML helpers</name>
  <files>src/healthcare_sentiment/explainability/shap_explainer.py, src/healthcare_sentiment/explainability/__init__.py, tests/test_explainability.py</files>
  <behavior>
    - Test 1: `get_top_word_attributions(word_attributions, max_words=8, min_abs_score=0.01)` excludes punctuation-only tokens and near-zero/neutral tokens below threshold, and returns up to `max_words` items sorted by `abs(score)` descending.
    - Test 2: `summarize_word_attributions(word_attributions, label="Negative")` returns a 1-line plain-English sentence starting with `"Why this was rated Negative:"` naming the strongest supporting (and, when present, opposing) words, or a clean fallback sentence when no single word dominates.
    - Test 3: `render_highlighted_words_html(word_attributions, label="Negative")` escapes HTML special characters in words, includes a concise legend (`Supports Negative` and `Opposes Negative`), highlights meaningful drivers with directional color styling, and leaves near-zero/neutral tokens unhighlighted.
  </behavior>
  <action>
    In `src/healthcare_sentiment/explainability/shap_explainer.py`, import `html` from the standard library and add three pure helper functions:
    1. `_meaningful_threshold(word_attributions: list[dict[str, Any]], min_abs_score: float) -> float`: computes `max(min_abs_score, 0.08 * max_abs)` where `max_abs` is the maximum `abs(score)` across non-punctuation tokens (or `min_abs_score` if empty), so near-zero/neutral tokens stay unhighlighted and only meaningful drivers stand out.
    2. `get_top_word_attributions(word_attributions: list[dict[str, Any]], max_words: int = 8, min_abs_score: float = 0.01) -> list[dict[str, Any]]`: filters out empty/punctuation-only words (`not any(ch.isalnum() for ch in word)`) and items with `abs(score) < threshold`, then returns the top `max_words` items sorted by `abs(score)` descending.
    3. `summarize_word_attributions(word_attributions: list[dict[str, Any]], label: str, top_k: int = 3, min_abs_score: float = 0.01) -> str`: builds a 1-line plain-English takeaway starting with `Why this was rated {label}: ...` citing up to `top_k` top supporting words (`score > 0`) and optionally up to 2 top opposing words (`score < 0`) among meaningful drivers, or `"Why this was rated {label}: no single word dominated; the prediction reflects the overall phrasing."` when none pass the threshold.
    4. `render_highlighted_words_html(word_attributions: list[dict[str, Any]], label: str, min_abs_score: float = 0.01) -> str`: renders a concise legend (`Supports {label}` in teal `#14B8A6` vs `Opposes {label}` in coral `#EF4444`) and inline whole-word spans where every word is escaped via `html.escape(word)`, meaningful positive words get a soft teal background scaled by normalized magnitude, meaningful negative words get a soft coral background scaled by normalized magnitude, tooltips show `score: {score:+.3f}`, and near-zero/neutral words render unhighlighted.

    Re-export `get_top_word_attributions`, `summarize_word_attributions`, and `render_highlighted_words_html` in `src/healthcare_sentiment/explainability/__init__.py`.
    Add unit tests for all three helpers in `tests/test_explainability.py`.
  </action>
  <verify>
    <automated>python -m pytest tests/test_explainability.py -q</automated>
  </verify>
  <done>All unit tests in `tests/test_explainability.py` pass, covering noise filtering, 1-line plain-English summary, and XSS-safe inline word highlight HTML generation.</done>
</task>

<task type="auto" tdd="true">
  <name>Task 2: Render simplified SHAP summary, inline highlights, top-words chart, and collapsed raw expander in dashboard</name>
  <files>app/dashboard.py, tests/test_dashboard.py</files>
  <behavior>
    - Test 1: When `shap_result` contains `word_attributions` and `label`, `_render_live_analyzer` renders the `"Why this was rated <Label>:"` summary sentence, the inline whole-word highlights with `Supports <Label>` / `Opposes <Label>` legend, a compact Matplotlib horizontal bar chart of top 6–8 contributing words (`st.pyplot`), and places the raw `shap.plots.text` widget inside a collapsed `st.expander("Advanced: Raw SHAP Plot", expanded=False)`.
    - Test 2: When `shap_result` only has `html` (empty/missing `word_attributions`), `_render_live_analyzer` still renders without exceptions and shows the collapsed `Advanced: Raw SHAP Plot` expander.
  </behavior>
  <action>
    In `app/dashboard.py`:
    1. Import `matplotlib.pyplot as plt` and import `get_top_word_attributions`, `render_highlighted_words_html`, `summarize_word_attributions` from `healthcare_sentiment.explainability.shap_explainer`.
    2. Add CSS rules to `CUSTOM_CSS` for `.shap-summary-card`, `.shap-highlight-box`, and `.shap-legend` matching the `#1E293B` / `#334155` dark clinical theme.
    3. Add a small helper `_build_top_words_chart(top_words: list[dict[str, Any]], label: str)` that creates a compact dark-themed Matplotlib horizontal bar chart (`figsize=(6.5, max(2.2, 0.4 * len(top_words)))`) of the top 6–8 contributing words (ordered with largest absolute driver at the top via `invert_yaxis()`), coloring positive scores `#14B8A6` (`Supports {label}`) and negative scores `#EF4444` (`Opposes {label}`), with a zero vertical line and clean value labels, returning the `Figure` (caller closes it via `plt.close(fig)` after `st.pyplot(fig)`).
    4. Update the `# SHAP Explainability` section in `_render_live_analyzer`:
       - Determine `word_attrs = shap_result.get("word_attributions") or []` and `pred_label = shap_result.get("label") or sentiment.get("label", "Unknown")`.
       - If `word_attrs` is non-empty:
         - Render the 1-line summary via `st.markdown(f"**{summarize_word_attributions(word_attrs, pred_label)}**")` (or styled summary block).
         - Render the inline word highlights via `st.markdown(render_highlighted_words_html(word_attrs, pred_label), unsafe_allow_html=True)`.
         - Compute `top_words = get_top_word_attributions(word_attrs, max_words=8)` and, if non-empty, render `_build_top_words_chart(top_words, pred_label)` via `st.pyplot(fig)` followed by `plt.close(fig)`.
       - If `shap_result.get("html")`:
         - Render `with st.expander("Advanced: Raw SHAP Plot", expanded=False): components.html(shap_result["html"], height=300, scrolling=True)`.
    5. Update `_FakeExplainer` in `tests/test_dashboard.py` to return realistic `label` and `word_attributions` alongside `html`, and add assertions verifying the `"Why this was rated Negative:"` summary, `"Supports Negative"` legend, and `"Advanced: Raw SHAP Plot"` expander are rendered without exceptions.
  </action>
  <verify>
    <automated>python -m pytest tests/test_dashboard.py tests/test_explainability.py -q</automated>
  </verify>
  <done>All tests in `tests/test_dashboard.py` and `tests/test_explainability.py` pass, and the Live Analyzer presents a clear 1-line takeaway, noise-filtered inline word highlights, compact top-words bar chart, and collapsed raw SHAP expander.</done>
</task>

</tasks>

<threat_model>
## Trust Boundaries

| Boundary | Description |
|----------|-------------|
| User input text -> Dashboard HTML rendering | Untrusted patient e-consultation text is tokenized into `word_attributions` and rendered inside `st.markdown(..., unsafe_allow_html=True)` |

## STRIDE Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation Plan |
|-----------|----------|-----------|----------|-------------|-----------------|
| T-261202-01 | Tampering / XSS | `render_highlighted_words_html` in `src/healthcare_sentiment/explainability/shap_explainer.py` | medium | mitigate | Escape every word and label using `html.escape(..., quote=True)` before embedding in HTML spans or tooltips |
| T-261202-SC | Tampering | npm/pip/cargo installs | high | mitigate | No new packages installed; uses existing `matplotlib` and standard library `html` |
</threat_model>

<verification>
Run `python -m pytest tests/test_dashboard.py tests/test_explainability.py -q` and `ruff check src/healthcare_sentiment/explainability/ app/dashboard.py tests/test_explainability.py tests/test_dashboard.py` from repo root.
</verification>

<success_criteria>
- Plain-English 1-line summary ("Why this was rated <Label>: ...") is displayed for every SHAP explanation with word attributions.
- Inline whole-word highlights filter out near-zero/neutral noise and show a concise Supports/Opposes color legend.
- Compact horizontal bar chart displays top 6–8 contributing words.
- Raw `shap.plots.text` HTML widget is inside a collapsed `st.expander("Advanced: Raw SHAP Plot", expanded=False)`.
- `python -m pytest tests/test_dashboard.py tests/test_explainability.py -q` passes with zero failures.
</success_criteria>

<output>
Create `.planning/quick/261202-uur-make-the-token-level-shap-explanantion-s/261202-uur-SUMMARY.md` when done.
</output>
