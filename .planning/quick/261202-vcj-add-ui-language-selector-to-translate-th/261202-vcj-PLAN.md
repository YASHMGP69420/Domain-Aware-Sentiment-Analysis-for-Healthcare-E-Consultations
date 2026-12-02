---
phase: quick
plan: 261202-vcj
type: execute
wave: 1
depends_on: []
files_modified:
  - app/i18n.py
  - src/healthcare_sentiment/explainability/shap_explainer.py
  - app/dashboard.py
  - tests/test_i18n.py
  - tests/test_dashboard.py
autonomous: true
requirements:
  - QUICK-UI-I18N
must_haves:
  truths:
    - "Sidebar displays a UI language selector defaulting to English (en) with Hindi (hi) and Odia (or) options."
    - "Selecting Hindi or Odia translates all dashboard UI strings (page/main titles, sidebar, tabs, live analyzer, triage banners, sentiment labels, SHAP summary/legend/chart labels, sample explorer, and model benchmarks) 100% offline."
    - "Default English (en) strings match existing dashboard copy so existing English behavior and tests remain intact."
    - "All translation keys and format placeholders are complete and consistent across en, hi, and or."
  artifacts:
    - path: app/i18n.py
      provides: "Offline static translation catalog (en, hi, or) and formatting helpers"
    - path: src/healthcare_sentiment/explainability/shap_explainer.py
      provides: "Optional localization hooks on summarize_word_attributions and render_highlighted_words_html"
    - path: app/dashboard.py
      provides: "Sidebar language selector and full UI localization across all 3 tabs"
    - path: tests/test_i18n.py
      provides: "Unit tests for translation key completeness, placeholder parity, and label translation"
    - path: tests/test_dashboard.py
      provides: "AppTest coverage for switching UI language to hi and or"
  key_links:
    - from: app/dashboard.py
      to: app/i18n.py
      via: "t(), translate_label(), and UI_LANGUAGE_OPTIONS"
    - from: app/dashboard.py
      to: src/healthcare_sentiment/explainability/shap_explainer.py
      via: "templates and legend_labels arguments"
---

<objective>
Add an offline UI language selector to the Streamlit clinical dashboard (`app/dashboard.py`) so clinicians and researchers can switch the entire interface between English (`en`), Hindi (`hi`), and Odia (`or`) with accurate static translations.

Purpose: Make the clinical dashboard accessible in English, Hindi, and Odia without external translation APIs or network calls, while preserving the default English (`en`) experience.
Output: `app/i18n.py`, optional localization hooks in `src/healthcare_sentiment/explainability/shap_explainer.py`, localized `app/dashboard.py`, and tests in `tests/test_i18n.py` and `tests/test_dashboard.py`.
</objective>

<execution_context>
@~/.gemini/antigravity/gsd-core/workflows/execute-plan.md
@~/.gemini/antigravity/gsd-core/templates/summary.md
</execution_context>

<context>
@app/dashboard.py
@src/healthcare_sentiment/explainability/shap_explainer.py
@tests/test_dashboard.py
</context>

<tasks>

<task type="auto">
  <name>Task 1: Create offline EN/HI/OR translation catalog and add SHAP localization hooks</name>
  <files>app/i18n.py, src/healthcare_sentiment/explainability/shap_explainer.py</files>
  <action>
1. Create `app/i18n.py` containing:
   - `SUPPORTED_LANGUAGES = ("en", "hi", "or")`
   - `UI_LANGUAGE_OPTIONS = {"en": "English (en)", "hi": "हिन्दी (hi)", "or": "ଓଡ଼ିଆ (or)"}`
   - `TRANSLATIONS: dict[str, dict[str, str]]` with complete, accurate clinical/UI translations for `"en"`, `"hi"`, and `"or"` covering every UI string in `app/dashboard.py` (exact existing English strings under `"en"`):
     - Page title, main title, sidebar title, UI language selector label/help, checkpoint directory label/help/status messages, offline NLLB-200 checkbox label/help
     - 3 tab labels (`Check a Message (Live Analyzer)`, `Try Example Messages (Sample Explorer)`, `Compare AI Models (Model Benchmarks)`)
     - Live Analyzer: subheader, text area label & placeholder, Analyze/Clear/Confirm/Cancel buttons, confirm-clear warning, empty-input warning, spinner, error message, empty-state card heading & body, detected language & translation backend caption, original/English translation headers, Critical & Non-Critical triage banners (title, label, score, flags/cues, None), sentiment heading, calibration note, probability breakdown caption, no-checkpoint fallback info, SHAP section heading, SHAP summary templates (`no_dominant`, `both`, `supporting_only`, `opposing_only`), SHAP legend labels (`supports`, `opposes`, `neutral`, `no_tokens`), SHAP chart title & xlabel, raw SHAP expander label, SHAP missing-checkpoint info
     - Sample Explorer: subheader, missing-CSV info, filter labels (`Language`, `Message Tone (Sentiment)`, `Urgency Level (Urgency)`, `Search message text (Search text)`), `"All"` filter label, empty-filter warning, table column header labels (`id`, `language`, `sentiment_label`, `urgency_label`, `condition`, `text`), sample selectbox label, load button label, loaded success message
     - Model Benchmarks: subheader, missing-JSON info, `Model` column header, ROC-AUC caption, Confusion Matrices caption
     - Semantic labels: `Negative`, `Neutral`, `Positive`, `Unknown`, `Critical`, `Non-Critical`, and language names (`en`, `hi`, `or`)
   - Helper `t(key: str, lang: str = "en", **kwargs: Any) -> str` (falls back to `"en"` on unknown language/key, formats `kwargs` when provided).
   - Helper `translate_label(value: str, lang: str = "en") -> str` for sentiment, urgency, and language labels.
   - Helper `shap_summary_templates(lang: str) -> dict[str, str]` and `shap_legend_labels(lang: str) -> dict[str, str]` returning the localized dicts for `shap_explainer.py`.
2. In `src/healthcare_sentiment/explainability/shap_explainer.py`:
   - Add optional `templates: dict[str, str] | None = None` and `conjunction: str = "and"` to `summarize_word_attributions(...)` (defaulting to existing English behavior when `None`).
   - Add optional `legend_labels: dict[str, str] | None = None` to `render_highlighted_words_html(...)` (keys `supports`, `opposes`, `neutral`, `no_tokens`, defaulting to existing English strings when `None`, HTML-escaped).
  </action>
  <verify>
    <automated>python -c "import app.i18n as i18n; from healthcare_sentiment.explainability.shap_explainer import summarize_word_attributions, render_highlighted_words_html; assert set(i18n.TRANSLATIONS) == {'en','hi','or'}; assert i18n.TRANSLATIONS['en'].keys() == i18n.TRANSLATIONS['hi'].keys() == i18n.TRANSLATIONS['or'].keys(); print('OK', len(i18n.TRANSLATIONS['en']))"</automated>
  </verify>
  <done>`app/i18n.py` has identical complete key sets for `en`, `hi`, and `or`, and `shap_explainer.py` supports optional localized templates/legend labels without breaking default English output.</done>
</task>

<task type="auto">
  <name>Task 2: Wire sidebar language selector and full localization into app/dashboard.py</name>
  <files>app/dashboard.py</files>
  <action>
Update `app/dashboard.py` to use `app.i18n`:
1. In `main()`:
   - Initialize `st.session_state.setdefault("ui_language", "en")` before rendering widgets.
   - Determine `lang = st.session_state.get("ui_language", "en")` (or read from the sidebar `st.selectbox` placed at the top of `with st.sidebar:`, using `options=list(SUPPORTED_LANGUAGES)`, `index=0`, `key="ui_language"`, `format_func=lambda code: UI_LANGUAGE_OPTIONS[code]`). Note: read `lang` from the selectbox return value before `st.set_page_config`? Since `st.set_page_config` must be the first Streamlit command, call `st.set_page_config(page_title=t("page_title", st.session_state.get("ui_language", "en")), page_icon="🏥", layout="wide")` at the top of `main()`, then render the sidebar `st.selectbox` (so on rerun after selection `st.session_state["ui_language"]` is already updated and `page_title` updates too).
   - Replace all sidebar strings (title, checkpoint input label/help, checkpoint status messages, NLLB checkbox label/help), main title, and 3 tab labels with `t(..., lang)`.
   - Pass `lang=lang` to `_render_live_analyzer`, `_render_sample_explorer`, and `_render_model_benchmarks`.
2. In `_render_live_analyzer(checkpoint_path, use_nllb=False, lang="en")`:
   - Localize all headers, labels, placeholders, buttons, confirmation warnings, spinner, error, empty state card, detected language & backend caption, original/translation headers, Critical/Non-Critical triage banners (including localized urgency label and `"None"`), sentiment heading, calibration note, probability breakdown caption & class labels, fallback info, SHAP heading, `summarize_word_attributions(..., templates=shap_summary_templates(lang), conjunction=t("conjunction_and", lang))`, `render_highlighted_words_html(..., legend_labels=shap_legend_labels(lang))`, `_build_top_words_chart(top_words, translate_label(pred_label, lang), lang=lang)`, raw SHAP expander, and missing-checkpoint SHAP info.
3. In `_build_top_words_chart(top_words, label, lang="en")`:
   - Localize chart title and x-axis label via `t("shap_chart_title", lang, label=label)` and `t("shap_chart_xlabel", lang, label=label)`.
   - Configure `plt.rcParams["font.sans-serif"]` (or pass `fontfamily=["Nirmala UI", "Noto Sans Devanagari", "Noto Sans Oriya", "DejaVu Sans"]` on title/xlabel) so Hindi and Odia glyphs render without missing-glyph warnings on Windows/Linux when available, falling back cleanly to `DejaVu Sans`.
4. In `_render_sample_explorer(lang="en")`:
   - Localize subheader, missing-CSV info, filter labels, `"All"` display via `format_func`, sentiment/urgency filter display via `format_func`, empty-filter warning, dataframe column headers via `st.dataframe(..., column_config={...})`, sample selectbox label, load button, and success message. Keep `"Language"` exact in `en` and keep underlying filter values (`"All"`, `"hi"`, `"Negative"`, `"Critical"`, etc.) unchanged.
5. In `_render_model_benchmarks(lang="en")`:
   - Localize subheader, missing-JSON info, `"Model"` column header via `column_config`, and ROC-AUC / Confusion Matrix captions.
  </action>
  <verify>
    <automated>python -m pytest tests/test_dashboard.py -k "empty_state or sample_explorer or simplified_shap or html_only or calibrated" -q</automated>
  </verify>
  <done>All UI strings in `app/dashboard.py` are localized for `en`, `hi`, and `or`, the sidebar language selector defaults to `en`, and existing English AppTest checks pass.</done>
</task>

<task type="auto">
  <name>Task 3: Add unit tests for translation catalog and AppTest coverage for HI/OR switching</name>
  <files>tests/test_i18n.py, tests/test_dashboard.py</files>
  <action>
1. Create `tests/test_i18n.py` to verify:
   - `SUPPORTED_LANGUAGES == ("en", "hi", "or")`
   - Exact key parity across `en`, `hi`, and `or` in `TRANSLATIONS`
   - Every value in every language is a non-empty `str`
   - Format placeholder parity (every `{placeholder}` in `en` appears in `hi` and `or`)
   - `t()` falls back cleanly for unknown language codes and formats kwargs
   - `translate_label()` translates sentiment, urgency, and language codes accurately in `hi` and `or`
   - `summarize_word_attributions` and `render_highlighted_words_html` honor `templates` and `legend_labels` when passed and preserve English defaults when omitted.
2. Add AppTest cases in `tests/test_dashboard.py`:
   - `test_dashboard_language_selector_switches_to_hindi`: select `"hi"` in the sidebar language selectbox (`ui_language`), run with sample/analysis state, and assert Hindi UI strings appear across sidebar, tabs, empty/analysis state, triage banner, sentiment, SHAP summary/legend, sample explorer, and benchmarks without exceptions.
   - `test_dashboard_language_selector_switches_to_odia`: select `"or"` in the sidebar language selectbox, run, and assert Odia UI strings appear across sidebar, tabs, live analyzer, sample explorer, and benchmarks without exceptions.
  </action>
  <verify>
    <automated>python -m pytest tests/test_i18n.py tests/test_dashboard.py -k "i18n or language_selector or empty_state or sample_explorer or simplified_shap or html_only or calibrated" -q</automated>
  </verify>
  <done>`tests/test_i18n.py` and the new Hindi/Odia AppTest cases in `tests/test_dashboard.py` pass, proving 100% offline EN/HI/OR UI translation.</done>
</task>

</tasks>

<verification>
- `python -m pytest tests/test_i18n.py -q` passes all translation catalog and SHAP localization tests.
- `python -m pytest tests/test_dashboard.py -k "language_selector or empty_state or sample_explorer or simplified_shap or html_only or calibrated" -q` passes with zero uncaught exceptions.
- Switching the sidebar language selector between `English (en)`, `हिन्दी (hi)`, and `ଓଡ଼ିଆ (or)` translates all dashboard UI text offline.
</verification>

<success_criteria>
- Sidebar language selector exists, defaults to `en`, and switches the entire dashboard UI to `en`, `hi`, or `or` 100% offline.
- Every UI string in `app/dashboard.py` (titles, sidebar, tabs, live analyzer, triage banners, sentiment labels, SHAP summary/legend/chart labels, sample explorer, and model benchmarks) has accurate English, Hindi, and Odia translations.
- All new tests in `tests/test_i18n.py` and `tests/test_dashboard.py` pass.
</success_criteria>

<output>
After completion, create `.planning/quick/261202-vcj-add-ui-language-selector-to-translate-th/261202-vcj-SUMMARY.md`
</output>
