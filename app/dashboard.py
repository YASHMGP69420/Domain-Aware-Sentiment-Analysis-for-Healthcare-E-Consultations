"""Interactive Streamlit clinical dashboard for healthcare e-consultation analysis."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.figure import Figure

import healthcare_sentiment.multilingual.speech as speech_module
from healthcare_sentiment.explainability.shap_explainer import (
    SentimentExplainer,
    get_top_word_attributions,
    render_highlighted_words_html,
    summarize_word_attributions,
)
from healthcare_sentiment.models.predict import SentimentPredictor
from healthcare_sentiment.pipeline import ClinicalInferencePipeline

try:
    from app.i18n import (
        SUPPORTED_LANGUAGES,
        UI_LANGUAGE_OPTIONS,
        shap_legend_labels,
        shap_summary_templates,
        t,
        translate_label,
    )
except ModuleNotFoundError:
    from i18n import (  # type: ignore[no-redef]
        SUPPORTED_LANGUAGES,
        UI_LANGUAGE_OPTIONS,
        shap_legend_labels,
        shap_summary_templates,
        t,
        translate_label,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_UCI_CKPT = PROJECT_ROOT / "artifacts" / "models" / "uci_drug_review_biobert"
_SAMPLE_CKPT = PROJECT_ROOT / "artifacts" / "models" / "sample_biobert"
DEFAULT_CHECKPOINT_DIR = _UCI_CKPT if _UCI_CKPT.exists() else _SAMPLE_CKPT
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample" / "sample_consultations.csv"
BENCHMARK_JSON_PATH = PROJECT_ROOT / "reports" / "benchmark_metrics.json"
ROC_PLOT_PATH = PROJECT_ROOT / "reports" / "overlaid_roc_auc.png"
CM_PLOT_PATH = PROJECT_ROOT / "reports" / "confusion_matrices.png"

CUSTOM_CSS = """
<style>
.stApp {
    font-family: Inter, system-ui, -apple-system, sans-serif;
    background-color: #0F172A;
    color: #F8FAFC;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp span {
    color: #F8FAFC;
}
section[data-testid="stSidebar"] {
    background-color: #1E293B;
    color: #F8FAFC;
}
.stTextArea textarea, .stTextInput input, .stSelectbox div[data-baseweb="select"] {
    background-color: #1E293B;
    color: #F8FAFC;
    border-color: #334155;
}
.stButton > button[kind="primary"] {
    background-color: #0F766E;
    border-color: #14B8A6;
    color: #FFFFFF !important;
    min-height: 44px;
    font-weight: 600;
}
.stButton > button[kind="primary"] p, .stButton > button[kind="primary"] span {
    color: #FFFFFF !important;
}
.stButton > button[kind="secondary"] {
    background-color: #1E293B;
    color: #F8FAFC;
    border-color: #475569;
    min-height: 44px;
}
button[data-baseweb="tab"] {
    min-height: 44px;
    font-weight: 600;
    color: #CBD5E1;
}
button[data-baseweb="tab"][aria-selected="true"] {
    border-bottom: 3px solid #14B8A6;
    color: #14B8A6;
}
.urgency-critical {
    background-color: #450A0A;
    border-left: 6px solid #EF4444;
    padding: 16px;
    border-radius: 6px;
    color: #FEE2E2;
    margin-bottom: 16px;
}
.urgency-normal {
    background-color: #042F2E;
    border-left: 6px solid #14B8A6;
    padding: 16px;
    border-radius: 6px;
    color: #CCFBF1;
    margin-bottom: 16px;
}
.urgency-bar-track {
    width: 100%;
    height: 10px;
    background-color: rgba(255, 255, 255, 0.15);
    border-radius: 5px;
    overflow: hidden;
    margin: 8px 0;
}
.urgency-bar-fill-critical {
    height: 100%;
    background-color: #EF4444;
    border-radius: 5px;
}
.urgency-bar-fill-normal {
    height: 100%;
    background-color: #14B8A6;
    border-radius: 5px;
}
.empty-state-card {
    background-color: #1E293B;
    color: #E2E8F0;
    padding: 24px;
    border-radius: 8px;
    border: 1px solid #334155;
    margin-top: 16px;
}
.shap-summary-card {
    background-color: #1E293B;
    border-left: 4px solid #14B8A6;
    border-radius: 6px;
    padding: 12px 16px;
    color: #F8FAFC;
    font-size: 0.98rem;
    font-weight: 500;
    margin-bottom: 12px;
}
.shap-highlight-box {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 14px 16px;
    margin-bottom: 14px;
    line-height: 2.0;
}
.shap-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    font-size: 0.85rem;
    color: #CBD5E1;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid #334155;
}
.shap-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
}
.shap-legend-swatch {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
}
.shap-tokens {
    color: #E2E8F0;
    font-size: 0.96rem;
}
.shap-token-neutral {
    color: #CBD5E1;
    margin-right: 3px;
}
</style>
"""


def _resolve_checkpoint_dir(checkpoint_dir: str | Path | None) -> Path | None:
    if checkpoint_dir is None:
        return None
    path = Path(checkpoint_dir)
    return path if path.exists() else None


@st.cache_resource
def load_pipeline(
    checkpoint_dir: str | None = None, use_nllb: bool = False
) -> ClinicalInferencePipeline:
    """Load the clinical inference pipeline, falling back gracefully if no checkpoint exists."""
    del use_nllb
    resolved = _resolve_checkpoint_dir(checkpoint_dir)
    return ClinicalInferencePipeline(checkpoint_dir=resolved)


@st.cache_resource
def load_explainer(checkpoint_dir: str | None = None) -> SentimentExplainer | None:
    """Load the SHAP explainer when a fine-tuned checkpoint is available."""
    resolved = _resolve_checkpoint_dir(checkpoint_dir)
    if resolved is None:
        return None
    predictor = SentimentPredictor(checkpoint_dir=resolved)
    return SentimentExplainer(predictor=predictor)


@st.cache_data
def load_samples(csv_path: str | None = None) -> pd.DataFrame:
    """Load the pre-packaged EN/HI/OR sample e-consultations."""
    path = Path(csv_path) if csv_path else SAMPLE_CSV_PATH
    if not path.exists():
        return pd.DataFrame(
            columns=[
                "id",
                "text",
                "language",
                "sentiment_label",
                "urgency_label",
                "condition",
                "notes",
            ]
        )
    return pd.read_csv(path, encoding="utf-8")


@st.cache_data
def load_benchmarks(json_path: str | None = None) -> dict[str, Any] | None:
    """Load pre-computed 3-model benchmark metrics if available."""
    path = Path(json_path) if json_path else BENCHMARK_JSON_PATH
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _clear_analysis_state() -> None:
    st.session_state["consultation_text"] = ""
    st.session_state.pop("last_analysis", None)
    st.session_state.pop("last_shap", None)
    st.session_state.pop("live_voice_last_hash", None)
    st.session_state.pop("live_voice_result", None)
    st.session_state["confirm_clear"] = False


def _available_indic_fonts() -> list[str]:
    """Return installed sans-serif fonts supporting Latin/Devanagari/Odia without warnings."""
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ["Nirmala UI", "Noto Sans Devanagari", "Noto Sans Oriya", "DejaVu Sans"]
    selected = [name for name in preferred if name in installed]
    return selected or ["DejaVu Sans"]


def _build_top_words_chart(
    top_words: list[dict[str, Any]], label: str, lang: str = "en"
) -> Figure:
    """Create a compact dark-themed horizontal bar chart of top SHAP word drivers."""
    words = [str(item["word"]) for item in top_words]
    scores = [float(item["score"]) for item in top_words]
    colors = ["#14B8A6" if s >= 0 else "#EF4444" for s in scores]
    font_candidates = _available_indic_fonts()

    fig_height = max(2.2, 0.4 * len(top_words))
    fig, ax = plt.subplots(figsize=(6.5, fig_height))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#1E293B")

    y_pos = list(range(len(words)))
    bars = ax.barh(y_pos, scores, color=colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(words, color="#F8FAFC", fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0.0, color="#64748B", linewidth=1.0, linestyle="--")

    max_abs = max((abs(s) for s in scores), default=0.1)
    pad = max(0.02, 0.18 * max_abs)
    ax.set_xlim(min(0.0, min(scores)) - pad, max(0.0, max(scores)) + pad)

    for bar, score in zip(bars, scores):
        offset = 0.015 * max_abs if score >= 0 else -0.015 * max_abs
        ha = "left" if score >= 0 else "right"
        ax.text(
            score + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{score:+.3f}",
            va="center",
            ha=ha,
            color="#E2E8F0",
            fontsize=8,
        )

    ax.set_title(
        t("shap_chart_title", lang, label=label),
        color="#F8FAFC",
        fontsize=10,
        fontweight="bold",
        fontfamily=font_candidates,
        pad=8,
    )
    ax.set_xlabel(
        t("shap_chart_xlabel", lang, label=label),
        color="#CBD5E1",
        fontsize=8,
        fontfamily=font_candidates,
    )
    ax.tick_params(axis="x", colors="#CBD5E1", labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")

    fig.tight_layout()
    return fig


def _render_voice_recorder(
    target_state_key: str, key_prefix: str, lang: str = "en"
) -> None:
    """Render a reusable free voice-to-text recorder that populates `target_state_key`."""
    lang_key = f"{key_prefix}_lang"
    sync_key = f"{key_prefix}_ui_lang_sync"
    default_lang = lang if lang in SUPPORTED_LANGUAGES else "en"
    if st.session_state.get(sync_key) != lang:
        st.session_state[lang_key] = default_lang
        st.session_state[sync_key] = lang
    elif lang_key not in st.session_state:
        st.session_state[lang_key] = default_lang

    last_hash_key = f"{key_prefix}_last_hash"
    result_key = f"{key_prefix}_result"

    with st.container(border=True):
        st.caption(t("voice_section_label", lang))
        col_lang, col_audio = st.columns([1, 2], vertical_alignment="bottom")
        with col_lang:
            spoken_lang = st.selectbox(
                t("voice_language_label", lang),
                options=list(SUPPORTED_LANGUAGES),
                key=lang_key,
                format_func=lambda code: translate_label(code, lang),
            )
        with col_audio:
            audio_file = st.audio_input(
                t("voice_audio_input_label", lang),
                key=f"{key_prefix}_audio",
                sample_rate=16000,
                width="stretch",
            )

        if audio_file is None:
            st.session_state[last_hash_key] = None
            st.session_state.pop(result_key, None)
        else:
            wav_bytes = audio_file.getvalue()
            audio_hash = hashlib.sha256(wav_bytes).hexdigest()
            if audio_hash != st.session_state.get(last_hash_key):
                with st.spinner(t("voice_transcribing_spinner", lang)):
                    transcription = speech_module.transcribe_audio(
                        wav_bytes,
                        language=spoken_lang,
                    )
                st.session_state[last_hash_key] = audio_hash
                st.session_state[result_key] = transcription
                if transcription.status == "ok" and transcription.text:
                    st.session_state[target_state_key] = transcription.text

        voice_result = st.session_state.get(result_key)
        if voice_result is not None:
            if voice_result.status == "ok":
                st.success(t("voice_success_status", lang, backend=voice_result.backend))
            elif voice_result.status == "empty":
                st.warning(t("voice_empty_warning", lang))
            elif voice_result.status == "unintelligible":
                st.warning(t("voice_unintelligible_warning", lang))
            elif voice_result.status == "offline_unavailable":
                st.warning(t("voice_offline_unavailable_warning", lang))
            else:
                st.error(t("voice_error_warning", lang))


def _render_live_analyzer(
    checkpoint_path: str | None, lang: str = "en"
) -> None:
    st.subheader(t("live_subheader", lang))
    _render_voice_recorder(
        target_state_key="consultation_text",
        key_prefix="live_voice",
        lang=lang,
    )
    st.text_area(
        t("message_input_label", lang),
        key="consultation_text",
        height=140,
        placeholder=t("message_input_placeholder", lang),
    )

    col_analyze, col_clear = st.columns([2, 1])
    with col_analyze:
        analyze_clicked = st.button(
            t("analyze_button", lang), type="primary", width="stretch"
        )
    with col_clear:
        if st.button(t("clear_button", lang), type="secondary", width="stretch"):
            st.session_state["confirm_clear"] = True

    if st.session_state.get("confirm_clear", False):
        st.warning(t("confirm_clear_warning", lang))
        c1, c2 = st.columns(2)
        with c1:
            if st.button(t("confirm_clear_yes", lang), key="confirm_clear_yes"):
                _clear_analysis_state()
                st.rerun()
        with c2:
            if st.button(t("confirm_clear_no", lang), key="confirm_clear_no"):
                st.session_state["confirm_clear"] = False
                st.rerun()

    if analyze_clicked:
        text = st.session_state.get("consultation_text", "").strip()
        if not text:
            st.warning(t("empty_input_warning", lang))
        else:
            try:
                with st.spinner(t("analyzing_spinner", lang)):
                    pipeline = load_pipeline(checkpoint_path)
                    result = pipeline.analyze(text)
                    explainer = load_explainer(checkpoint_path)
                    shap_result = explainer.explain(result.translated_text) if explainer else None
                st.session_state["last_analysis"] = result
                st.session_state["last_shap"] = shap_result
            except Exception:
                st.error(t("analysis_error", lang))

    result = st.session_state.get("last_analysis")
    shap_result = st.session_state.get("last_shap")

    if result is None:
        empty_title = html.escape(t("empty_state_title", lang), quote=True)
        empty_body = t("empty_state_body", lang)
        st.markdown(
            f"""
            <div class="empty-state-card">
                <h3>{empty_title}</h3>
                <p>{empty_body}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Language & Translation
    lang_label = translate_label(result.source_language, lang)
    st.caption(
        t(
            "detected_language_caption",
            lang,
            lang_label=lang_label,
            backend=result.translation_backend,
        )
    )
    if result.source_language != "en":
        orig_col, trans_col = st.columns(2)
        with orig_col:
            st.markdown(t("original_text_header", lang))
            st.info(result.original_text)
        with trans_col:
            st.markdown(t("english_translation_header", lang))
            st.info(result.translated_text)

    # Urgency Banner
    urgency = result.urgency
    urgency_label_display = translate_label(urgency.label, lang)
    urgency_pct = int(round(min(1.0, max(0.0, urgency.score)) * 100))
    if urgency.label == "Critical":
        flags_text = ", ".join(urgency.matched_flags) or t("none_label", lang)
        st.markdown(
            f"""
            <div class="urgency-critical">
                <strong>{t("urgency_critical_title", lang)}</strong> —
                {t("urgency_level_label", lang)}: {urgency_label_display}
                ({t("urgency_score_label", lang)}: {urgency.score:.2f} / 1.00 — {urgency_pct}%)
                <div class="urgency-bar-track">
                    <div class="urgency-bar-fill-critical" style="width: {urgency_pct}%;"></div>
                </div>
                {t("matched_red_flags_label", lang)}: {flags_text}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        cues_html = ""
        if urgency.matched_flags:
            cues_html = (
                f"{t('matched_clinical_cues_label', lang)}: "
                f"{', '.join(urgency.matched_flags)}"
            )
        st.markdown(
            f"""
            <div class="urgency-normal">
                <strong>{t("urgency_routine_title", lang)}</strong> —
                {t("urgency_level_label", lang)}: {urgency_label_display}
                ({t("urgency_score_label", lang)}: {urgency.score:.2f} / 1.00 — {urgency_pct}%)
                <div class="urgency-bar-track">
                    <div class="urgency-bar-fill-normal" style="width: {urgency_pct}%;"></div>
                </div>
                {cues_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Sentiment & Confidence
    sentiment = result.sentiment or {}
    if sentiment:
        sentiment_label = sentiment.get("label", "Unknown")
        sentiment_display = translate_label(sentiment_label, lang)
        st.markdown(t("predicted_sentiment_heading", lang, label=sentiment_display))
        if sentiment.get("calibrated"):
            st.caption(t("calibration_note", lang))
        probs = sentiment.get("probabilities", {})
        if probs:
            st.caption(t("confidence_breakdown_caption", lang))
        for label_name, prob in probs.items():
            st.write(f"{translate_label(label_name, lang)}: {prob:.1%}")
            st.progress(min(max(float(prob), 0.0), 1.0))
    else:
        st.info(t("no_checkpoint_fallback_info", lang))

    # SHAP Explainability
    st.markdown(t("shap_heading", lang))
    if shap_result and (shap_result.get("word_attributions") or shap_result.get("html")):
        word_attrs = shap_result.get("word_attributions") or []
        pred_label = str(shap_result.get("label") or sentiment.get("label", "Unknown"))
        pred_label_display = translate_label(pred_label, lang)

        if word_attrs:
            summary_text = summarize_word_attributions(
                word_attrs,
                pred_label_display,
                templates=shap_summary_templates(lang),
                conjunction=t("conjunction_and", lang),
            )
            st.markdown(
                f'<div class="shap-summary-card">{html.escape(summary_text, quote=True)}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                render_highlighted_words_html(
                    word_attrs,
                    pred_label_display,
                    legend_labels=shap_legend_labels(lang),
                ),
                unsafe_allow_html=True,
            )
            top_words = get_top_word_attributions(word_attrs, max_words=8)
            if top_words:
                fig = _build_top_words_chart(top_words, pred_label_display, lang=lang)
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        if shap_result.get("html"):
            with st.expander(t("shap_raw_expander", lang), expanded=False):
                components.html(shap_result["html"], height=300, scrolling=True)
    else:
        st.info(t("shap_missing_checkpoint_info", lang, path=DEFAULT_CHECKPOINT_DIR))


def _render_sample_explorer(lang: str = "en") -> None:
    st.subheader(t("sample_subheader", lang))
    df = load_samples()
    if df.empty:
        st.info(t("sample_missing_csv", lang))
        return

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        lang_filter = st.selectbox(
            t("filter_language", lang),
            ["All"] + sorted(df["language"].dropna().unique().tolist()),
            format_func=lambda v: translate_label(v, lang),
        )
    with f2:
        sent_filter = st.selectbox(
            t("filter_sentiment", lang),
            ["All"] + sorted(df["sentiment_label"].dropna().unique().tolist()),
            format_func=lambda v: translate_label(v, lang),
        )
    with f3:
        urg_filter = st.selectbox(
            t("filter_urgency", lang),
            ["All"] + sorted(df["urgency_label"].dropna().unique().tolist()),
            format_func=lambda v: translate_label(v, lang),
        )
    with f4:
        search_query = st.text_input(t("filter_search", lang), "")

    filtered = df.copy()
    if lang_filter != "All":
        filtered = filtered[filtered["language"] == lang_filter]
    if sent_filter != "All":
        filtered = filtered[filtered["sentiment_label"] == sent_filter]
    if urg_filter != "All":
        filtered = filtered[filtered["urgency_label"] == urg_filter]
    if search_query.strip():
        filtered = filtered[
            filtered["text"].str.contains(search_query.strip(), case=False, na=False)
        ]

    if filtered.empty:
        st.warning(t("sample_empty_filter_warning", lang))
        return

    st.dataframe(
        filtered[["id", "language", "sentiment_label", "urgency_label", "condition", "text"]],
        width="stretch",
        hide_index=True,
        column_config={
            "id": t("col_id", lang),
            "language": t("col_language", lang),
            "sentiment_label": t("col_sentiment", lang),
            "urgency_label": t("col_urgency", lang),
            "condition": t("col_condition", lang),
            "text": t("col_text", lang),
        },
    )

    sample_options = {
        f"#{row['id']} [{row['language']}] {row['condition']} — {row['text'][:60]}...": row["text"]
        for _, row in filtered.iterrows()
    }
    selected_label = st.selectbox(
        t("sample_select_label", lang),
        list(sample_options.keys()),
    )

    def _load_sample_into_analyzer(sample_text: str) -> None:
        st.session_state["consultation_text"] = sample_text

    if st.button(
        t("sample_load_button", lang),
        key="load_sample_btn",
        on_click=_load_sample_into_analyzer,
        args=(sample_options[selected_label],),
    ):
        st.success(t("sample_loaded_success", lang))


def _render_model_benchmarks(lang: str = "en") -> None:
    st.subheader(t("benchmark_subheader", lang))
    benchmarks = load_benchmarks()
    if benchmarks is None:
        st.info(t("benchmark_missing_json", lang))
        return

    models = benchmarks.get("models", benchmarks)
    if isinstance(models, dict):
        rows = []
        for model_name, metrics in models.items():
            if isinstance(metrics, dict):
                rows.append({"Model": model_name, **metrics})
        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                column_config={"Model": t("col_model", lang)},
            )

    c1, c2 = st.columns(2)
    with c1:
        if ROC_PLOT_PATH.exists():
            st.image(
                str(ROC_PLOT_PATH),
                caption=t("benchmark_roc_caption", lang),
                width="stretch",
            )
    with c2:
        if CM_PLOT_PATH.exists():
            st.image(
                str(CM_PLOT_PATH),
                caption=t("benchmark_cm_caption", lang),
                width="stretch",
            )


def main() -> None:
    st.session_state.setdefault("ui_language", "en")
    st.session_state.setdefault("consultation_text", "")

    lang = st.session_state.get("ui_language", "en")
    if lang not in SUPPORTED_LANGUAGES:
        lang = "en"

    st.set_page_config(
        page_title=t("page_title", lang),
        page_icon="🏥",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        lang = st.selectbox(
            t("ui_language_label", lang),
            options=list(SUPPORTED_LANGUAGES),
            key="ui_language",
            format_func=lambda code: UI_LANGUAGE_OPTIONS[code],
            help=t("ui_language_help", lang),
        )
        st.title(t("sidebar_title", lang))
        checkpoint_input = st.text_input(
            t("checkpoint_dir_label", lang),
            value=str(DEFAULT_CHECKPOINT_DIR),
            help=t("checkpoint_dir_help", lang),
        )
        resolved = _resolve_checkpoint_dir(checkpoint_input)
        if resolved is not None:
            st.success(t("checkpoint_detected", lang))
        else:
            st.info(t("checkpoint_missing_fallback", lang))

    st.title(t("main_title", lang))
    tab_live, tab_samples, tab_benchmarks = st.tabs(
        [
            t("tab_live", lang),
            t("tab_samples", lang),
            t("tab_benchmarks", lang),
        ]
    )

    with tab_live:
        _render_live_analyzer(checkpoint_input, lang=lang)
    with tab_samples:
        _render_sample_explorer(lang=lang)
    with tab_benchmarks:
        _render_model_benchmarks(lang=lang)


if __name__ == "__main__":
    main()
