"""Interactive Streamlit clinical dashboard for healthcare e-consultation analysis."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.figure import Figure

from healthcare_sentiment.explainability.shap_explainer import (
    SentimentExplainer,
    get_top_word_attributions,
    render_highlighted_words_html,
    summarize_word_attributions,
)
from healthcare_sentiment.models.predict import SentimentPredictor
from healthcare_sentiment.pipeline import ClinicalInferencePipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_UCI_CKPT = PROJECT_ROOT / "artifacts" / "models" / "uci_drug_review_biobert"
_SAMPLE_CKPT = PROJECT_ROOT / "artifacts" / "models" / "sample_biobert"
DEFAULT_CHECKPOINT_DIR = _UCI_CKPT if _UCI_CKPT.exists() else _SAMPLE_CKPT
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample" / "sample_consultations.csv"
BENCHMARK_JSON_PATH = PROJECT_ROOT / "reports" / "benchmark_metrics.json"
ROC_PLOT_PATH = PROJECT_ROOT / "reports" / "overlaid_roc_auc.png"
CM_PLOT_PATH = PROJECT_ROOT / "reports" / "confusion_matrices.png"

LANGUAGE_LABELS = {
    "en": "English (en)",
    "hi": "Hindi (hi)",
    "or": "Odia (or)",
}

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
    resolved = _resolve_checkpoint_dir(checkpoint_dir)
    return ClinicalInferencePipeline(checkpoint_dir=resolved, use_nllb=use_nllb)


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
    st.session_state["confirm_clear"] = False


def _build_top_words_chart(top_words: list[dict[str, Any]], label: str) -> Figure:
    """Create a compact dark-themed horizontal bar chart of top SHAP word drivers."""
    words = [str(item["word"]) for item in top_words]
    scores = [float(item["score"]) for item in top_words]
    colors = ["#14B8A6" if s >= 0 else "#EF4444" for s in scores]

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
        f"Top Contributing Words ({label})",
        color="#F8FAFC",
        fontsize=10,
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel(
        f"SHAP Contribution (+ Supports {label} / - Opposes {label})",
        color="#CBD5E1",
        fontsize=8,
    )
    ax.tick_params(axis="x", colors="#CBD5E1", labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")

    fig.tight_layout()
    return fig


def _render_live_analyzer(checkpoint_path: str | None, use_nllb: bool = False) -> None:
    st.subheader("Check a Patient Message (Live Consultation Analyzer)")
    st.text_area(
        "Patient Message — English, Hindi, or Odia (Patient E-Consultation Text)",
        key="consultation_text",
        height=140,
        placeholder="Type or paste a patient message in English, Hindi, or Odia...",
    )

    col_analyze, col_clear = st.columns([2, 1])
    with col_analyze:
        analyze_clicked = st.button(
            "Check Message (Analyze Consultation)", type="primary", width="stretch"
        )
    with col_clear:
        if st.button("Clear Results", type="secondary", width="stretch"):
            st.session_state["confirm_clear"] = True

    if st.session_state.get("confirm_clear", False):
        st.warning("Clear Results: Clear the current message text and analysis results?")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Confirm Clear", key="confirm_clear_yes"):
                _clear_analysis_state()
                st.rerun()
        with c2:
            if st.button("Cancel", key="confirm_clear_no"):
                st.session_state["confirm_clear"] = False
                st.rerun()

    if analyze_clicked:
        text = st.session_state.get("consultation_text", "").strip()
        if not text:
            st.warning("Please enter a patient message before running the check.")
        else:
            try:
                with st.spinner(
                    "Checking message tone, urgency, and word explanations (SHAP)..."
                ):
                    pipeline = load_pipeline(checkpoint_path, use_nllb=use_nllb)
                    result = pipeline.analyze(text)
                    explainer = load_explainer(checkpoint_path)
                    shap_result = explainer.explain(result.translated_text) if explainer else None
                st.session_state["last_analysis"] = result
                st.session_state["last_shap"] = shap_result
            except Exception:
                st.error(
                    "Unable to run analysis: verify that a model checkpoint or offline fallback "
                    "is available and try again."
                )

    result = st.session_state.get("last_analysis")
    shap_result = st.session_state.get("last_shap")

    if result is None:
        st.markdown(
            """
            <div class="empty-state-card">
                <h3>No message checked yet</h3>
                <p>Type or paste a patient message in English, Hindi, or Odia above—or pick one
                from <strong>Try Example Messages</strong>—then click
                <strong>Check Message (Analyze Consultation)</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Language & Translation
    lang_label = LANGUAGE_LABELS.get(result.source_language, result.source_language)
    st.caption(
        f"Language Detected (Detected Language): **{lang_label}** | "
        f"Translation Method (Translation Backend): `{result.translation_backend}`"
    )
    if result.source_language != "en":
        orig_col, trans_col = st.columns(2)
        with orig_col:
            st.markdown("**Original Message (Original Text)**")
            st.info(result.original_text)
        with trans_col:
            st.markdown("**English Translation**")
            st.info(result.translated_text)

    # Urgency Banner
    urgency = result.urgency
    if urgency.label == "Critical":
        flags_text = ", ".join(urgency.matched_flags) or "None"
        st.markdown(
            f"""
            <div class="urgency-critical">
                <strong>Urgent Attention Needed (Critical Triage)</strong> —
                Urgency Level (Label): {urgency.label}
                (Urgency Score: {urgency.score:.2f})<br/>
                Warning Signs Found (Matched Red Flags): {flags_text}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        cues_html = ""
        if urgency.matched_flags:
            cues_html = (
                "<br/>Symptoms Mentioned (Matched Clinical Cues): "
                f"{', '.join(urgency.matched_flags)}"
            )
        st.markdown(
            f"""
            <div class="urgency-normal">
                <strong>Needs Routine Attention (Non-Critical Triage)</strong> —
                Urgency Level (Label): {urgency.label}
                (Urgency Score: {urgency.score:.2f}){cues_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Sentiment & Confidence
    sentiment = result.sentiment or {}
    if sentiment:
        sentiment_label = sentiment.get("label", "Unknown")
        st.markdown(f"### Message Tone (Predicted Sentiment): **{sentiment_label}**")
        if sentiment.get("calibrated"):
            st.caption(
                "Note: Adjusted from Neutral to Negative because active symptom cues were "
                "detected; raw model confidence scores are preserved below."
            )
        probs = sentiment.get("probabilities", {})
        if probs:
            st.caption("Confidence Breakdown (Class Probabilities)")
        for label_name, prob in probs.items():
            st.write(f"{label_name}: {prob:.1%}")
            st.progress(min(max(float(prob), 0.0), 1.0))
    else:
        st.info(
            "No saved AI model (BioBERT checkpoint) was found on disk; urgency screening and "
            "translation ran using built-in offline clinical rules."
        )

    # SHAP Explainability
    st.markdown("### Why This Result Was Given (Token-Level SHAP Explanation)")
    if shap_result and (shap_result.get("word_attributions") or shap_result.get("html")):
        word_attrs = shap_result.get("word_attributions") or []
        pred_label = str(shap_result.get("label") or sentiment.get("label", "Unknown"))

        if word_attrs:
            summary_text = summarize_word_attributions(word_attrs, pred_label)
            st.markdown(
                f'<div class="shap-summary-card">{html.escape(summary_text, quote=True)}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                render_highlighted_words_html(word_attrs, pred_label),
                unsafe_allow_html=True,
            )
            top_words = get_top_word_attributions(word_attrs, max_words=8)
            if top_words:
                fig = _build_top_words_chart(top_words, pred_label)
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        if shap_result.get("html"):
            with st.expander("Technical View (Advanced: Raw SHAP Plot)", expanded=False):
                components.html(shap_result["html"], height=300, scrolling=True)
    else:
        st.info(
            "Word-level explanations (SHAP token highlights) require a saved AI model "
            f"(fine-tuned BioBERT checkpoint) at `{DEFAULT_CHECKPOINT_DIR}`."
        )


def _render_sample_explorer() -> None:
    st.subheader("Try Example Messages (Sample E-Consultation Explorer)")
    df = load_samples()
    if df.empty:
        st.info("No sample consultations found at `data/sample/sample_consultations.csv`.")
        return

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        lang_filter = st.selectbox(
            "Language", ["All"] + sorted(df["language"].dropna().unique().tolist())
        )
    with f2:
        sent_filter = st.selectbox(
            "Message Tone (Sentiment)",
            ["All"] + sorted(df["sentiment_label"].dropna().unique().tolist()),
        )
    with f3:
        urg_filter = st.selectbox(
            "Urgency Level (Urgency)",
            ["All"] + sorted(df["urgency_label"].dropna().unique().tolist()),
        )
    with f4:
        search_query = st.text_input("Search message text (Search text)", "")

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
        st.warning(
            "No sample consultations match the current filters. Reset filters to view cases."
        )
        return

    st.dataframe(
        filtered[["id", "language", "sentiment_label", "urgency_label", "condition", "text"]],
        width="stretch",
        hide_index=True,
    )

    sample_options = {
        f"#{row['id']} [{row['language']}] {row['condition']} — {row['text'][:60]}...": row["text"]
        for _, row in filtered.iterrows()
    }
    selected_label = st.selectbox(
        "Pick an example message to test (Select a sample case to load into Live Analyzer)",
        list(sample_options.keys()),
    )
    def _load_sample_into_analyzer(sample_text: str) -> None:
        st.session_state["consultation_text"] = sample_text

    if st.button(
        "Use Selected Example (Load Selected Sample into Live Analyzer)",
        key="load_sample_btn",
        on_click=_load_sample_into_analyzer,
        args=(sample_options[selected_label],),
    ):
        st.success(
            "Loaded! Switch to the Check a Message (Live Analyzer) tab and click "
            "Check Message (Analyze Consultation)."
        )


def _render_model_benchmarks() -> None:
    st.subheader("How Our AI Models Compare (3-Model Benchmark Comparison)")
    benchmarks = load_benchmarks()
    if benchmarks is None:
        st.info(
            "Model comparison metrics (`reports/benchmark_metrics.json`) have not been generated "
            "yet. Run `python scripts/run_benchmark.py` to compute BioBERT, Bio_ClinicalBERT, and "
            "RoBERTa-base metrics and plots."
        )
        return

    models = benchmarks.get("models", benchmarks)
    if isinstance(models, dict):
        rows = []
        for model_name, metrics in models.items():
            if isinstance(metrics, dict):
                rows.append({"Model": model_name, **metrics})
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        if ROC_PLOT_PATH.exists():
            st.image(
                str(ROC_PLOT_PATH),
                caption="Accuracy vs. False Alarms (Overlaid ROC-AUC Curves)",
                width="stretch",
            )
    with c2:
        if CM_PLOT_PATH.exists():
            st.image(
                str(CM_PLOT_PATH),
                caption="Prediction Breakdown (Confusion Matrices)",
                width="stretch",
            )


def main() -> None:
    st.set_page_config(
        page_title="Patient Message Checker (Clinical Sentiment & Urgency Dashboard)",
        page_icon="🏥",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "consultation_text" not in st.session_state:
        st.session_state["consultation_text"] = ""

    with st.sidebar:
        st.title("Settings (Clinical Workspace)")
        checkpoint_input = st.text_input(
            "Saved AI Model Folder (Model Checkpoint Directory)",
            value=str(DEFAULT_CHECKPOINT_DIR),
            help="Path to fine-tuned BioBERT checkpoint. Falls back to offline rules if missing.",
        )
        resolved = _resolve_checkpoint_dir(checkpoint_input)
        if resolved is not None:
            st.success("AI model loaded (Checkpoint detected)")
        else:
            st.info(
                "Using offline symptom rules "
                "(Offline rule-based fallback active — no checkpoint on disk)"
            )
        use_nllb = st.checkbox(
            "Translate Hindi & Odia Offline (Offline NLLB-200 Translation, 600M)",
            value=True,
            help=(
                "Uses facebook/nllb-200-distilled-600M offline for full Hindi/Odia "
                "translation without rate limits."
            ),
        )

    st.title("Patient Message Checker (Healthcare E-Consultation Sentiment & Urgency)")
    tab_live, tab_samples, tab_benchmarks = st.tabs(
        [
            "Check a Message (Live Analyzer)",
            "Try Example Messages (Sample Explorer)",
            "Compare AI Models (Model Benchmarks)",
        ]
    )

    with tab_live:
        _render_live_analyzer(checkpoint_input, use_nllb=use_nllb)
    with tab_samples:
        _render_sample_explorer()
    with tab_benchmarks:
        _render_model_benchmarks()


if __name__ == "__main__":
    main()
