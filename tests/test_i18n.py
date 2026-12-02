"""Unit tests for offline EN/HI/OR dashboard translation catalog and SHAP localization."""

from __future__ import annotations

import string

import pytest

from app.i18n import (
    SUPPORTED_LANGUAGES,
    TRANSLATIONS,
    UI_LANGUAGE_OPTIONS,
    shap_legend_labels,
    shap_summary_templates,
    t,
    translate_label,
)
from healthcare_sentiment.explainability.shap_explainer import (
    render_highlighted_words_html,
    summarize_word_attributions,
)


def _extract_placeholders(template: str) -> set[str]:
    formatter = string.Formatter()
    return {
        field_name
        for _, field_name, _, _ in formatter.parse(template)
        if field_name is not None
    }


def test_supported_languages_and_ui_options() -> None:
    assert SUPPORTED_LANGUAGES == ("en", "hi", "or")
    assert set(UI_LANGUAGE_OPTIONS.keys()) == {"en", "hi", "or"}
    assert set(TRANSLATIONS.keys()) == {"en", "hi", "or"}


def test_translation_key_and_placeholder_parity() -> None:
    en_catalog = TRANSLATIONS["en"]
    for lang in SUPPORTED_LANGUAGES:
        catalog = TRANSLATIONS[lang]
        assert set(catalog.keys()) == set(en_catalog.keys())
        for key, value in catalog.items():
            assert isinstance(value, str)
            assert value.strip(), f"Empty translation for {lang}.{key}"
            assert _extract_placeholders(value) == _extract_placeholders(en_catalog[key]), (
                f"Placeholder mismatch for {lang}.{key}"
            )


def test_t_fallback_and_formatting() -> None:
    assert t("tab_live", "en") == "Check a Message (Live Analyzer)"
    assert t("tab_live", "unknown_lang") == "Check a Message (Live Analyzer)"
    assert t("non_existent_key", "hi") == "non_existent_key"
    assert t("shap_chart_title", "hi", label="नकारात्मक") == "प्रमुख योगदान देने वाले शब्द (नकारात्मक)"


@pytest.mark.parametrize(
    ("raw", "lang", "expected"),
    [
        ("Negative", "hi", "नकारात्मक"),
        ("Neutral", "hi", "तटस्थ"),
        ("Positive", "hi", "सकारात्मक"),
        ("Critical", "hi", "गंभीर"),
        ("Non-Critical", "hi", "गैर-गंभीर"),
        ("en", "hi", "अंग्रेज़ी (en)"),
        ("hi", "hi", "हिन्दी (hi)"),
        ("or", "hi", "उड़िया (or)"),
        ("Negative", "or", "ନକାରାତ୍ମକ"),
        ("Neutral", "or", "ନିରପେକ୍ଷ"),
        ("Positive", "or", "ସକାରାତ୍ମକ"),
        ("Critical", "or", "ଗୁରୁତର"),
        ("Non-Critical", "or", "ଅଣ-ଗୁରୁତର"),
        ("en", "or", "ଇଂରାଜୀ (en)"),
        ("hi", "or", "ହିନ୍ଦୀ (hi)"),
        ("or", "or", "ଓଡ଼ିଆ (or)"),
        ("CustomValue", "hi", "CustomValue"),
    ],
)
def test_translate_label(raw: str, lang: str, expected: str) -> None:
    assert translate_label(raw, lang) == expected


def test_shap_localization_hooks_preserve_english_defaults_and_honor_overrides() -> None:
    attrs = [
        {"word": "severe", "score": 0.45},
        {"word": "pain", "score": 0.62},
        {"word": "better", "score": -0.21},
    ]

    default_summary = summarize_word_attributions(attrs, "Negative")
    assert default_summary.startswith("Why this was rated Negative: driven by 'pain' and 'severe'")

    hi_summary = summarize_word_attributions(
        attrs,
        translate_label("Negative", "hi"),
        templates=shap_summary_templates("hi"),
        conjunction=t("conjunction_and", "hi"),
    )
    assert "इसे नकारात्मक क्यों आंका गया:" in hi_summary
    assert "'pain' और 'severe'" in hi_summary

    default_html = render_highlighted_words_html(attrs, "Negative")
    assert "Supports Negative" in default_html
    assert "Opposes Negative" in default_html
    assert "Neutral / low impact" in default_html

    or_html = render_highlighted_words_html(
        attrs,
        translate_label("Negative", "or"),
        legend_labels=shap_legend_labels("or"),
    )
    assert "ନକାରାତ୍ମକ କୁ ସମର୍ଥନ କରେ" in or_html
    assert "ନକାରାତ୍ମକ କୁ ବିରୋଧ କରେ" in or_html
    assert "ନିରପେକ୍ଷ / କମ୍ ପ୍ରଭାବ" in or_html
