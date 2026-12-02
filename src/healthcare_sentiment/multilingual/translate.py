"""Tiered clinical translation (NLLB-200 / deep-translator / offline glossary) to English."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from healthcare_sentiment.multilingual.detect import LanguageCode, detect_language

TranslationBackend = Literal["passthrough", "nllb-200", "deep-translator", "glossary"]

# Deterministic offline clinical glossary covering Hindi & Odia terms/phrases
# from data/sample/sample_consultations.csv and common red-flag symptoms.
CLINICAL_GLOSSARY: dict[str, dict[str, str]] = {
    "hi": {
        "सीने में तेज दर्द": "severe chest pain",
        "सीने में दर्द": "chest pain",
        "सांस लेने में बहुत कठिनाई": "severe difficulty breathing",
        "सांस लेने में कठिनाई": "difficulty breathing",
        "सांस फूलने": "shortness of breath",
        "कृपया तुरंत मदद करें": "please send emergency help",
        "तेज बुखार": "high fever",
        "बुखार": "fever",
        "तेज सिरदर्द": "severe headache",
        "सिरदर्द": "headache",
        "उल्टी": "vomiting",
        "बेहोशी": "fainting",
        "चक्कर": "dizziness",
        "खांसी": "cough",
        "गले में सूजन": "throat swelling",
        "पानी निगलना भी मुश्किल": "difficulty swallowing water",
        "पेट दर्द": "abdominal pain",
        "रक्तचाप": "blood pressure",
        "रक्त शर्करा": "blood sugar",
        "दुष्प्रभाव नहीं": "no side effects",
        "नहीं है": "no",
        "कम हो गया है": "has reduced",
        "बेहतर महसूस कर रहा हूँ": "feeling better",
        "दवा": "medication",
        "डॉक्टर": "doctor",
    },
    "or": {
        "ଛାତିରେ ପ୍ରବଳ ଯନ୍ତ୍ରଣା": "severe chest pain",
        "ଛାତିରେ ଯନ୍ତ୍ରଣା": "chest pain",
        "ନିଶ୍ୱାସ ନେବାରେ ବହୁତ କଷ୍ଟ": "severe difficulty breathing",
        "ନିଶ୍ୱାସ ପ୍ରଶ୍ୱାସରେ କଷ୍ଟ": "difficulty breathing",
        "ଦୟାକରି ତୁରନ୍ତ ସାହାଯ୍ୟ କରନ୍ତୁ": "please send emergency help",
        "ଅତ୍ୟଧିକ ଜ୍ୱର": "high fever",
        "ଜ୍ୱର": "fever",
        "ମୁଣ୍ଡ ବୁଲାଇବା": "dizziness",
        "ଆଖିକୁ ଝାପସା ଦେଖାଯାଉଛି": "blurred vision",
        "କଥା କହିବାରେ ଅସୁବିଧା": "slurred speech",
        "ଚେତା ହରାଇବା": "loss of consciousness",
        "ବାନ୍ତି": "vomiting",
        "କାଶ": "cough",
        "ପେଟ ଯନ୍ତ୍ରଣା": "abdominal pain",
        "ମୁଣ୍ଡବିନ୍ଧା": "headache",
        "ରକ୍ତଚାप": "blood pressure",
        "ରକ୍ତଚାପ": "blood pressure",
        "ପାର୍ଶ୍ୱ ପ୍ରତିକ୍ରିୟା ନାହିଁ": "no side effects",
        "ନାହିଁ": "no",
        "କମିଯାଇଛି": "has reduced",
        "ଭଲ ଅନୁଭବ କରୁଛି": "feeling better",
        "ଔଷଧ": "medication",
        "ଡାକ୍ତର": "doctor",
        "ମୋର": "my",
        "ମୋତେ": "I have",
        "ପ୍ରବଳ": "severe",
        "ଯନ୍ତ୍ରଣା": "pain",
        "ହେଉଛି": "",
        "ଅଛି": "",
        "ଏବଂ": "and",
    },
}

_NLLB_LANG_CODES: dict[str, str] = {
    "hi": "hin_Deva",
    "or": "ory_Orya",
    "en": "eng_Latn",
}


@dataclass(frozen=True)
class TranslationResult:
    """Result of translating a clinical consultation to English."""

    original_text: str
    translated_text: str
    source_language: LanguageCode
    backend: TranslationBackend


class ClinicalTranslator:
    """Tiered translator: passthrough (en) -> optional NLLB-200 -> deep-translator -> glossary."""

    def __init__(
        self,
        backend: str = "auto",
        use_nllb: bool = False,
        nllb_model_id: str = "facebook/nllb-200-distilled-600M",
    ) -> None:
        self.backend = backend
        self.use_nllb = use_nllb
        self.nllb_model_id = nllb_model_id
        self._nllb_pipeline: Any = None

    def _translate_nllb(self, text: str, source_language: LanguageCode) -> str:
        if self._nllb_pipeline is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.nllb_model_id)
            mdl = AutoModelForSeq2SeqLM.from_pretrained(self.nllb_model_id)
            self._nllb_pipeline = (tok, mdl)

        tok, mdl = self._nllb_pipeline
        tok.src_lang = _NLLB_LANG_CODES[source_language]
        inputs = tok(text, return_tensors="pt")
        forced_bos_token_id = tok.convert_tokens_to_ids("eng_Latn")
        generated = mdl.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=256,
        )
        return str(tok.batch_decode(generated, skip_special_tokens=True)[0]).strip()

    def _translate_deep_translator(self, text: str, source_language: LanguageCode) -> str:
        from deep_translator import GoogleTranslator, MyMemoryTranslator

        try:
            translated = GoogleTranslator(source=source_language, target="en").translate(text)
            if translated:
                return str(translated).strip()
        except Exception:
            pass

        mm_source = {"hi": "hi-IN", "or": "or-IN"}.get(source_language, source_language)
        translated = MyMemoryTranslator(source=mm_source, target="en").translate(text)
        if not translated:
            raise ValueError("Empty translation returned by deep-translator")
        return str(translated).strip()

    def _translate_glossary(self, text: str, source_language: LanguageCode) -> str:
        glossary = CLINICAL_GLOSSARY.get(source_language, {})
        if not glossary:
            return text
        translated = text
        # Replace longer phrases first to avoid partial-match collisions.
        for src_phrase in sorted(glossary.keys(), key=len, reverse=True):
            if src_phrase in translated:
                translated = translated.replace(src_phrase, f" {glossary[src_phrase]} ")
        return " ".join(translated.split())

    def translate(
        self,
        text: str,
        source_language: LanguageCode | None = None,
    ) -> TranslationResult:
        """Translate non-English clinical text to English, preserving original_text."""
        lang: LanguageCode = source_language or detect_language(text).language

        if lang == "en":
            return TranslationResult(
                original_text=text,
                translated_text=text,
                source_language="en",
                backend="passthrough",
            )

        if self.backend == "glossary":
            return TranslationResult(
                original_text=text,
                translated_text=self._translate_glossary(text, lang),
                source_language=lang,
                backend="glossary",
            )

        if self.backend == "nllb" or (self.backend == "auto" and self.use_nllb):
            try:
                return TranslationResult(
                    original_text=text,
                    translated_text=self._translate_nllb(text, lang),
                    source_language=lang,
                    backend="nllb-200",
                )
            except Exception:
                if self.backend == "nllb":
                    raise

        if self.backend in ("auto", "deep-translator"):
            try:
                return TranslationResult(
                    original_text=text,
                    translated_text=self._translate_deep_translator(text, lang),
                    source_language=lang,
                    backend="deep-translator",
                )
            except Exception:
                if self.backend == "deep-translator":
                    raise

        return TranslationResult(
            original_text=text,
            translated_text=self._translate_glossary(text, lang),
            source_language=lang,
            backend="glossary",
        )


def translate_to_english(
    text: str,
    source_language: LanguageCode | None = None,
    backend: str = "auto",
) -> TranslationResult:
    """Convenience function to translate a clinical consultation to English."""
    return ClinicalTranslator(backend=backend).translate(text, source_language=source_language)
