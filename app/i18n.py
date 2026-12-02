"""Offline EN/HI/OR translation catalog and localization helpers for the clinical dashboard."""

from __future__ import annotations

from typing import Any

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "hi", "or")

UI_LANGUAGE_OPTIONS: dict[str, str] = {
    "en": "English (en)",
    "hi": "हिन्दी (hi)",
    "or": "ଓଡ଼ିଆ (or)",
}

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "page_title": "Patient Message Checker (Clinical Sentiment & Urgency Dashboard)",
        "main_title": "Patient Message Checker (Healthcare E-Consultation Sentiment & Urgency)",
        "sidebar_title": "Settings (Clinical Workspace)",
        "ui_language_label": "Interface Language (UI Language)",
        "ui_language_help": (
            "Switch all dashboard text between English, Hindi, and Odia 100% offline."
        ),
        "checkpoint_dir_label": "Saved AI Model Folder (Model Checkpoint Directory)",
        "checkpoint_dir_help": (
            "Path to fine-tuned BioBERT checkpoint. Falls back to offline rules if missing."
        ),
        "checkpoint_detected": "AI model loaded (Checkpoint detected)",
        "checkpoint_missing_fallback": (
            "Using offline symptom rules "
            "(Offline rule-based fallback active — no checkpoint on disk)"
        ),
        "tab_live": "Check a Message (Live Analyzer)",
        "tab_samples": "Try Example Messages (Sample Explorer)",
        "tab_benchmarks": "Compare AI Models (Model Benchmarks)",
        "live_subheader": "Check a Patient Message (Live Consultation Analyzer)",
        "message_input_label": (
            "Patient Message — English, Hindi, or Odia (Patient E-Consultation Text)"
        ),
        "message_input_placeholder": (
            "Type or paste a patient message in English, Hindi, or Odia..."
        ),
        "analyze_button": "Check Message (Analyze Consultation)",
        "clear_button": "Clear Results",
        "confirm_clear_warning": (
            "Clear Results: Clear the current message text and analysis results?"
        ),
        "confirm_clear_yes": "Confirm Clear",
        "confirm_clear_no": "Cancel",
        "empty_input_warning": "Please enter a patient message before running the check.",
        "analyzing_spinner": (
            "Checking message tone, urgency, and word explanations (SHAP)..."
        ),
        "analysis_error": (
            "Unable to run analysis: verify that a model checkpoint or offline fallback "
            "is available and try again."
        ),
        "empty_state_title": "No message checked yet",
        "empty_state_body": (
            "Type or paste a patient message in English, Hindi, or Odia above—or pick one "
            "from <strong>Try Example Messages</strong>—then click "
            "<strong>Check Message (Analyze Consultation)</strong>."
        ),
        "detected_language_caption": (
            "Language Detected (Detected Language): **{lang_label}** | "
            "Translation Method (Translation Backend): `{backend}`"
        ),
        "original_text_header": "**Original Message (Original Text)**",
        "english_translation_header": "**English Translation**",
        "urgency_critical_title": "Urgent Attention Needed (Critical Triage)",
        "urgency_routine_title": "Needs Routine Attention (Non-Critical Triage)",
        "urgency_level_label": "Urgency Level (Label)",
        "urgency_score_label": "Urgency Score",
        "matched_red_flags_label": "Warning Signs Found (Matched Red Flags)",
        "matched_clinical_cues_label": "Symptoms Mentioned (Matched Clinical Cues)",
        "none_label": "None",
        "predicted_sentiment_heading": "### Message Tone (Predicted Sentiment): **{label}**",
        "calibration_note": (
            "Note: Adjusted from Neutral to Negative because active symptom cues were "
            "detected; raw model confidence scores are preserved below."
        ),
        "confidence_breakdown_caption": "Confidence Breakdown (Class Probabilities)",
        "no_checkpoint_fallback_info": (
            "No saved AI model (BioBERT checkpoint) was found on disk; urgency screening and "
            "translation ran using built-in offline clinical rules."
        ),
        "shap_heading": "### Why This Result Was Given (Token-Level SHAP Explanation)",
        "shap_summary_no_dominant": (
            "Why this was rated {label}: no single word dominated; "
            "the prediction reflects the overall phrasing."
        ),
        "shap_summary_both": (
            "Why this was rated {label}: driven by {supporting} "
            "(partially offset by {opposing})."
        ),
        "shap_summary_supporting_only": (
            "Why this was rated {label}: driven by {supporting}."
        ),
        "shap_summary_opposing_only": (
            "Why this was rated {label}: overall phrasing leaned {label} "
            "despite {opposing} pushing against it."
        ),
        "conjunction_and": "and",
        "shap_legend_supports": "Supports {label}",
        "shap_legend_opposes": "Opposes {label}",
        "shap_legend_neutral": "Neutral / low impact",
        "shap_no_tokens": "No tokens available.",
        "shap_chart_title": "Top Contributing Words ({label})",
        "shap_chart_xlabel": (
            "SHAP Contribution (+ Supports {label} / - Opposes {label})"
        ),
        "shap_raw_expander": "Technical View (Advanced: Raw SHAP Plot)",
        "shap_missing_checkpoint_info": (
            "Word-level explanations (SHAP token highlights) require a saved AI model "
            "(fine-tuned BioBERT checkpoint) at `{path}`."
        ),
        "sample_subheader": "Try Example Messages (Sample E-Consultation Explorer)",
        "sample_missing_csv": (
            "No sample consultations found at `data/sample/sample_consultations.csv`."
        ),
        "filter_language": "Language",
        "filter_sentiment": "Message Tone (Sentiment)",
        "filter_urgency": "Urgency Level (Urgency)",
        "filter_search": "Search message text (Search text)",
        "filter_all": "All",
        "sample_empty_filter_warning": (
            "No sample consultations match the current filters. Reset filters to view cases."
        ),
        "col_id": "id",
        "col_language": "language",
        "col_sentiment": "sentiment_label",
        "col_urgency": "urgency_label",
        "col_condition": "condition",
        "col_text": "text",
        "sample_select_label": (
            "Pick an example message to test (Select a sample case to load into Live Analyzer)"
        ),
        "sample_load_button": (
            "Use Selected Example (Load Selected Sample into Live Analyzer)"
        ),
        "sample_loaded_success": (
            "Loaded! Switch to the Check a Message (Live Analyzer) tab and click "
            "Check Message (Analyze Consultation)."
        ),
        "benchmark_subheader": (
            "How Our AI Models Compare (3-Model Benchmark Comparison)"
        ),
        "benchmark_missing_json": (
            "Model comparison metrics (`reports/benchmark_metrics.json`) have not been "
            "generated yet. Run `python scripts/run_benchmark.py` to compute BioBERT, "
            "Bio_ClinicalBERT, and RoBERTa-base metrics and plots."
        ),
        "col_model": "Model",
        "benchmark_roc_caption": "Accuracy vs. False Alarms (Overlaid ROC-AUC Curves)",
        "benchmark_cm_caption": "Prediction Breakdown (Confusion Matrices)",
        "label_negative": "Negative",
        "label_neutral": "Neutral",
        "label_positive": "Positive",
        "label_unknown": "Unknown",
        "label_critical": "Critical",
        "label_non_critical": "Non-Critical",
        "lang_en": "English (en)",
        "lang_hi": "Hindi (hi)",
        "lang_or": "Odia (or)",
        "voice_section_label": "Voice Input (Free Speech-to-Text)",
        "voice_language_label": "Spoken Language",
        "voice_audio_input_label": "Record symptom or feedback message (microphone)",
        "voice_transcribing_spinner": "Transcribing recorded voice message...",
        "voice_success_status": (
            "Voice transcribed via `{backend}`. Review or edit the message below before checking."
        ),
        "voice_empty_warning": (
            "No audio was detected in the recording. Please try speaking again "
            "or type your message."
        ),
        "voice_unintelligible_warning": (
            "Could not understand the speech clearly. Please speak closer to the mic "
            "or edit the text below."
        ),
        "voice_offline_unavailable_warning": (
            "Online speech recognition is unreachable and offline faster-whisper is not installed. "
            "Please type your message below or install faster-whisper for offline voice input."
        ),
        "voice_error_warning": (
            "Unable to transcribe the audio recording. Please try again or type your message below."
        ),
    },
    "hi": {
        "page_title": "रोगी संदेश जांचकर्ता (क्लिनिकल भावना एवं तात्कालिकता डैशबोर्ड)",
        "main_title": "रोगी संदेश जांचकर्ता (हेल्थकेयर ई-परामर्श भावना एवं तात्कालिकता)",
        "sidebar_title": "सेटिंग्स (क्लिनिकल कार्यक्षेत्र)",
        "ui_language_label": "इंटरफ़ेस भाषा (UI भाषा)",
        "ui_language_help": (
            "डैशबोर्ड के सभी पाठ को अंग्रेज़ी, हिन्दी और उड़िया के बीच 100% ऑफ़लाइन बदलें।"
        ),
        "checkpoint_dir_label": "सहेजा गया AI मॉडल फ़ोल्डर (मॉडल चेकपॉइंट निर्देशिका)",
        "checkpoint_dir_help": (
            "फ़ाइन-ट्यून किए गए BioBERT चेकपॉइंट का पथ। अनुपलब्ध होने पर ऑफ़लाइन नियमों का उपयोग होता है।"
        ),
        "checkpoint_detected": "AI मॉडल लोड हो गया (चेकपॉइंट मिला)",
        "checkpoint_missing_fallback": (
            "ऑफ़लाइन लक्षण नियमों का उपयोग हो रहा है "
            "(ऑफ़लाइन नियम-आधारित फ़ॉलबैक सक्रिय — डिस्क पर चेकपॉइंट नहीं मिला)"
        ),
        "tab_live": "संदेश जांचें (लाइव विश्लेषक)",
        "tab_samples": "उदाहरण संदेश देखें (नमूना एक्सप्लोरर)",
        "tab_benchmarks": "AI मॉडल की तुलना करें (मॉडल बेंचमार्क)",
        "live_subheader": "रोगी संदेश जांचें (लाइव परामर्श विश्लेषक)",
        "message_input_label": (
            "रोगी संदेश — अंग्रेज़ी, हिन्दी या उड़िया (रोगी ई-परामर्श पाठ)"
        ),
        "message_input_placeholder": (
            "अंग्रेज़ी, हिन्दी या उड़िया में रोगी का संदेश लिखें या पेस्ट करें..."
        ),
        "analyze_button": "संदेश जांचें (परामर्श विश्लेषण करें)",
        "clear_button": "परिणाम साफ़ करें",
        "confirm_clear_warning": (
            "परिणाम साफ़ करें: क्या वर्तमान संदेश पाठ और विश्लेषण परिणाम साफ़ करें?"
        ),
        "confirm_clear_yes": "साफ़ करने की पुष्टि करें",
        "confirm_clear_no": "रद्द करें",
        "empty_input_warning": "कृपया जांच चलाने से पहले रोगी का संदेश दर्ज करें।",
        "analyzing_spinner": (
            "संदेश का भाव, तात्कालिकता और शब्द-स्तरीय व्याख्या (SHAP) जांची जा रही है..."
        ),
        "analysis_error": (
            "विश्लेषण चलाने में असमर्थ: सुनिश्चित करें कि मॉडल चेकपॉइंट या ऑफ़लाइन "
            "फ़ॉलबैक उपलब्ध है और पुनः प्रयास करें।"
        ),
        "empty_state_title": "अभी तक कोई संदेश जांचा नहीं गया है",
        "empty_state_body": (
            "ऊपर अंग्रेज़ी, हिन्दी या उड़िया में रोगी का संदेश लिखें या पेस्ट करें—या "
            "<strong>उदाहरण संदेश देखें</strong> से कोई उदाहरण चुनें—फिर "
            "<strong>संदेश जांचें (परामर्श विश्लेषण करें)</strong> पर क्लिक करें।"
        ),
        "detected_language_caption": (
            "पहचानी गई भाषा: **{lang_label}** | अनुवाद विधि (बैकएंड): `{backend}`"
        ),
        "original_text_header": "**मूल संदेश (मूल पाठ)**",
        "english_translation_header": "**अंग्रेज़ी अनुवाद**",
        "urgency_critical_title": "तत्काल ध्यान आवश्यक (गंभीर ट्राइएज)",
        "urgency_routine_title": "सामान्य ध्यान आवश्यक (गैर-गंभीर ट्राइएज)",
        "urgency_level_label": "तात्कालिकता स्तर (लेबल)",
        "urgency_score_label": "तात्कालिकता स्कोर",
        "matched_red_flags_label": "चेतावनी संकेत मिले (खतरे के संकेत)",
        "matched_clinical_cues_label": "उल्लिखित लक्षण (क्लिनिकल संकेत)",
        "none_label": "कोई नहीं",
        "predicted_sentiment_heading": "### संदेश का भाव (अनुमानित भावना): **{label}**",
        "calibration_note": (
            "नोट: सक्रिय लक्षण संकेत मिलने के कारण इसे तटस्थ से नकारात्मक में समायोजित किया गया है; "
            "कच्चे मॉडल विश्वास स्कोर नीचे सुरक्षित रखे गए हैं।"
        ),
        "confidence_breakdown_caption": "विश्वास विवरण (श्रेणी संभावनाएँ)",
        "no_checkpoint_fallback_info": (
            "डिस्क पर कोई सहेजा गया AI मॉडल (BioBERT चेकपॉइंट) नहीं मिला; तात्कालिकता जांच और "
            "अनुवाद अंतर्निहित ऑफ़लाइन क्लिनिकल नियमों का उपयोग करके चलाया गया।"
        ),
        "shap_heading": "### यह परिणाम क्यों दिया गया (टोकन-स्तरीय SHAP व्याख्या)",
        "shap_summary_no_dominant": (
            "इसे {label} क्यों आंका गया: कोई एक शब्द प्रमुख नहीं था; "
            "अनुमान समग्र वाक्य-रचना को दर्शाता है।"
        ),
        "shap_summary_both": (
            "इसे {label} क्यों आंका गया: {supporting} के कारण "
            "(जिसे {opposing} ने आंशिक रूप से संतुलित किया)।"
        ),
        "shap_summary_supporting_only": (
            "इसे {label} क्यों आंका गया: मुख्य रूप से {supporting} के कारण।"
        ),
        "shap_summary_opposing_only": (
            "इसे {label} क्यों आंका गया: {opposing} के विपरीत प्रभाव के बावजूद "
            "समग्र भाव {label} की ओर झुका रहा।"
        ),
        "conjunction_and": "और",
        "shap_legend_supports": "{label} का समर्थन करता है",
        "shap_legend_opposes": "{label} का विरोध करता है",
        "shap_legend_neutral": "तटस्थ / कम प्रभाव",
        "shap_no_tokens": "कोई टोकन उपलब्ध नहीं है।",
        "shap_chart_title": "प्रमुख योगदान देने वाले शब्द ({label})",
        "shap_chart_xlabel": (
            "SHAP योगदान (+ {label} का समर्थन / - {label} का विरोध)"
        ),
        "shap_raw_expander": "तकनीकी दृश्य (उन्नत: रॉ SHAP प्लॉट)",
        "shap_missing_checkpoint_info": (
            "शब्द-स्तरीय व्याख्या (SHAP टोकन हाइलाइट्स) के लिए `{path}` पर सहेजे गए "
            "AI मॉडल (फ़ाइन-ट्यून BioBERT चेकपॉइंट) की आवश्यकता है।"
        ),
        "sample_subheader": "उदाहरण संदेश देखें (नमूना ई-परामर्श एक्सप्लोरर)",
        "sample_missing_csv": (
            "`data/sample/sample_consultations.csv` पर कोई नमूना परामर्श नहीं मिला।"
        ),
        "filter_language": "भाषा",
        "filter_sentiment": "संदेश का भाव (भावना)",
        "filter_urgency": "तात्कालिकता स्तर (तात्कालिकता)",
        "filter_search": "संदेश पाठ खोजें (खोज पाठ)",
        "filter_all": "सभी",
        "sample_empty_filter_warning": (
            "वर्तमान फ़िल्टर से कोई नमूना परामर्श मेल नहीं खाता। मामले देखने के लिए फ़िल्टर रीसेट करें।"
        ),
        "col_id": "आईडी",
        "col_language": "भाषा",
        "col_sentiment": "भावना",
        "col_urgency": "तात्कालिकता",
        "col_condition": "स्थिति",
        "col_text": "संदेश पाठ",
        "sample_select_label": (
            "परीक्षण के लिए एक उदाहरण संदेश चुनें (लाइव विश्लेषक में लोड करने हेतु मामला चुनें)"
        ),
        "sample_load_button": (
            "चयनित उदाहरण का उपयोग करें (चयनित नमूना लाइव विश्लेषक में लोड करें)"
        ),
        "sample_loaded_success": (
            "लोड हो गया! संदेश जांचें (लाइव विश्लेषक) टैब पर जाएं और "
            "संदेश जांचें (परामर्श विश्लेषण करें) पर क्लिक करें।"
        ),
        "benchmark_subheader": "हमारे AI मॉडल की तुलना (3-मॉडल बेंचमार्क तुलना)",
        "benchmark_missing_json": (
            "मॉडल तुलना मेट्रिक्स (`reports/benchmark_metrics.json`) अभी तक उत्पन्न नहीं हुए हैं। "
            "BioBERT, Bio_ClinicalBERT और RoBERTa-base मेट्रिक्स तथा प्लॉट बनाने के लिए "
            "`python scripts/run_benchmark.py` चलाएं।"
        ),
        "col_model": "मॉडल",
        "benchmark_roc_caption": "सटीकता बनाम गलत अलार्म (ओवरलेड ROC-AUC वक्र)",
        "benchmark_cm_caption": "अनुमान विवरण (कन्फ़्यूज़न मैट्रिक्स)",
        "label_negative": "नकारात्मक",
        "label_neutral": "तटस्थ",
        "label_positive": "सकारात्मक",
        "label_unknown": "अज्ञात",
        "label_critical": "गंभीर",
        "label_non_critical": "गैर-गंभीर",
        "lang_en": "अंग्रेज़ी (en)",
        "lang_hi": "हिन्दी (hi)",
        "lang_or": "उड़िया (or)",
        "voice_section_label": "वॉइस इनपुट (निःशुल्क स्पीच-टू-टेक्स्ट)",
        "voice_language_label": "बोली जाने वाली भाषा",
        "voice_audio_input_label": "लक्षण या फ़ीडबैक संदेश रिकॉर्ड करें (माइक्रोफ़ोन)",
        "voice_transcribing_spinner": "रिकॉर्ड किए गए वॉइस संदेश को टेक्स्ट में बदला जा रहा है...",
        "voice_success_status": (
            "`{backend}` के माध्यम से आवाज़ को टेक्स्ट में बदला गया। "
            "जांच से पहले नीचे संदेश की समीक्षा या संपादन करें।"
        ),
        "voice_empty_warning": (
            "रिकॉर्डिंग में कोई आवाज़ नहीं मिली। कृपया फिर से बोलें या अपना संदेश टाइप करें।"
        ),
        "voice_unintelligible_warning": (
            "बोली गई बात स्पष्ट रूप से समझ नहीं आई। कृपया माइक के पास बोलें या नीचे टेक्स्ट संपादित करें।"
        ),
        "voice_offline_unavailable_warning": (
            "ऑनलाइन स्पीच पहचान उपलब्ध नहीं है और ऑफ़लाइन faster-whisper इंस्टॉल नहीं है। "
            "कृपया नीचे अपना संदेश टाइप करें या ऑफ़लाइन वॉइस इनपुट के लिए faster-whisper इंस्टॉल करें।"
        ),
        "voice_error_warning": (
            "ऑडियो रिकॉर्डिंग को टेक्स्ट में बदलने में असमर्थ। कृपया पुनः प्रयास करें या नीचे संदेश टाइप करें।"
        ),
    },
    "or": {
        "page_title": "ରୋଗୀ ସନ୍ଦେଶ ଯାଞ୍ଚକାରୀ (କ୍ଲିନିକାଲ୍ ଭାବନା ଏବଂ ଜରୁରୀକାଳୀନ ଡ୍ୟାଶବୋର୍ଡ)",
        "main_title": "ରୋଗୀ ସନ୍ଦେଶ ଯାଞ୍ଚକାରୀ (ସ୍ୱାସ୍ଥ୍ୟସେବା ଇ-ପରାମର୍ଶ ଭାବନା ଏବଂ ଜରୁରୀକାଳୀନତା)",
        "sidebar_title": "ସେଟିଂସ୍ (କ୍ଲିନିକାଲ୍ କାର୍ଯ୍ୟକ୍ଷେତ୍ର)",
        "ui_language_label": "ଇଣ୍ଟରଫେସ୍ ଭାଷା (UI ଭାଷା)",
        "ui_language_help": (
            "ଡ୍ୟାଶବୋର୍ଡର ସମସ୍ତ ଲେଖାକୁ ଇଂରାଜୀ, ହିନ୍ଦୀ ଏବଂ ଓଡ଼ିଆ ମଧ୍ୟରେ 100% ଅଫଲାଇନ୍ ବଦଳାନ୍ତୁ।"
        ),
        "checkpoint_dir_label": "ସଂରକ୍ଷିତ AI ମଡେଲ୍ ଫୋଲ୍ଡର୍ (ମଡେଲ୍ ଚେକପଏଣ୍ଟ ଡିରେକ୍ଟୋରୀ)",
        "checkpoint_dir_help": (
            "ଫାଇନ୍-ଟ୍ୟୁନ୍ ହୋଇଥିବା BioBERT ଚେକପଏଣ୍ଟର ପଥ। ନଥିଲେ ଅଫଲାଇନ୍ ନିୟମ ବ୍ୟବହୃତ ହୁଏ।"
        ),
        "checkpoint_detected": "AI ମଡେଲ୍ ଲୋଡ୍ ହୋଇଛି (ଚେକପଏଣ୍ଟ ଚିହ୍ନଟ)",
        "checkpoint_missing_fallback": (
            "ଅଫଲାଇନ୍ ଲକ୍ଷଣ ନିୟମ ବ୍ୟବହାର କରାଯାଉଛି "
            "(ଅଫଲାଇନ୍ ନିୟମ-ଆଧାରିତ ଫଲବ୍ୟାକ୍ ସକ୍ରିୟ — ଡିସ୍କରେ ଚେକପଏଣ୍ଟ ନାହିଁ)"
        ),
        "tab_live": "ସନ୍ଦେଶ ଯାଞ୍ଚ କରନ୍ତୁ (ଲାଇଭ୍ ବିଶ୍ଳେଷକ)",
        "tab_samples": "ଉଦାହରଣ ସନ୍ଦେଶ ଦେଖନ୍ତୁ (ନମୁନା ଏକ୍ସପ୍ଲୋରର୍)",
        "tab_benchmarks": "AI ମଡେଲ୍ ତୁଳନା କରନ୍ତୁ (ମଡେଲ୍ ବେଞ୍ଚମାର୍କ)",
        "live_subheader": "ରୋଗୀ ସନ୍ଦେଶ ଯାଞ୍ଚ କରନ୍ତୁ (ଲାଇଭ୍ ପରାମର୍ଶ ବିଶ୍ଳେଷକ)",
        "message_input_label": (
            "ରୋଗୀ ସନ୍ଦେଶ — ଇଂରାଜୀ, ହିନ୍ଦୀ କିମ୍ବା ଓଡ଼ିଆ (ରୋଗୀ ଇ-ପରାମର୍ଶ ପାଠ୍ୟ)"
        ),
        "message_input_placeholder": (
            "ଇଂରାଜୀ, ହିନ୍ଦୀ କିମ୍ବା ଓଡ଼ିଆରେ ରୋଗୀଙ୍କ ସନ୍ଦେଶ ଲେଖନ୍ତୁ କିମ୍ବା ପେଷ୍ଟ କରନ୍ତୁ..."
        ),
        "analyze_button": "ସନ୍ଦେଶ ଯାଞ୍ଚ କରନ୍ତୁ (ପରାମର୍ଶ ବିଶ୍ଳେଷଣ)",
        "clear_button": "ଫଳାଫଳ ସଫା କରନ୍ତୁ",
        "confirm_clear_warning": (
            "ଫଳାଫଳ ସଫା କରନ୍ତୁ: ବର୍ତ୍ତମାନର ସନ୍ଦେଶ ପାଠ୍ୟ ଏବଂ ବିଶ୍ଳେଷଣ ଫଳାଫଳ ସଫା କରିବେ କି?"
        ),
        "confirm_clear_yes": "ସଫା କରିବା ନିଶ୍ଚିତ କରନ୍ତୁ",
        "confirm_clear_no": "ବାତିଲ୍ କରନ୍ତୁ",
        "empty_input_warning": "ଯାଞ୍ଚ ଚଳାଇବା ପୂର୍ବରୁ ଦୟାକରି ଏକ ରୋଗୀ ସନ୍ଦେଶ ଲେଖନ୍ତୁ।",
        "analyzing_spinner": (
            "ସନ୍ଦେଶର ଭାବନା, ଜରୁରୀକାଳୀନତା ଏବଂ ଶବ୍ଦ-ସ୍ତରୀୟ ବ୍ୟାଖ୍ୟା (SHAP) ଯାଞ୍ଚ ହେଉଛି..."
        ),
        "analysis_error": (
            "ବିଶ୍ଳେଷଣ ଚଳାଇବାରେ ଅସମର୍ଥ: ମଡେଲ୍ ଚେକପଏଣ୍ଟ କିମ୍ବା ଅଫଲାଇନ୍ ଫଲବ୍ୟାକ୍ "
            "ଉପଲବ୍ଧ ଅଛି କି ନାହିଁ ଯାଞ୍ଚ କରି ପୁଣି ଚେଷ୍ଟା କରନ୍ତୁ।"
        ),
        "empty_state_title": "ଏପର୍ଯ୍ୟନ୍ତ କୌଣସି ସନ୍ଦେଶ ଯାଞ୍ଚ ହୋଇନାହିଁ",
        "empty_state_body": (
            "ଉପରେ ଇଂରାଜୀ, ହିନ୍ଦୀ କିମ୍ବା ଓଡ଼ିଆରେ ରୋଗୀଙ୍କ ସନ୍ଦେଶ ଲେଖନ୍ତୁ କିମ୍ବା ପେଷ୍ଟ କରନ୍ତୁ—"
            "କିମ୍ବା <strong>ଉଦାହରଣ ସନ୍ଦେଶ ଦେଖନ୍ତୁ</strong> ରୁ ଗୋଟିଏ ବାଛନ୍ତୁ—ତାପରେ "
            "<strong>ସନ୍ଦେଶ ଯାଞ୍ଚ କରନ୍ତୁ (ପରାମର୍ଶ ବିଶ୍ଳେଷଣ)</strong> କ୍ଲିକ୍ କରନ୍ତୁ।"
        ),
        "detected_language_caption": (
            "ଚିହ୍ନଟ ଭାଷା: **{lang_label}** | ଅନୁବାଦ ପଦ୍ଧତି (ବ୍ୟାକଏଣ୍ଡ): `{backend}`"
        ),
        "original_text_header": "**ମୂଳ ସନ୍ଦେଶ (ମୂଳ ପାଠ୍ୟ)**",
        "english_translation_header": "**ଇଂରାଜୀ ଅନୁବାଦ**",
        "urgency_critical_title": "ତୁରନ୍ତ ଧ୍ୟାନ ଆବଶ୍ୟକ (ଗୁରୁତର ଟ୍ରାଇଏଜ୍)",
        "urgency_routine_title": "ସାଧାରଣ ଧ୍ୟାନ ଆବଶ୍ୟକ (ଅଣ-ଗୁରୁତର ଟ୍ରାଇଏଜ୍)",
        "urgency_level_label": "ଜରୁରୀକାଳୀନ ସ୍ତର (ଲେବଲ୍)",
        "urgency_score_label": "ଜରୁରୀକାଳୀନ ସ୍କୋର୍",
        "matched_red_flags_label": "ସତର୍କତା ସଙ୍କେତ ମିଳିଲା (ବିପଦ ସଙ୍କେତ)",
        "matched_clinical_cues_label": "ଉଲ୍ଲିଖିତ ଲକ୍ଷଣ (କ୍ଲିନିକାଲ୍ ସଙ୍କେତ)",
        "none_label": "କିଛି ନାହିଁ",
        "predicted_sentiment_heading": "### ସନ୍ଦେଶର ଭାବନା (ଅନୁମାନିତ ଭାବନା): **{label}**",
        "calibration_note": (
            "ଟିପ୍ପଣୀ: ସକ୍ରିୟ ଲକ୍ଷଣ ସଙ୍କେତ ଚିହ୍ନଟ ହୋଇଥିବାରୁ ଏହାକୁ ନିରପେକ୍ଷରୁ ନକାରାତ୍ମକକୁ "
            "ସଂଶୋଧନ କରାଯାଇଛି; ମୂଳ ମଡେଲ୍ ବିଶ୍ୱାସ ସ୍କୋର୍ ତଳେ ସଂରକ୍ଷିତ ଅଛି।"
        ),
        "confidence_breakdown_caption": "ବିଶ୍ୱାସ ବିବରଣୀ (ଶ୍ରେଣୀ ସମ୍ଭାବନା)",
        "no_checkpoint_fallback_info": (
            "ଡିସ୍କରେ କୌଣସି ସଂରକ୍ଷିତ AI ମଡେଲ୍ (BioBERT ଚେକପଏଣ୍ଟ) ମିଳିଲା ନାହିଁ; ଜରୁରୀକାଳୀନ ଯାଞ୍ଚ "
            "ଏବଂ ଅନୁବାଦ ଅନ୍ତର୍ନିହିତ ଅଫଲାଇନ୍ କ୍ଲିନିକାଲ୍ ନିୟମ ବ୍ୟବହାର କରି ଚାଲିଲା।"
        ),
        "shap_heading": "### ଏହି ଫଳାଫଳ କାହିଁକି ଦିଆଗଲା (ଟୋକେନ୍-ସ୍ତରୀୟ SHAP ବ୍ୟାଖ୍ୟା)",
        "shap_summary_no_dominant": (
            "ଏହାକୁ {label} କାହିଁକି ମୂଲ୍ୟାଙ୍କନ କରାଗଲା: କୌଣସି ଗୋଟିଏ ଶବ୍ଦ ପ୍ରଧାନ ନଥିଲା; "
            "ଅନୁମାନ ସାମଗ୍ରିକ ବାକ୍ୟ ଗଠନକୁ ପ୍ରତିଫଳିତ କରେ।"
        ),
        "shap_summary_both": (
            "ଏହାକୁ {label} କାହିଁକି ମୂଲ୍ୟାଙ୍କନ କରାଗଲା: {supporting} ଦ୍ୱାରା ପ୍ରଭାବିତ "
            "({opposing} ଦ୍ୱାରା ଆଂଶିକ ଭାବରେ ସନ୍ତୁଳିତ)।"
        ),
        "shap_summary_supporting_only": (
            "ଏହାକୁ {label} କାହିଁକି ମୂଲ୍ୟାଙ୍କନ କରାଗଲା: ମୁଖ୍ୟତଃ {supporting} ଦ୍ୱାରା ପ୍ରଭାବିତ।"
        ),
        "shap_summary_opposing_only": (
            "ଏହାକୁ {label} କାହିଁକି ମୂଲ୍ୟାଙ୍କନ କରାଗଲା: {opposing} ବିପରୀତ ପ୍ରଭାବ ସତ୍ତ୍ୱେ "
            "ସାମଗ୍ରିକ ଭାବନା {label} ଆଡ଼କୁ ଢଳିଥିଲା।"
        ),
        "conjunction_and": "ଏବଂ",
        "shap_legend_supports": "{label} କୁ ସମର୍ଥନ କରେ",
        "shap_legend_opposes": "{label} କୁ ବିରୋଧ କରେ",
        "shap_legend_neutral": "ନିରପେକ୍ଷ / କମ୍ ପ୍ରଭାବ",
        "shap_no_tokens": "କୌଣସି ଟୋକେନ୍ ଉପଲବ୍ଧ ନାହିଁ।",
        "shap_chart_title": "ପ୍ରମୁଖ ଅବଦାନକାରୀ ଶବ୍ଦ ({label})",
        "shap_chart_xlabel": (
            "SHAP ଅବଦାନ (+ {label} କୁ ସମର୍ଥନ / - {label} କୁ ବିରୋଧ)"
        ),
        "shap_raw_expander": "ଯାନ୍ତ୍ରିକ ଦୃଶ୍ୟ (ଉନ୍ନତ: ର SHAP ପ୍ଲଟ୍)",
        "shap_missing_checkpoint_info": (
            "ଶବ୍ଦ-ସ୍ତରୀୟ ବ୍ୟାଖ୍ୟା (SHAP ଟୋକେନ୍ ହାଇଲାଇଟ୍) ପାଇଁ `{path}` ରେ ଏକ ସଂରକ୍ଷିତ "
            "AI ମଡେଲ୍ (ଫାଇନ୍-ଟ୍ୟୁନ୍ BioBERT ଚେକପଏଣ୍ଟ) ଆବଶ୍ୟକ।"
        ),
        "sample_subheader": "ଉଦାହରଣ ସନ୍ଦେଶ ଦେଖନ୍ତୁ (ନମୁନା ଇ-ପରାମର୍ଶ ଏକ୍ସପ୍ଲୋରର୍)",
        "sample_missing_csv": (
            "`data/sample/sample_consultations.csv` ରେ କୌଣସି ନମୁନା ପରାମର୍ଶ ମିଳିଲା ନାହିଁ।"
        ),
        "filter_language": "ଭାଷା",
        "filter_sentiment": "ସନ୍ଦେଶର ଭାବନା (ଭାବନା)",
        "filter_urgency": "ଜରୁରୀକାଳୀନ ସ୍ତର (ଜରୁରୀକାଳୀନତା)",
        "filter_search": "ସନ୍ଦେଶ ପାଠ୍ୟ ଖୋଜନ୍ତୁ (ଖୋଜ ପାଠ୍ୟ)",
        "filter_all": "ସମସ୍ତ",
        "sample_empty_filter_warning": (
            "ବର୍ତ୍ତମାନର ଫିଲ୍ଟର ସହିତ କୌଣସି ନମୁନା ପରାମର୍ଶ ମେଳ ଖାଉନାହିଁ। ମାମଲା ଦେଖିବାକୁ ଫିଲ୍ଟର ରିସେଟ୍ କରନ୍ତୁ।"
        ),
        "col_id": "ଆଇଡି",
        "col_language": "ଭାଷା",
        "col_sentiment": "ଭାବନା",
        "col_urgency": "ଜରୁରୀକାଳୀନତା",
        "col_condition": "ଅବସ୍ଥା",
        "col_text": "ସନ୍ଦେଶ ପାଠ୍ୟ",
        "sample_select_label": (
            "ପରୀକ୍ଷା ପାଇଁ ଏକ ଉଦାହରଣ ସନ୍ଦେଶ ବାଛନ୍ତୁ (ଲାଇଭ୍ ବିଶ୍ଳେଷକରେ ଲୋଡ୍ କରିବାକୁ ମାମଲା ବାଛନ୍ତୁ)"
        ),
        "sample_load_button": (
            "ବଚ୍ଛିତ ଉଦାହରଣ ବ୍ୟବହାର କରନ୍ତୁ (ବଚ୍ଛିତ ନମୁନା ଲାଇଭ୍ ବିଶ୍ଳେଷକରେ ଲୋଡ୍ କରନ୍ତୁ)"
        ),
        "sample_loaded_success": (
            "ଲୋଡ୍ ହୋଇଗଲା! ସନ୍ଦେଶ ଯାଞ୍ଚ କରନ୍ତୁ (ଲାଇଭ୍ ବିଶ୍ଳେଷକ) ଟ୍ୟାବକୁ ଯାଆନ୍ତୁ ଏବଂ "
            "ସନ୍ଦେଶ ଯାଞ୍ଚ କରନ୍ତୁ (ପରାମର୍ଶ ବିଶ୍ଳେଷଣ) କ୍ଲିକ୍ କରନ୍ତୁ।"
        ),
        "benchmark_subheader": "ଆମ AI ମଡେଲଗୁଡ଼ିକର ତୁଳନା (3-ମଡେଲ୍ ବେଞ୍ଚମାର୍କ ତୁଳନା)",
        "benchmark_missing_json": (
            "ମଡେଲ୍ ତୁଳନା ମେଟ୍ରିକ୍ସ (`reports/benchmark_metrics.json`) ଏପର୍ଯ୍ୟନ୍ତ ସୃଷ୍ଟି ହୋଇନାହିଁ। "
            "BioBERT, Bio_ClinicalBERT ଏବଂ RoBERTa-base ମେଟ୍ରିକ୍ସ ଓ ପ୍ଲଟ୍ ଗଣନା କରିବାକୁ "
            "`python scripts/run_benchmark.py` ଚଲାନ୍ତୁ।"
        ),
        "col_model": "ମଡେଲ୍",
        "benchmark_roc_caption": "ସଠିକତା ବନାମ ଭୁଲ୍ ସତର୍କତା (ଓଭରଲେଡ୍ ROC-AUC ବକ୍ର)",
        "benchmark_cm_caption": "ଅନୁମାନ ବିବରଣୀ (କନଫ୍ୟୁଜନ୍ ମ୍ୟାଟ୍ରିକ୍ସ)",
        "label_negative": "ନକାରାତ୍ମକ",
        "label_neutral": "ନିରପେକ୍ଷ",
        "label_positive": "ସକାରାତ୍ମକ",
        "label_unknown": "ଅଜଣା",
        "label_critical": "ଗୁରୁତର",
        "label_non_critical": "ଅଣ-ଗୁରୁତର",
        "lang_en": "ଇଂରାଜୀ (en)",
        "lang_hi": "ହିନ୍ଦୀ (hi)",
        "lang_or": "ଓଡ଼ିଆ (or)",
        "voice_section_label": "ଭଏସ୍ ଇନପୁଟ୍ (ମାଗଣା ସ୍ପିଚ୍-ଟୁ-ଟେକ୍ସଟ୍)",
        "voice_language_label": "କଥିତ ଭାଷା",
        "voice_audio_input_label": "ଲକ୍ଷଣ କିମ୍ବା ମତାମତ ସନ୍ଦେଶ ରେକର୍ଡ କରନ୍ତୁ (ମାଇକ୍ରୋଫୋନ୍)",
        "voice_transcribing_spinner": "ରେକର୍ଡ ହୋଇଥିବା ଭଏସ୍ ସନ୍ଦେଶକୁ ଲେଖାରେ ପରିଣତ କରାଯାଉଛି...",
        "voice_success_status": (
            "`{backend}` ମାଧ୍ୟମରେ ଭଏସ୍ ଟ୍ରାନ୍ସକ୍ରାଇବ୍ ହୋଇଛି। ଯାଞ୍ଚ କରିବା ପୂର୍ବରୁ ତଳେ ସନ୍ଦେଶ ସମୀକ୍ଷା କିମ୍ବା ସଂଶୋଧନ କରନ୍ତୁ।"
        ),
        "voice_empty_warning": (
            "ରେକର୍ଡିଂରେ କୌଣସି ଶବ୍ଦ ଚିହ୍ନଟ ହେଲା ନାହିଁ। ଦୟାକରି ପୁଣି କୁହନ୍ତୁ କିମ୍ବା ଆପଣଙ୍କ ସନ୍ଦେଶ ଟାଇପ୍ କରନ୍ତୁ।"
        ),
        "voice_unintelligible_warning": (
            "କଥା ସ୍ପଷ୍ଟ ଭାବରେ ବୁଝିହେଲା ନାହିଁ। ଦୟାକରି ମାଇକ୍ ନିକଟରେ କୁହନ୍ତୁ କିମ୍ବା ତଳେ ଲେଖା ସଂଶୋଧନ କରନ୍ତୁ।"
        ),
        "voice_offline_unavailable_warning": (
            "ଅନଲାଇନ୍ ସ୍ପିଚ୍ ଚିହ୍ନଟ ଉପଲବ୍ଧ ନାହିଁ ଏବଂ ଅଫଲାଇନ୍ faster-whisper ଇନଷ୍ଟଲ୍ ହୋଇନାହିଁ। "
            "ଦୟାକରି ତଳେ ସନ୍ଦେଶ ଟାଇପ୍ କରନ୍ତୁ କିମ୍ବା ଅଫଲାଇନ୍ ଭଏସ୍ ଇନପୁଟ୍ ପାଇଁ faster-whisper ଇନଷ୍ଟଲ୍ କରନ୍ତୁ।"
        ),
        "voice_error_warning": (
            "ଅଡିଓ ରେକର୍ଡିଂକୁ ଲେଖାରେ ପରିଣତ କରିବାରେ ଅସମର୍ଥ। ଦୟାକରି ପୁଣି ଚେଷ୍ଟା କରନ୍ତୁ କିମ୍ବା ତଳେ ସନ୍ଦେଶ ଟାଇପ୍ କରନ୍ତୁ।"
        ),
    },
}

_LABEL_KEY_MAP: dict[str, str] = {
    "negative": "label_negative",
    "neutral": "label_neutral",
    "positive": "label_positive",
    "unknown": "label_unknown",
    "critical": "label_critical",
    "non-critical": "label_non_critical",
    "en": "lang_en",
    "hi": "lang_hi",
    "or": "lang_or",
    "all": "filter_all",
}


def t(key: str, lang: str = "en", **kwargs: Any) -> str:
    """Look up a localized UI string for `lang`, falling back to English."""
    catalog = TRANSLATIONS.get(lang, TRANSLATIONS["en"])
    template = catalog.get(key) or TRANSLATIONS["en"].get(key, key)
    if kwargs:
        return template.format(**kwargs)
    return template


def translate_label(value: str, lang: str = "en") -> str:
    """Translate semantic labels (sentiment, urgency, language code, All) into `lang`."""
    normalized = str(value).strip()
    mapped_key = _LABEL_KEY_MAP.get(normalized.lower())
    if mapped_key is None:
        return normalized
    return t(mapped_key, lang)


def shap_summary_templates(lang: str = "en") -> dict[str, str]:
    """Return localized SHAP plain-language summary templates."""
    return {
        "no_dominant": t("shap_summary_no_dominant", lang),
        "both": t("shap_summary_both", lang),
        "supporting_only": t("shap_summary_supporting_only", lang),
        "opposing_only": t("shap_summary_opposing_only", lang),
    }


def shap_legend_labels(lang: str = "en") -> dict[str, str]:
    """Return localized SHAP token highlight legend labels."""
    return {
        "supports": t("shap_legend_supports", lang),
        "opposes": t("shap_legend_opposes", lang),
        "neutral": t("shap_legend_neutral", lang),
        "no_tokens": t("shap_no_tokens", lang),
    }
