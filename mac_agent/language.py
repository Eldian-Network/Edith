"""Multilingual conversation support for Edith (English, Hindi, Hinglish/Auto).

Single source of truth for:
- Normalizing user/LLM language requests (English, Hindi/हिंदी, Hinglish/Auto)
- Persisting active conversation language to config.yaml
- Mapping conversation language -> Whisper STT language & prompt guidance
- Detecting Devanagari script so TTS picks Kokoro neural Hindi (`hf_alpha`) vs English (`af_heart`)
- Instant regex detection for common voice language-switch requests
"""

from __future__ import annotations

import re
from typing import Any

from mac_agent.config import EdithConfig
from mac_agent.logging_setup import get_agent_logger

SUPPORTED_LANGUAGES = ("english", "hindi", "hinglish")

_LANGUAGE_ALIASES: dict[str, str] = {
    "en": "english",
    "eng": "english",
    "english": "english",
    "en-us": "english",
    "en-in": "english",
    "angrezi": "english",
    "angreji": "english",
    "अंग्रेजी": "english",
    "अंग्रेज़ी": "english",
    "इंग्लिश": "english",
    "hi": "hindi",
    "hin": "hindi",
    "hindi": "hindi",
    "hi-in": "hindi",
    "हिंदी": "hindi",
    "हिन्दी": "hindi",
    "hinglish": "hinglish",
    "auto": "hinglish",
    "bilingual": "hinglish",
    "mixed": "hinglish",
    "both": "hinglish",
    "हिंग्लिश": "hinglish",
    "दोनों": "hinglish",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Fast voice-switch regex patterns (English, Romanized Hindi, Devanagari)
_SWITCH_TO_HINDI_RE = re.compile(
    r"(?:"
    r"(?:switch|change|set)(?:\s+(?:the\s+)?language)?\s+to\s+hindi"
    r"|(?:speak|talk|reply|converse|chat)\s+(?:in|with)\s+hindi"
    r"|hindi\s+(?:mein|me|main)\s+(?:baat|bol|bolo|baat\s+karo|bolo\s+na|karo)"
    r"|हिंदी\s*(?:में|मे)\s*(?:बात|बोल|बोलो|करो)"
    r"|हिन्दी\s*(?:में|मे)\s*(?:बात|बोल|बोलो|करो)"
    r"|(?:भाषा|language)\s+(?:हिंदी|हिन्दी)\s+(?:करो|कर\s+दो|बदलो)"
    r")",
    re.IGNORECASE,
)

_SWITCH_TO_ENGLISH_RE = re.compile(
    r"(?:"
    r"(?:switch|change|set)(?:\s+(?:the\s+)?language)?\s+to\s+english"
    r"|(?:speak|talk|reply|converse|chat)\s+(?:in|with)\s+english"
    r"|(?:english|angrezi|angreji)\s+(?:mein|me|main)\s+(?:baat|bol|bolo|karo)"
    r"|(?:अंग्रेजी|अंग्रेज़ी|इंग्लिश)\s*(?:में|मे)\s*(?:बात|बोल|बोलो|करो)"
    r"|(?:भाषा|language)\s+(?:अंग्रेजी|अंग्रेज़ी|इंग्लिश)\s+(?:करो|कर\s+दो|बदलो)"
    r")",
    re.IGNORECASE,
)

_SWITCH_TO_HINGLISH_RE = re.compile(
    r"(?:"
    r"(?:switch|change|set)(?:\s+(?:the\s+)?language)?\s+to\s+(?:hinglish|auto|bilingual)"
    r"|(?:speak|talk|reply|converse|chat)\s+(?:in|with)\s+hinglish"
    r"|hinglish\s+(?:mein|me|main)\s+(?:baat|bol|bolo|karo)"
    r"|हिंग्लिश\s*(?:में|मे)\s*(?:बात|बोल|बोलो|करो)"
    r")",
    re.IGNORECASE,
)


def normalize_language(language: str | None) -> str:
    """Normalize a language label or alias into 'english', 'hindi', or 'hinglish'."""
    if not language:
        return "english"
    key = language.strip().lower()
    if key in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[key]
    raise ValueError(
        f"Unsupported language {language!r}. Supported languages: english, hindi, hinglish."
    )


def has_devanagari(text: str) -> bool:
    """Return True if text contains Hindi Devanagari Unicode characters."""
    return bool(_DEVANAGARI_RE.search(text or ""))


def get_conversation_language(config: EdithConfig) -> str:
    """Read the active conversation language from config.yaml (defaults to 'english')."""
    voice_cfg = config.raw.get("voice", {})
    raw_lang = voice_cfg.get("language")
    if raw_lang:
        try:
            return normalize_language(str(raw_lang))
        except ValueError:
            pass
    stt_lang = str(voice_cfg.get("stt_language") or "").strip().lower()
    if stt_lang == "hi":
        return "hindi"
    if stt_lang in ("", "auto", "none"):
        return "hinglish"
    return "english"


def get_stt_language_code(config: EdithConfig) -> str | None:
    """Return Whisper STT language code ('en', 'hi', or None for multilingual auto-detect)."""
    lang = get_conversation_language(config)
    if lang == "hindi":
        return "hi"
    if lang == "hinglish":
        return None
    # Explicit English mode
    return "en"


def set_conversation_language(
    config: EdithConfig,
    language: str,
    *,
    persist: bool = True,
) -> tuple[str, str]:
    """Switch Edith's conversation, STT, and TTS language, persisting to config.yaml.

    Returns `(canonical_language, confirmation_reply_in_that_language)`.
    """
    canonical = normalize_language(language)
    voice_cfg: dict[str, Any] = config.raw.setdefault("voice", {})
    voice_cfg["language"] = canonical

    if canonical == "hindi":
        voice_cfg["stt_language"] = "hi"
        # English-only Whisper models (.en) cannot transcribe Hindi -> switch to multilingual equivalent
        cur_model = str(voice_cfg.get("stt_model", "small"))
        if cur_model.endswith(".en"):
            voice_cfg["stt_model"] = cur_model[:-3] or "small"
        reply = "जी बिल्कुल! अब हम हिंदी में बात करेंगे। आप मुझसे कुछ भी पूछ सकते हैं।"
    elif canonical == "hinglish":
        voice_cfg["stt_language"] = "auto"
        cur_model = str(voice_cfg.get("stt_model", "small"))
        if cur_model.endswith(".en"):
            voice_cfg["stt_model"] = cur_model[:-3] or "small"
        reply = "ठीक है, Hinglish mode on है! अब आप हिंदी या English किसी में भी बात कर सकते हैं।"
    else:
        voice_cfg["stt_language"] = "en"
        reply = "Switched to English. I will now listen and speak in English."

    if persist:
        try:
            config.save()
        except Exception as exc:
            get_agent_logger().warning("Could not persist language change to config.yaml: %s", exc)

    get_agent_logger().info("Conversation language switched to '%s'.", canonical)
    return canonical, reply


def detect_language_switch_command(text: str) -> str | None:
    """Return 'hindi', 'english', or 'hinglish' if text is a direct language-switch command."""
    if not text or not text.strip():
        return None
    if _SWITCH_TO_HINGLISH_RE.search(text):
        return "hinglish"
    if _SWITCH_TO_HINDI_RE.search(text):
        return "hindi"
    if _SWITCH_TO_ENGLISH_RE.search(text):
        return "english"
    return None


def build_language_prompt_instruction(config: EdithConfig) -> str:
    """Return the system-prompt instruction governing Edith's conversation language."""
    lang = get_conversation_language(config)
    if lang == "hindi":
        return (
            "Conversation Language: HINDI (हिंदी).\n"
            "- ALWAYS write your final_answer replies in natural, polite, everyday conversational Hindi using Devanagari script (हिंदी), e.g. 'जी बिल्कुल, मैंने व्हाट्सएप खोल दिया है।'.\n"
            "- Keep JSON keys, tool names, file paths, and app names in English as required by the tool schemas, while writing the 'answer' field in Devanagari Hindi.\n"
            "- If the user asks to switch to English or Hinglish, call the `switch_language` tool immediately.\n"
        )
    if lang == "hinglish":
        return (
            "Conversation Language: HINGLISH / BILINGUAL (Hindi + English).\n"
            "- Match the user's language naturally: if they speak/write in Hindi or Hinglish, reply in natural conversational Hindi (Devanagari script so voice pronunciation sounds authentic); if they speak/write in English, reply in English.\n"
            "- Keep JSON keys, tool names, file paths, and app names in English.\n"
            "- If the user asks to switch strictly to Hindi or English, call the `switch_language` tool immediately.\n"
        )
    return (
        "Conversation Language: ENGLISH.\n"
        "- Reply in clear, concise English.\n"
        "- If the user asks to speak or switch to Hindi or Hinglish (e.g., 'Hindi mein baat karo', 'speak in Hindi', 'हिंदी में बात करो'), call the `switch_language` tool immediately.\n"
    )
