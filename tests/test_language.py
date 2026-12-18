"""Tests for multilingual Hindi / English / Hinglish conversation & live switching."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from mac_agent.agent import Agent, build_default_agent
from mac_agent.config import load_config
from mac_agent.language import (
    build_language_prompt_instruction,
    detect_language_switch_command,
    get_conversation_language,
    get_stt_language_code,
    has_devanagari,
    normalize_language,
    set_conversation_language,
)
from mac_agent.menubar import MenuBarController
from mac_agent.voice import (
    HandsFreeVoiceLoop,
    LocalSTT,
    VoiceAssistant,
    WakeWordDetector,
    _is_whisper_hallucination,
    speak_text,
)


def _make_config(tmp_path: Path, lang: str = "english", stt_model: str = "small.en"):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "agent": {"name": "Edith", "wake_phrase": "Hey Edith", "mode": "normal", "dry_run": False, "max_steps": 5},
                "ollama": {"base_url": "http://127.0.0.1:11434", "model": "qwen2.5:7b", "temperature": 0.2},
                "logging": {"dir": "logs", "max_bytes": 1048576, "backup_count": 2},
                "timeouts": {"model_seconds": 30, "shell_seconds": 10, "ssh_seconds": 10, "stt_seconds": 10, "screen_control_seconds": 10},
                "safety": {"require_touch_id": True, "trash_backup_dir": "trash_backup", "pid_dir": ".pids"},
                "voice": {
                    "language": lang,
                    "stt_model": stt_model,
                    "stt_language": "en",
                    "tts_engine": "say",
                    "tts_voice": "Samantha",
                    "hindi_tts_voice": "Lekha",
                    "kokoro_voice": "af_heart",
                    "hindi_kokoro_voice": "hf_alpha",
                },
            }
        ),
        encoding="utf-8",
    )
    return load_config(cfg_path)


def test_normalize_and_switch_language_persists_and_upgrades_stt_model(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, lang="english", stt_model="small.en")
    assert get_conversation_language(cfg) == "english"
    assert get_stt_language_code(cfg) == "en"

    canonical, reply = set_conversation_language(cfg, "हिंदी")
    assert canonical == "hindi"
    assert has_devanagari(reply)
    assert cfg.raw["voice"]["stt_language"] == "hi"
    # .en-only Whisper model is automatically upgraded to multilingual 'small'
    assert cfg.raw["voice"]["stt_model"] == "small"
    assert get_stt_language_code(cfg) == "hi"

    canonical2, reply2 = set_conversation_language(cfg, "hinglish")
    assert canonical2 == "hinglish"
    assert get_stt_language_code(cfg) is None
    assert "Hinglish" in reply2

    canonical3, reply3 = set_conversation_language(cfg, "english")
    assert canonical3 == "english"
    assert get_stt_language_code(cfg) == "en"
    assert "English" in reply3

    with pytest.raises(ValueError):
        normalize_language("klingon")


def test_detect_language_switch_commands_english_hindi_hinglish() -> None:
    assert detect_language_switch_command("switch to Hindi") == "hindi"
    assert detect_language_switch_command("Hindi mein baat karo") == "hindi"
    assert detect_language_switch_command("हिंदी में बात करो") == "hindi"
    assert detect_language_switch_command("speak in English please") == "english"
    assert detect_language_switch_command("English mein baat karo") == "english"
    assert detect_language_switch_command("अंग्रेजी में बात करो") == "english"
    assert detect_language_switch_command("switch to Hinglish") == "hinglish"
    assert detect_language_switch_command("Hinglish mein baat karo") == "hinglish"
    assert detect_language_switch_command("open WhatsApp and message Mom") is None


def test_hindi_wake_words_and_hallucination_guard(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, lang="hindi")
    det = WakeWordDetector(cfg)

    assert det.is_wake_word_only("हे एडिथ")
    assert det.is_wake_word_only("एडिथ")
    assert det.extract_command_from_transcript("हे एडिथ हिंदी में बात करो") == "हिंदी में बात करो"
    assert det.extract_command_from_transcript("एडिथ व्हाट्सएप खोलो") == "व्हाट्सएप खोलो"

    # Devanagari transcripts must NEVER be dropped as empty hallucinations
    assert not _is_whisper_hallucination("नमस्ते एडिथ")
    assert not _is_whisper_hallucination("बैटरी कितनी है")
    assert _is_whisper_hallucination("thanks for watching")


def test_speak_text_auto_selects_hindi_voice_for_devanagari() -> None:
    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)

        class _P:
            returncode = 0

        return _P()

    with patch("mac_agent.voice.subprocess.run", side_effect=_fake_run):
        assert speak_text("नमस्ते अभिषेक", engine="say", voice="Samantha", hindi_voice="Lekha")
        assert speak_text("Hello Abhishek", engine="say", voice="Samantha", hindi_voice="Lekha")

    assert "-v" in calls[0] and calls[0][calls[0].index("-v") + 1] == "Lekha"
    assert "-v" in calls[1] and calls[1][calls[1].index("-v") + 1] == "Samantha"


def test_agent_switch_language_tool_and_system_prompt_refresh(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, lang="english")

    class _FakeBrain:
        def __init__(self) -> None:
            self.system_prompt = ""
            self._replies = [
                json.dumps({"action": "tool_call", "tool": "switch_language", "arguments": {"language": "hindi"}}),
                json.dumps({"action": "final_answer", "answer": "जी बिल्कुल, अब हम हिंदी में बात करेंगे।"}),
            ]

        def set_system_prompt(self, prompt: str) -> None:
            self.system_prompt = prompt

        def chat(self, prompt: str, *, json_mode: bool = False) -> str:
            return self._replies.pop(0)

    agent = build_default_agent(cfg)
    fake_brain = _FakeBrain()
    agent.brain = fake_brain  # type: ignore[assignment]
    agent.refresh_system_prompt()
    assert "Conversation Language: ENGLISH." in fake_brain.system_prompt

    reply = agent.handle_message("Please speak in Hindi")
    assert has_devanagari(reply)
    assert get_conversation_language(cfg) == "hindi"
    # System prompt was dynamically refreshed to HINDI
    assert "Conversation Language: HINDI" in fake_brain.system_prompt
    assert "HINDI" in build_language_prompt_instruction(cfg)


def test_hands_free_voice_loop_instant_language_switch(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, lang="english")
    spoken: list[str] = []

    class _DummyModel:
        def transcribe(self, audio_input, **kwargs):
            class _Seg:
                text = "Hey Edith Hindi mein baat karo"

            return [_Seg()], None

    class _DummyAgent:
        def __init__(self) -> None:
            self.refreshed = 0
            self.called = 0

        def refresh_system_prompt(self) -> None:
            self.refreshed += 1

        def handle_message(self, msg: str) -> str:
            self.called += 1
            return "fallback"

    agent = _DummyAgent()
    stt = LocalSTT(cfg, model_instance=_DummyModel())
    va = VoiceAssistant(cfg, agent, stt=stt, speak_fn=lambda t: (spoken.append(t) or True))
    loop = HandsFreeVoiceLoop(va)

    wav = tmp_path / "cmd.wav"
    wav.write_bytes(b"")
    res = loop.handle_recorded_wav(wav)
    assert res is not None
    assert res.accepted
    assert get_conversation_language(cfg) == "hindi"
    assert agent.refreshed == 1
    assert agent.called == 0  # handled instantaneously without LLM delay
    assert spoken and has_devanagari(spoken[0])


def test_menubar_controller_cycles_languages(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, lang="english")

    class _DummyAgent:
        def __init__(self) -> None:
            self.refreshes = 0

        def refresh_system_prompt(self) -> None:
            self.refreshes += 1

    dummy = _DummyAgent()
    ctrl = MenuBarController(cfg, agent=dummy)
    assert ctrl.cycle_language() == "hindi"
    assert ctrl.cycle_language() == "hinglish"
    assert ctrl.cycle_language() == "english"
    assert dummy.refreshes == 3
