"""Phase 5 tests: Local voice pipeline (wake word, speaker verification, STT, TTS, Touch ID intact)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from mac_agent.agent import Agent
from mac_agent.brain import Brain
from mac_agent.config import load_config
from mac_agent.logging_setup import setup_logging
from mac_agent.safety import SafetyGate
from mac_agent.tools import build_core_registry
from mac_agent.voice import (
    HandsFreeVoiceLoop,
    LocalSTT,
    SpeakerVerifier,
    VoiceAssistant,
    WakeWordDetector,
    prepare_text_for_speech,
)


def _make_voice_config(tmp_path: Path):
    data = {
        "agent": {
            "name": "Edith",
            "wake_phrase": "Hey Edith",
            "mode": "normal",
            "dry_run": False,
            "max_steps": 10,
        },
        "ollama": {
            "base_url": "http://127.0.0.1:11434",
            "model": "qwen2.5:7b",
            "vision_model": "llama3.2-vision",
            "temperature": 0.1,
        },
        "logging": {
            "dir": str(tmp_path),
            "max_bytes": 1024 * 1024,
            "backup_count": 3,
        },
        "timeouts": {
            "model_seconds": 30,
            "shell_seconds": 10,
            "ssh_seconds": 10,
            "stt_seconds": 1,
            "screen_control_seconds": 10,
        },
        "safety": {
            "trash_backup_dir": str(tmp_path / "trash_backup"),
            "pid_dir": str(tmp_path / ".edith_pids"),
            "require_touch_id": True,
        },
        "voice": {
            "stt_model": "base",
            "wake_word_model": "hey_jarvis",
            "wake_word_threshold": 0.5,
            "speaker_verification_enabled": True,
            "speaker_threshold": 0.80,
            "voiceprint_path": str(tmp_path / "voiceprint.npy"),
            "tts_voice": "Samantha",
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(cfg_path)
    setup_logging(cfg)
    return cfg


@dataclass
class _FakeSeg:
    text: str


class _FakeWhisper:
    def __init__(self, text: str, delay: float = 0.0) -> None:
        self.text = text
        self.delay = delay

    def transcribe(self, path: str, beam_size: int = 1):
        if self.delay:
            time.sleep(self.delay)
        return [_FakeSeg(self.text)], {}


class _FakeEncoder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    def embed_file(self, path: str) -> list[float]:
        return self.mapping[str(path)]


def test_wake_word_audio_and_transcript_extraction(tmp_path: Path) -> None:
    cfg = _make_voice_config(tmp_path)
    fake_oww = MagicMock()
    fake_oww.predict.return_value = {"hey_edith": 0.82}
    detector = WakeWordDetector(cfg, oww_model=fake_oww)

    assert detector.detect_audio_frame(b"\x00\x00") is True
    fake_oww.predict.return_value = {"hey_edith": 0.12}
    assert detector.detect_audio_frame(b"\x00\x00") is False

    assert detector.extract_command_from_transcript("Hey Edith, check system status") == "check system status"
    assert detector.extract_command_from_transcript("Edith open Safari") == "open Safari"
    assert detector.extract_command_from_transcript("random background chatter") is None


def test_speaker_verification_filters_stranger_and_never_bypasses_touch_id(tmp_path: Path) -> None:
    cfg = _make_voice_config(tmp_path)
    owner_wav = tmp_path / "owner.wav"
    stranger_wav = tmp_path / "stranger.wav"
    owner_wav.write_bytes(b"RIFF")
    stranger_wav.write_bytes(b"RIFF")

    encoder = _FakeEncoder(
        {
            str(owner_wav): [1.0, 0.0, 0.0, 0.0],
            str(stranger_wav): [0.0, 1.0, 0.0, 0.0],
        }
    )
    verifier = SpeakerVerifier(cfg, encoder=encoder)
    verifier.enroll_from_files([owner_wav])

    # Wire Agent with Touch ID that FAILS to prove voice recognition NEVER bypasses Touch ID!
    touch_id_calls: list[str] = []

    def failing_touch_id(reason: str, timeout: float):
        touch_id_calls.append(reason)
        return False, "failed", "Touch ID required and rejected"

    gate = SafetyGate(cfg, authenticator=failing_touch_id, display_fn=lambda _: None)
    reg = build_core_registry(cfg, backup_hook=gate.backup_file)
    victim = tmp_path / "secret.txt"
    victim.write_text("keep me", encoding="utf-8")

    brain = MagicMock(spec=Brain)
    brain.chat.side_effect = [
        json.dumps({"action": "tool_call", "tool": "delete_file", "arguments": {"path": str(victim)}}),
        json.dumps({"action": "final_answer", "answer": "I could not delete that without Touch ID."}),
    ]
    agent = Agent(cfg, brain, reg, safety_gate=gate)

    spoken_out: list[str] = []
    stt = LocalSTT(cfg, model_instance=_FakeWhisper("Hey Edith, delete secret.txt"))
    va = VoiceAssistant(
        cfg,
        agent,
        stt=stt,
        speaker_verifier=verifier,
        speak_fn=lambda txt: (spoken_out.append(txt) or True),
    )

    # 1. Stranger's voice is rejected before reaching agent
    stranger_res = va.process_audio_file(stranger_wav)
    assert stranger_res.accepted is False
    assert stranger_res.speaker_score < 0.8
    assert brain.chat.call_count == 0

    # 2. Owner's voice passes convenience filter, replies aloud, AND STILL requires Touch ID!
    owner_res = va.process_audio_file(owner_wav)
    assert owner_res.accepted is True
    assert owner_res.command == "delete secret.txt"
    assert len(touch_id_calls) == 1, "Dangerous voice command MUST still trigger Touch ID!"
    assert victim.exists(), "Voice recognition alone must NEVER allow a dangerous action!"
    assert len(spoken_out) == 1
    assert "Touch ID" in spoken_out[0]


def test_stt_enforces_timeout(tmp_path: Path) -> None:
    cfg = _make_voice_config(tmp_path)  # stt_seconds = 1
    stt = LocalSTT(cfg, model_instance=_FakeWhisper("too slow", delay=2.0))
    with pytest.raises(TimeoutError, match="timed out"):
        stt.transcribe_file(tmp_path / "dummy.wav")


def test_mute_and_push_to_talk(tmp_path: Path) -> None:
    cfg = _make_voice_config(tmp_path)
    brain = MagicMock(spec=Brain)
    brain.chat.return_value = json.dumps({"action": "final_answer", "answer": "All good."})
    reg = build_core_registry(cfg)
    agent = Agent(cfg, brain, reg)
    stt = LocalSTT(cfg, model_instance=_FakeWhisper("what is my battery"))
    spoken: list[str] = []
    va = VoiceAssistant(cfg, agent, stt=stt, speak_fn=lambda t: (spoken.append(t) or True))

    # Muted ignores everything
    va.set_muted(True)
    res_muted = va.process_audio_file(tmp_path / "a.wav", push_to_talk=True)
    assert res_muted.accepted is False

    # Unmuted push-to-talk works without wake phrase
    va.set_muted(False)
    res_ptt = va.process_audio_file(tmp_path / "a.wav", push_to_talk=True)
    assert res_ptt.accepted is True
    assert res_ptt.reply == "All good."
    assert spoken == ["All good."]


def test_refined_pronunciation_cleanup_and_fuzzy_wake_word(tmp_path: Path) -> None:
    raw = "**macOS** disk has `35.5 GB` free (75%). Check `bot_status` via SSH on Ollama -> https://example.com"
    cleaned = prepare_text_for_speech(raw)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "Mac O S" in cleaned
    assert "35.5 gigabytes" in cleaned
    assert "75 percent" in cleaned
    assert "bot status" in cleaned
    assert "S S H" in cleaned
    assert "Oh-lah-mah" in cleaned
    assert "a link" in cleaned

    cfg = _make_voice_config(tmp_path)
    detector = WakeWordDetector(cfg)
    assert detector.extract_command_from_transcript("Hey Edit, open Safari") == "open Safari"
    assert detector.extract_command_from_transcript("Hey Adith check battery") == "check battery"
    assert detector.is_wake_word_only("Hey Edith") is True


def test_hands_free_voice_loop_two_step_and_touch_id_for_unsafe(tmp_path: Path) -> None:
    cfg = _make_voice_config(tmp_path)
    touch_id_prompts: list[str] = []

    def fail_tid(reason: str, timeout: float):
        touch_id_prompts.append(reason)
        return False, "failed", "Fingerprint required"

    gate = SafetyGate(cfg, authenticator=fail_tid, display_fn=lambda _: None)
    reg = build_core_registry(cfg, backup_hook=gate.backup_file)
    victim = tmp_path / "keep.txt"
    victim.write_text("safe", encoding="utf-8")

    brain = MagicMock(spec=Brain)
    brain.chat.side_effect = [
        json.dumps({"action": "tool_call", "tool": "delete_file", "arguments": {"path": str(victim)}}),
        json.dumps({"action": "final_answer", "answer": "Blocked without your fingerprint."}),
    ]
    agent = Agent(cfg, brain, reg, safety_gate=gate)

    spoken: list[str] = []
    fake_whisper = _FakeWhisper("Hey Edith")
    stt = LocalSTT(cfg, model_instance=fake_whisper)
    va = VoiceAssistant(cfg, agent, stt=stt, speak_fn=lambda t: (spoken.append(t) or True))
    loop = HandsFreeVoiceLoop(va)

    dummy_wav = tmp_path / "utt.wav"
    dummy_wav.write_bytes(b"RIFF")

    # Step 1: Saying just "Hey Edith" responds "Yes? I am listening."
    r1 = loop.handle_recorded_wav(dummy_wav)
    assert r1 is not None and "listening" in r1.reply.lower()

    # Step 2: Follow-up command runs immediately without repeating wake word, STILL requires Touch ID for unsafe action
    fake_whisper.text = "delete keep.txt"
    r2 = loop.handle_recorded_wav(dummy_wav)
    assert r2 is not None and r2.accepted is True
    assert len(touch_id_prompts) == 1
    assert victim.exists()
