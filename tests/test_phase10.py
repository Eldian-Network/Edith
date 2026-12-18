"""Phase 10 tests: Voice notes in Edith's own voice (no cloning) and BlackHole pitch-shift voice changer."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from mac_agent.config import load_config
from mac_agent.logging_setup import setup_logging
from mac_agent.tools import build_core_registry
from mac_agent.voice_notes import (
    VOICE_CHANGER_PRESETS,
    VoiceChangerPipeline,
    VoiceNoteGenerator,
    register_voice_note_tools,
)


def _make_p10_config(tmp_path: Path):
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
            "stt_seconds": 10,
            "screen_control_seconds": 10,
        },
        "safety": {
            "trash_backup_dir": str(tmp_path / "trash_backup"),
            "pid_dir": str(tmp_path / ".edith_pids"),
            "require_touch_id": True,
        },
        "voice": {
            "tts_voice": "Samantha",
            "voice_note_engine": "auto",
            "voice_note_dir": str(tmp_path / "voice_notes"),
            "voice_changer": {
                "preset": "normal",
                "output_device": "BlackHole 2ch",
                "sample_rate": 44100,
            },
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(cfg_path)
    setup_logging(cfg)
    return cfg


def test_voice_note_synthesizes_playable_wav_in_edith_voice(tmp_path: Path) -> None:
    cfg = _make_p10_config(tmp_path)
    gen = VoiceNoteGenerator(cfg)
    wav_path = gen.generate("I am busy right now and will call you back soon.", filename="busy_note")
    assert wav_path.exists()
    assert wav_path.suffix == ".wav"
    assert wav_path.stat().st_size > 1000, "Generated WAV voice note should contain real audio data"


def test_voice_changer_presets_and_pitch_processing(tmp_path: Path) -> None:
    cfg = _make_p10_config(tmp_path)
    vc = VoiceChangerPipeline(cfg)

    assert set(VOICE_CHANGER_PRESETS.keys()) == {"normal", "deep", "heavy"}
    assert VOICE_CHANGER_PRESETS["deep"].semitones < 0
    assert VOICE_CHANGER_PRESETS["heavy"].semitones < VOICE_CHANGER_PRESETS["deep"].semitones

    # Switch presets via tool API and persist to config.yaml
    out_deep = vc.set_preset("deep")
    assert "deep" in out_deep
    assert vc.active_preset.name == "deep"
    assert load_config(cfg.config_path).raw["voice"]["voice_changer"]["preset"] == "deep"

    # Verify chunk processing transforms audio for deep and passes through for normal
    sample_wave = [float(i) / 100.0 for i in range(100)]
    deep_out = vc.process_chunk(sample_wave)
    assert len(deep_out) == len(sample_wave)
    assert deep_out != sample_wave

    vc.set_preset("normal")
    assert vc.process_chunk(sample_wave) == sample_wave

    with pytest.raises(ValueError, match="Invalid voice changer preset"):
        vc.set_preset("celebrity_clone")


def test_phase10_tools_registered_without_any_voice_cloning(tmp_path: Path) -> None:
    cfg = _make_p10_config(tmp_path)
    reg = build_core_registry(cfg)
    register_voice_note_tools(reg, cfg)
    names = {t.name for t in reg.list_tools()}
    assert {"create_voice_note", "set_voice_changer_preset", "start_voice_changer", "stop_voice_changer"} <= names
    assert not any("clone" in n or "imitate" in n for n in names)
