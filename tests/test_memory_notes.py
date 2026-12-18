"""Tests for persistent Edith Notes memory across sessions."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import yaml

from mac_agent.agent import Agent
from mac_agent.brain import Brain
from mac_agent.config import load_config
from mac_agent.logging_setup import setup_logging
from mac_agent.memory_notes import NotesMemoryStore, register_memory_note_tools
from mac_agent.safety import SafetyGate
from mac_agent.tools import build_core_registry


def _make_notes_config(tmp_path: Path):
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
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(cfg_path)
    setup_logging(cfg)
    return cfg


def test_save_search_persist_across_sessions_and_inject_into_prompt(tmp_path: Path) -> None:
    cfg = _make_notes_config(tmp_path)
    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)

    # Session 1: save a note
    store1 = NotesMemoryStore(cfg, safety_gate=gate)
    out = store1.save_note(
        content="My production Termius server is named prod-mumbai and uses Python 3.12.",
        title="Production Server",
        tags="server,termius",
    )
    assert "Saved note 'Production Server'" in out

    # Session 2 (fresh Agent & Store simulating restart): note is persisted AND auto-injected into system prompt!
    store2 = NotesMemoryStore(cfg, safety_gate=gate)
    assert "prod-mumbai" in store2.search_notes("termius")
    assert "Production Server" in store2.list_notes()

    brain = Brain(cfg)
    reg = build_core_registry(cfg)
    register_memory_note_tools(reg, cfg, safety_gate=gate, store=store2)
    agent = Agent(cfg, brain, reg, safety_gate=gate)

    assert "Saved User Notes" in brain.system_prompt
    assert "prod-mumbai" in brain.system_prompt
    assert reg.get("save_note").risk_level == "safe"
    assert reg.get("delete_note").risk_level == "dangerous"


def test_delete_note_creates_trash_backup(tmp_path: Path) -> None:
    cfg = _make_notes_config(tmp_path)
    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    store = NotesMemoryStore(cfg, safety_gate=gate)
    store.save_note("Remember API port 8080", title="API Port")
    del_out = store.delete_note("API Port")
    assert "Deleted note" in del_out
    assert "No saved notes yet." in store.list_notes()
    backups = list((tmp_path / "trash_backup").glob("*_edith_notes.json"))
    assert len(backups) == 1
