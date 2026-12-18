"""Tests for direct macOS screen vision, mouse position/click, scroll, and keyboard shortcut tools."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import yaml

from mac_agent.brain import Brain
from mac_agent.config import load_config
from mac_agent.logging_setup import setup_logging
from mac_agent.safety import SafetyGate
from mac_agent.screen_control import MacScreenController, register_screen_control_tools
from mac_agent.tools import build_core_registry


def _make_sc_config(tmp_path: Path):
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
            "vision_model": "qwen2.5vl:3b",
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


def test_screen_see_mouse_move_click_and_find_and_click(tmp_path: Path) -> None:
    cfg = _make_sc_config(tmp_path)
    moves: list[tuple[int, int]] = []
    clicks: list[tuple[int, int, str, bool]] = []
    scrolls: list[tuple[str, int]] = []
    keys: list[tuple[int, bool]] = []

    brain = MagicMock(spec=Brain)
    brain.vision_analyze.side_effect = [
        "WhatsApp is open on the left and System Settings on the right.",
        json.dumps({"found": True, "x": 320, "y": 240, "label": "Therapist chat"}),
    ]

    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    ctrl = MacScreenController(
        cfg,
        safety_gate=gate,
        brain=brain,
        screenshot_fn=lambda: b"\x89PNGfake",
        mouse_pos_fn=lambda: (500, 300),
        screen_size_fn=lambda: (1440, 900),
        frontmost_fn=lambda: "WhatsApp",
        move_fn=lambda x, y: moves.append((x, y)),
        click_fn=lambda x, y, button="left", double_click=False: clicks.append((x, y, button, double_click)),
        scroll_fn=lambda d, a: scrolls.append((d, a)),
        type_fn=lambda txt: None,
        keycode_fn=lambda code, cmd=False, **kw: keys.append((code, cmd)),
    )

    info = ctrl.get_cursor_and_screen_info()
    assert "(500, 300)" in info
    assert "WhatsApp" in info

    seen = ctrl.see_screen("What is open?")
    assert "WhatsApp is open" in seen

    ctrl.move_mouse(100, 200)
    assert moves == [(100, 200)]

    out_fc = ctrl.find_and_click("Therapist chat")
    assert "320, 240" in out_fc
    assert clicks == [(320, 240, "left", False)]

    ctrl.scroll("down", 6)
    assert scrolls == [("down", 6)]

    ctrl.press_shortcut("cmd+c")
    assert keys[0][1] is True


def test_sensitive_screen_clicks_blocked_without_touch_id(tmp_path: Path) -> None:
    cfg = _make_sc_config(tmp_path)
    clicks: list[tuple[int, int]] = []
    gate_fail = SafetyGate(cfg, authenticator=lambda r, t: (False, "failed", "rejected"), display_fn=lambda _: None)
    ctrl = MacScreenController(
        cfg,
        safety_gate=gate_fail,
        click_fn=lambda x, y, **kw: clicks.append((x, y)),
    )

    out1 = ctrl.click(400, 500, target_description="Confirm Payment button")
    assert "denied" in out1.lower()
    assert clicks == []

    out2 = ctrl.find_and_click("Delete Account button")
    assert "denied" in out2.lower()
    assert clicks == []


def test_screen_control_tools_registered(tmp_path: Path) -> None:
    cfg = _make_sc_config(tmp_path)
    reg = build_core_registry(cfg)
    register_screen_control_tools(reg, cfg)
    names = {t.name for t in reg.list_tools()}
    assert {
        "screen_get_mouse_position",
        "screen_see",
        "screen_move_mouse",
        "screen_click",
        "screen_find_and_click",
        "screen_type_text",
        "screen_press_shortcut",
        "screen_scroll",
    } <= names
