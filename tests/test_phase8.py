"""Phase 8 tests: iPhone control Route 1 (Apple Shortcuts allowlist), Route 2 (Mirroring fallback), and Touch ID gate."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from mac_agent.brain import Brain
from mac_agent.config import load_config
from mac_agent.logging_setup import setup_logging
from mac_agent.phone import MIRRORING_WARNING, iPhoneController, is_dangerous_phone_action, register_phone_tools
from mac_agent.safety import SafetyGate
from mac_agent.tools import build_core_registry


def _make_p8_config(tmp_path: Path):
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
        "phone": {
            "busy_mode": False,
            "busy_reply_message": "I am busy right now and will call you back soon.",
            "allowed_contacts": {},
            "allowed_shortcuts": [
                "Play Workout Playlist",
                "Set Morning Alarm",
                "Send Prepared Message",
            ],
            "dangerous_shortcuts": ["Send Prepared Message"],
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(cfg_path)
    setup_logging(cfg)
    return cfg


def test_route1_shortcut_used_first_and_mirroring_not_called(tmp_path: Path) -> None:
    cfg = _make_p8_config(tmp_path)
    ran_cmds: list[list[str]] = []
    screenshot_called = False

    def fake_cmd(cmd: list[str], timeout: float):
        ran_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="Playing workout playlist", stderr="")

    def fake_shot() -> bytes:
        nonlocal screenshot_called
        screenshot_called = True
        return b"\x89PNG"

    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    brain = MagicMock(spec=Brain)
    ctrl = iPhoneController(
        cfg,
        safety_gate=gate,
        brain=brain,
        cmd_runner=fake_cmd,
        screenshot_fn=fake_shot,
    )

    out = ctrl.control_iphone("play workout playlist")
    assert "Route 1: Apple Shortcuts" in out
    assert "Play Workout Playlist" in out
    assert ran_cmds[0] == ["shortcuts", "run", "Play Workout Playlist"]
    assert screenshot_called is False


def test_route2_mirroring_used_only_when_no_shortcut_exists_with_warning(tmp_path: Path) -> None:
    cfg = _make_p8_config(tmp_path)
    clicks: list[tuple[int, int]] = []

    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    brain = MagicMock(spec=Brain)
    brain.vision_analyze.return_value = json.dumps(
        {"action": "click", "x": 210, "y": 440, "reason": "Tap Notes app icon"}
    )

    ctrl = iPhoneController(
        cfg,
        safety_gate=gate,
        brain=brain,
        screenshot_fn=lambda: b"\x89PNGfake",
        click_fn=lambda x, y: clicks.append((x, y)),
    )

    out = ctrl.control_iphone("open Notes on the phone")
    assert MIRRORING_WARNING in out
    assert "Route 2: iPhone Mirroring" in out
    assert clicks == [(210, 440)]


def test_unlisted_shortcut_rejected(tmp_path: Path) -> None:
    cfg = _make_p8_config(tmp_path)
    ctrl = iPhoneController(cfg)
    with pytest.raises(ValueError, match="not on the allowed list"):
        ctrl.run_shortcut("Factory Reset Phone")


@pytest.mark.parametrize(
    "dangerous_req",
    [
        "send money to Bob on Venmo",
        "delete all photos on iPhone",
        "change Wi-Fi settings on phone",
        "message Rahul on iPhone",
        "Send Prepared Message",
    ],
)
def test_dangerous_phone_actions_blocked_without_touch_id(tmp_path: Path, dangerous_req: str) -> None:
    cfg = _make_p8_config(tmp_path)
    assert is_dangerous_phone_action(dangerous_req, ["Send Prepared Message"]) is True

    ran = False

    def fake_cmd(cmd: list[str], timeout: float):
        nonlocal ran
        ran = True
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    gate_fail = SafetyGate(cfg, authenticator=lambda r, t: (False, "failed", "Touch ID rejected"), display_fn=lambda _: None)
    brain = MagicMock(spec=Brain)
    ctrl = iPhoneController(
        cfg,
        safety_gate=gate_fail,
        brain=brain,
        cmd_runner=fake_cmd,
        screenshot_fn=lambda: b"\x89PNG",
    )

    out = ctrl.control_iphone(dangerous_req)
    assert "denied" in out.lower()
    assert ran is False
    assert brain.vision_analyze.call_count == 0
