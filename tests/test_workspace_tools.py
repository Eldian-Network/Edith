"""Tests for Workspace Productivity Tools: Termius SSH, Antigravity Prompt Refiner, Local Files, and Chrome."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import yaml

from mac_agent.brain import Brain
from mac_agent.config import load_config
from mac_agent.logging_setup import setup_logging
from mac_agent.safety import SafetyGate
from mac_agent.tools import build_core_registry
from mac_agent.workspace_tools import (
    AntigravityCoderAssistant,
    ChromeController,
    TermiusController,
    register_workspace_tools,
)


def _make_ws_config(tmp_path: Path):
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


def test_termius_connect_and_hard_blocks_on_run_command(tmp_path: Path) -> None:
    cfg = _make_ws_config(tmp_path)
    scripts: list[str] = []

    def fake_osa(script: str, timeout: float):
        scripts.append(script)
        return subprocess.CompletedProcess(["osascript"], 0, stdout="", stderr="")

    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    t_ctrl = TermiusController(cfg, safety_gate=gate, osascript_fn=fake_osa, sleep_fn=lambda _: None)

    out = t_ctrl.connect_host("prod-vps")
    assert "prod-vps" in out
    assert any('tell application "Termius" to activate' in s for s in scripts)
    assert any('keystroke "prod-vps"' in s for s in scripts)

    # Hard block MUST stop sudo even inside Termius
    scripts.clear()
    blocked = t_ctrl.run_command("sudo rm -rf /")
    assert "BLOCKED" in blocked
    assert scripts == []

    # Safe command passes hard blocks and types into Termius
    ok_out = t_ctrl.run_command("uptime")
    assert "uptime" in ok_out
    assert any('keystroke "uptime"' in s for s in scripts)


def test_antigravity_prompt_refiner_and_local_file_search(tmp_path: Path) -> None:
    cfg = _make_ws_config(tmp_path)
    proj = tmp_path / "my_app"
    proj.mkdir()
    (proj / "server.py").write_text("def handle():\n    return 'ok'\n", encoding="utf-8")
    (proj / ".git").mkdir()
    (proj / ".git" / "secret_server.py").write_text("ignored", encoding="utf-8")

    scripts: list[str] = []

    def fake_osa(script: str, timeout: float):
        scripts.append(script)
        return subprocess.CompletedProcess(["osascript"], 0, stdout="", stderr="")

    brain = MagicMock(spec=Brain)
    brain.chat.return_value = "Goal: Add health endpoint to server.py.\nVerification: pytest."

    ag = AntigravityCoderAssistant(cfg, brain=brain, osascript_fn=fake_osa, sleep_fn=lambda _: None)

    found = ag.search_local_files("server", folder=str(proj))
    assert "server.py" in found
    assert ".git" not in found

    res = ag.refine_and_send(
        "add health check endpoint to my server",
        project_folder=str(proj),
        target_files="server.py",
        paste_into_antigravity=True,
        submit=False,
    )
    assert "Pasted refined prompt" in res
    assert "Add health endpoint" in res
    assert any('keystroke "v" using {command down}' in s for s in scripts)
    # Must stop before Enter when submit=False
    assert scripts[-1] != 'tell application "System Events" to key code 36'


def test_chrome_tools_and_touch_id_on_sensitive_clicks(tmp_path: Path) -> None:
    cfg = _make_ws_config(tmp_path)
    scripts: list[str] = []

    def fake_osa(script: str, timeout: float):
        scripts.append(script)
        if "list" in script or "outList" in script:
            return subprocess.CompletedProcess(["osascript"], 0, stdout="[W1 T1] GitHub — https://github.com", stderr="")
        if "execute active tab" in script:
            return subprocess.CompletedProcess(["osascript"], 0, stdout="CLICKED:Docs", stderr="")
        return subprocess.CompletedProcess(["osascript"], 0, stdout="Switched to tab: GitHub", stderr="")

    gate_fail = SafetyGate(cfg, authenticator=lambda r, t: (False, "failed", "Touch ID rejected"), display_fn=lambda _: None)
    ch = ChromeController(cfg, safety_gate=gate_fail, osascript_fn=fake_osa)

    assert "github.com" in ch.open_url("github.com")
    assert "google.com/search?q=python+fastapi" in ch.search("python fastapi")
    assert "GitHub" in ch.list_tabs()
    assert "Switched" in ch.switch_tab("github")

    # Non-sensitive click works without Touch ID
    assert "CLICKED:Docs" in ch.click_element("Docs")

    # Sensitive payment click MUST be blocked when Touch ID fails
    scripts.clear()
    denied = ch.click_element("Confirm Payment")
    assert "denied" in denied.lower()
    assert scripts == []


def test_workspace_tools_registered_with_proper_risk_levels(tmp_path: Path) -> None:
    cfg = _make_ws_config(tmp_path)
    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    reg = build_core_registry(cfg)
    register_workspace_tools(reg, cfg, safety_gate=gate)

    assert reg.get("termius_connect").risk_level == "safe"
    assert reg.get("termius_run_command").risk_level == "dangerous"
    assert reg.get("search_local_files").risk_level == "safe"
    assert reg.get("refine_prompt_for_antigravity").risk_level == "safe"
    assert reg.get("chrome_open_url").risk_level == "safe"
    assert reg.get("chrome_search").risk_level == "safe"
    assert reg.get("chrome_list_tabs").risk_level == "safe"
    assert reg.get("chrome_switch_tab").risk_level == "safe"
    assert reg.get("chrome_read_active_tab").risk_level == "safe"
    assert reg.get("chrome_click_element").risk_level == "safe"
    assert reg.get("chrome_close_tab").risk_level == "safe"
