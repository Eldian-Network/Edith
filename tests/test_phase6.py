"""Phase 6 tests: MenuBarController, KillSwitch, LaunchAgent plist, lock_screen, caffeinate, daily summary."""

from __future__ import annotations

import plistlib
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import yaml

from mac_agent.agent import Agent
from mac_agent.brain import Brain
from mac_agent.config import load_config
from mac_agent.logging_setup import log_audit_event, setup_logging
from mac_agent.menubar import MenuBarController
from mac_agent.system_controls import (
    KillSwitch,
    LaunchAgentManager,
    MacPowerControls,
    register_system_control_tools,
)
from mac_agent.tools import build_core_registry


def _make_p6_config(tmp_path: Path):
    data = {
        "agent": {
            "name": "Edith",
            "wake_phrase": "Hey Edith",
            "mode": "confirm",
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
            "allowed_shortcuts": [],
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(cfg_path)
    setup_logging(cfg)
    return cfg


def test_kill_switch_stops_running_subprocess_and_agent(tmp_path: Path) -> None:
    cfg = _make_p6_config(tmp_path)
    ks = KillSwitch()
    reg = build_core_registry(cfg)
    brain = MagicMock(spec=Brain)
    agent = Agent(cfg, brain, reg)
    ks.register_callback(agent.cancel)

    # Start a harmless sleeping python process and track it under KillSwitch
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    ks.track_process(sleeper)
    assert sleeper.poll() is None

    terminated = ks.trigger()
    assert terminated == 1
    assert sleeper.poll() is not None
    assert ks.triggered is True
    assert agent._cancelled is True


def test_menubar_controller_mode_mute_busy_launch_agent_and_summary(tmp_path: Path) -> None:
    cfg = _make_p6_config(tmp_path)
    la_dir = tmp_path / "LaunchAgents"
    la = LaunchAgentManager(agents_dir=la_dir)
    controller = MenuBarController(cfg, launch_agent=la)

    # Start & stop
    controller.start_agent()
    assert controller.running is True
    controller.stop_agent()
    assert controller.running is False

    # Mute toggle
    assert controller.toggle_mute() is True
    assert controller.toggle_mute() is False

    # Mode toggle persists to config.yaml and keeps require_touch_id=True
    assert cfg.mode == "confirm"
    assert controller.toggle_mode() == "normal"
    reloaded = load_config(cfg.config_path)
    assert reloaded.mode == "normal"
    assert reloaded.raw["safety"]["require_touch_id"] is True
    assert controller.toggle_mode() == "confirm"

    # Busy mode toggle
    assert controller.toggle_busy_mode() is True
    assert load_config(cfg.config_path).raw["phone"]["busy_mode"] is True

    # LaunchAgent plist creation and removal
    assert controller.toggle_launch_at_login(load_now=False) is True
    assert la.plist_path.exists()
    plist_obj = plistlib.loads(la.plist_path.read_bytes())
    assert plist_obj["Label"] == "com.edith.macagent"
    assert plist_obj["RunAtLoad"] is True
    assert controller.toggle_launch_at_login(load_now=False) is False
    assert not la.plist_path.exists()

    # Daily summary writes cleanly to agent.log
    log_audit_event(event_type="tool_executed", tool_name="open_app", risk_level="safe", approved=True)
    summary = controller.write_daily_summary()
    assert "open_app=1" in summary
    assert "Daily Summary" in (tmp_path / "agent.log").read_text(encoding="utf-8")


def test_lock_and_caffeinate_tools_registered_and_no_voice_unlock(tmp_path: Path) -> None:
    cfg = _make_p6_config(tmp_path)
    ran_cmds: list[list[str]] = []
    controls = MacPowerControls(runner=ran_cmds.append)
    reg = build_core_registry(cfg)
    register_system_control_tools(reg, cfg, power_controls=controls)

    # Must NEVER have any unlock tool
    tool_names = {t.name for t in reg.list_tools()}
    assert "lock_screen" in tool_names
    assert "keep_awake" in tool_names
    assert "stop_keep_awake" in tool_names
    assert not any("unlock" in n for n in tool_names)

    spec_lock, args_lock = reg.validate_call("lock_screen", {})
    assert "locked" in reg.execute_safely(spec_lock, args_lock).lower()
    assert ran_cmds[0][0] == "osascript"

    spec_awake, args_awake = reg.validate_call("keep_awake", {"minutes": 30})
    assert "30 minutes" in reg.execute_safely(spec_awake, args_awake)
    assert ran_cmds[1][:3] == ["caffeinate", "-d", "-i"]
