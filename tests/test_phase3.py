"""Phase 3 tests: Pyrogram Telegram bot PID-tracked lifecycle & SSH server tools with SafetyGate."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from mac_agent.agent import Agent
from mac_agent.brain import Brain
from mac_agent.config import load_config
from mac_agent.logging_setup import setup_logging
from mac_agent.project_tools import register_project_tools
from mac_agent.safety import SafetyGate
from mac_agent.tools import ToolValidationError, build_core_registry


def _make_project_config(tmp_path: Path):
    bot_dir = tmp_path / "demo_bot"
    bot_dir.mkdir()
    bot_script = bot_dir / "bot.py"
    bot_script.write_text(
        "import time, sys\n"
        "print('Pyrogram demo bot started', flush=True)\n"
        "for i in range(60):\n"
        "    time.sleep(0.5)\n",
        encoding="utf-8",
    )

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
        "bots": {
            "demo_bot": {
                "folder": str(bot_dir),
                "entry_script": "bot.py",
                "python_bin": sys.executable,
                "process_name": "demo_bot",
                "log_file": str(bot_dir / "bot.log"),
            }
        },
        "server": {
            "host": "192.0.2.10",
            "port": 22,
            "user": "deploy",
            "key_path": "~/.ssh/id_ed25519",
            "allowed_services": ["nginx", "telegram-worker"],
            "deploy_commands": {"prod": "cd /srv/app && git pull && systemctl restart telegram-worker"},
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(cfg_path)
    setup_logging(cfg)
    return cfg


def test_bot_and_server_tools_risk_levels_and_allowlists(tmp_path: Path) -> None:
    cfg = _make_project_config(tmp_path)
    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    reg = build_core_registry(cfg, backup_hook=gate.backup_file)
    register_project_tools(reg, cfg, safety_gate=gate)

    expected = {
        "bot_status": "safe",
        "bot_start": "safe",
        "bot_stop": "dangerous",
        "bot_restart": "dangerous",
        "bot_logs": "safe",
        "server_status": "safe",
        "server_logs": "safe",
        "server_restart_service": "dangerous",
        "server_deploy": "dangerous",
    }
    for name, risk in expected.items():
        spec = reg.get(name)
        assert spec is not None
        assert spec.risk_level == risk

    # Free-text bot or service names MUST be rejected by enum allowlist validation
    with pytest.raises(ToolValidationError):
        reg.validate_call("bot_stop", {"bot_name": "arbitrary_unlisted_bot"})
    with pytest.raises(ToolValidationError):
        reg.validate_call("server_restart_service", {"service_name": "sshd; rm -rf /"})
    with pytest.raises(ToolValidationError):
        reg.validate_call("server_deploy", {"target_name": "arbitrary_shell"})


def test_bot_real_subprocess_pid_lifecycle_and_safety_gate(tmp_path: Path) -> None:
    cfg = _make_project_config(tmp_path)

    # First wire a failing Touch ID gate to verify bot_stop is blocked
    gate_fail = SafetyGate(cfg, authenticator=lambda r, t: (False, "failed", "denied"), display_fn=lambda _: None)
    reg = build_core_registry(cfg, backup_hook=gate_fail.backup_file)
    bots, _ = register_project_tools(reg, cfg, safety_gate=gate_fail)

    assert "STOPPED" in bots.status("demo_bot")
    start_out = bots.start("demo_bot")
    assert "Started bot 'demo_bot'" in start_out
    time.sleep(0.3)

    try:
        assert "RUNNING" in bots.status("demo_bot")
        logs_out = bots.logs("demo_bot", lines=20)
        assert "Pyrogram demo bot started" in logs_out

        # Attempt to stop via Agent while Touch ID fails -> MUST keep running!
        brain = MagicMock(spec=Brain)
        brain.chat.side_effect = [
            json.dumps({"action": "tool_call", "tool": "bot_stop", "arguments": {"bot_name": "demo_bot"}}),
            json.dumps({"action": "final_answer", "answer": "Stop denied."}),
        ]
        agent_fail = Agent(cfg, brain, reg, safety_gate=gate_fail)
        agent_fail.handle_message("stop demo_bot")
        assert "RUNNING" in bots.status("demo_bot")

        # Now stop with passing Touch ID
        gate_pass = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
        brain.chat.side_effect = [
            json.dumps({"action": "tool_call", "tool": "bot_stop", "arguments": {"bot_name": "demo_bot"}}),
            json.dumps({"action": "final_answer", "answer": "demo_bot stopped."}),
        ]
        agent_ok = Agent(cfg, brain, reg, safety_gate=gate_pass)
        agent_ok.handle_message("stop demo_bot")
        assert "STOPPED" in bots.status("demo_bot")
    finally:
        # Ensure clean teardown even if an assertion failed
        bots.stop("demo_bot")


def test_bot_stop_refuses_when_no_pid_file(tmp_path: Path) -> None:
    cfg = _make_project_config(tmp_path)
    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    reg = build_core_registry(cfg, backup_hook=gate.backup_file)
    bots, _ = register_project_tools(reg, cfg, safety_gate=gate)

    msg = bots.stop("demo_bot")
    assert "only stops bot processes that she started herself" in msg


def test_server_ssh_tools_and_summary_through_agent(tmp_path: Path) -> None:
    cfg = _make_project_config(tmp_path)
    ssh_calls: list[list[str]] = []

    def fake_ssh(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        ssh_calls.append(cmd)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="up 12 days\n/dev/vda1 40% /\nSERVICE nginx: active\nSERVICE telegram-worker: active",
            stderr="",
        )

    gate_fail = SafetyGate(cfg, authenticator=lambda r, t: (False, "failed", "denied"), display_fn=lambda _: None)
    reg = build_core_registry(cfg, backup_hook=gate_fail.backup_file)
    register_project_tools(reg, cfg, safety_gate=gate_fail, ssh_runner=fake_ssh)

    # Safe status works via SSH with BatchMode=yes
    spec, args = reg.validate_call("server_status", {})
    status_out = reg.execute_safely(spec, args)
    assert "SERVICE nginx: active" in status_out
    assert "BatchMode=yes" in ssh_calls[0]

    # Dangerous deploy blocked when Touch ID fails
    ssh_calls.clear()
    brain = MagicMock(spec=Brain)
    brain.chat.side_effect = [
        json.dumps({"action": "tool_call", "tool": "server_deploy", "arguments": {"target_name": "prod"}}),
        json.dumps({"action": "final_answer", "answer": "Deploy blocked by Touch ID."}),
    ]
    agent = Agent(cfg, brain, reg, safety_gate=gate_fail)
    agent.handle_message("deploy prod")
    assert ssh_calls == []
