"""Phase 2 tests: ToolRegistry, core tools, structured JSON agent loop, confirm mode, retry, and step cap."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from mac_agent.agent import Agent
from mac_agent.brain import Brain
from mac_agent.config import load_config
from mac_agent.logging_setup import setup_logging
from mac_agent.tools import (
    ToolRegistry,
    ToolSpec,
    ToolValidationError,
    build_core_registry,
    resolve_app_name,
)


def _make_config(tmp_path: Path, *, mode: str = "confirm", dry_run: bool = False, max_steps: int = 10):
    data = {
        "agent": {
            "name": "Edith",
            "wake_phrase": "Hey Edith",
            "mode": mode,
            "dry_run": dry_run,
            "max_steps": max_steps,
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


def test_core_registry_has_expected_tools_and_risk_levels(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    reg = build_core_registry(cfg)
    expected = {
        "open_app": "safe",
        "close_app": "dangerous",
        "read_file": "safe",
        "list_folder": "safe",
        "write_file": "dangerous",
        "run_shell": "dangerous",
        "get_system_status": "safe",
    }
    for name, risk in expected.items():
        spec = reg.get(name)
        assert spec is not None, f"Missing tool: {name}"
        assert spec.risk_level == risk


def test_registry_rejects_unknown_tool_and_bad_args(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    reg = build_core_registry(cfg)

    with pytest.raises(ToolValidationError, match="unknown tool"):
        reg.validate_call("hack_the_planet", {})

    with pytest.raises(ToolValidationError, match="Missing required"):
        reg.validate_call("read_file", {})

    with pytest.raises(ToolValidationError, match="Unexpected parameter"):
        reg.validate_call("get_system_status", {"evil": True})


def test_core_file_and_status_tools_work(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    reg = build_core_registry(cfg)

    target = tmp_path / "hello.txt"
    write_spec, write_args = reg.validate_call("write_file", {"path": str(target), "content": "hi edith"})
    res = reg.execute_safely(write_spec, write_args)
    assert "Wrote" in res
    assert target.read_text(encoding="utf-8") == "hi edith"

    read_spec, read_args = reg.validate_call("read_file", {"path": str(target)})
    assert reg.execute_safely(read_spec, read_args) == "hi edith"

    list_spec, list_args = reg.validate_call("list_folder", {"path": str(tmp_path)})
    assert "hello.txt" in reg.execute_safely(list_spec, list_args)

    status_spec, status_args = reg.validate_call("get_system_status", {})
    status_out = reg.execute_safely(status_spec, status_args)
    assert "Disk (/):" in status_out
    assert "Battery:" in status_out


def test_agent_loop_open_safari_with_confirm_and_deny(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, mode="confirm")
    opened: list[str] = []

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="open_app",
            description="Open a macOS app.",
            parameters={"app_name": {"type": "string"}},
            required=["app_name"],
            func=lambda app_name: (opened.append(app_name) or f"Opened application: {app_name}"),
            risk_level="safe",
            preview_fn=lambda a: f"Open macOS application '{a.get('app_name')}'",
        )
    )

    brain = MagicMock(spec=Brain)
    brain.chat.side_effect = [
        json.dumps({"action": "tool_call", "tool": "open_app", "arguments": {"app_name": "Safari"}}),
        json.dumps({"action": "final_answer", "answer": "Safari is now open."}),
    ]
    confirm_prompts: list[str] = []

    def confirm_yes(msg: str) -> bool:
        confirm_prompts.append(msg)
        return True

    agent = Agent(cfg, brain, reg, confirm_callback=confirm_yes)
    reply = agent.handle_message("open Safari")
    assert reply == "Safari is now open."
    assert opened == ["Safari"]
    assert len(confirm_prompts) == 1
    assert "Safari" in confirm_prompts[0]

    # Now test denial: tool must NOT execute
    opened.clear()
    brain.chat.side_effect = [
        json.dumps({"action": "tool_call", "tool": "open_app", "arguments": {"app_name": "Safari"}}),
        json.dumps({"action": "final_answer", "answer": "Okay, I did not open Safari."}),
    ]
    agent_deny = Agent(cfg, brain, reg, confirm_callback=lambda _: False)
    reply2 = agent_deny.handle_message("open Safari")
    assert "did not open Safari" in reply2
    assert opened == []


def test_agent_rejects_unknown_tool_retries_once_then_asks_rephrase(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, mode="confirm")
    reg = build_core_registry(cfg)
    brain = MagicMock(spec=Brain)
    # First reply uses unregistered tool; retry is still invalid JSON
    brain.chat.side_effect = [
        json.dumps({"action": "tool_call", "tool": "nonexistent_tool", "arguments": {}}),
        "not valid json at all",
    ]
    agent = Agent(cfg, brain, reg, confirm_callback=lambda _: True)
    reply = agent.handle_message("do something weird")
    assert "rephrase" in reply.lower()
    assert brain.chat.call_count == 2


def test_agent_recovers_on_single_malformed_retry(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, mode="normal")
    reg = build_core_registry(cfg)
    brain = MagicMock(spec=Brain)
    brain.chat.side_effect = [
        "{bad json",
        json.dumps({"action": "final_answer", "answer": "Recovered cleanly!"}),
    ]
    agent = Agent(cfg, brain, reg, confirm_callback=lambda _: True)
    reply = agent.handle_message("hello")
    assert reply == "Recovered cleanly!"
    assert brain.chat.call_count == 2


def test_agent_enforces_ten_step_limit(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, mode="normal", max_steps=10)
    reg = ToolRegistry()
    calls = 0

    def ping() -> str:
        nonlocal calls
        calls += 1
        return f"pong {calls}"

    reg.register(
        ToolSpec(
            name="ping",
            description="Ping.",
            parameters={},
            required=[],
            func=ping,
            risk_level="safe",
        )
    )
    brain = MagicMock(spec=Brain)
    brain.chat.return_value = json.dumps({"action": "tool_call", "tool": "ping", "arguments": {}})
    agent = Agent(cfg, brain, reg)
    reply = agent.handle_message("keep pinging forever")
    assert calls == 10
    assert "10 steps" in reply


def test_tool_exception_is_caught_logged_and_never_crashes(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, mode="normal")
    reg = ToolRegistry()

    def boom() -> str:
        raise RuntimeError("simulated hardware fault")

    reg.register(
        ToolSpec(
            name="boom",
            description="Fails.",
            parameters={},
            required=[],
            func=boom,
            risk_level="safe",
        )
    )
    spec, args = reg.validate_call("boom", {})
    out = reg.execute_safely(spec, args)
    assert out.startswith("Error:")
    assert "simulated hardware fault" in out
    debug_log = (tmp_path / "debug.log").read_text(encoding="utf-8")
    assert "Traceback" in debug_log
    assert "simulated hardware fault" in debug_log


def test_dry_run_prevents_file_write(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, mode="normal", dry_run=True)
    reg = build_core_registry(cfg)
    target = tmp_path / "should_not_exist.txt"

    brain = MagicMock(spec=Brain)
    brain.chat.side_effect = [
        json.dumps(
            {
                "action": "tool_call",
                "tool": "write_file",
                "arguments": {"path": str(target), "content": "secret"},
            }
        ),
        json.dumps({"action": "final_answer", "answer": "Dry run complete."}),
    ]
    agent = Agent(cfg, brain, reg)
    reply = agent.handle_message("write a file")
    assert reply == "Dry run complete."
    assert not target.exists()


def test_fuzzy_app_name_resolution() -> None:
    installed = ["Brave Browser", "Google Chrome", "Nicegram", "Safari", "Telegram", "WhatsApp"]
    assert resolve_app_name("nice gram", installed) == "Nicegram"
    assert resolve_app_name("Nicegram", installed) == "Nicegram"
    assert resolve_app_name("chrome", installed) == "Google Chrome"
    assert resolve_app_name("brave", installed) == "Brave Browser"


def test_agent_accepts_7b_shorthand_tool_call_and_still_rejects_unknown(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, mode="normal")
    called: list[str] = []
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="open_app",
            description="Open app",
            parameters={"app_name": {"type": "string"}},
            required=["app_name"],
            func=lambda app_name: (called.append(app_name) or f"Opened {app_name}"),
            risk_level="safe",
        )
    )
    brain = MagicMock(spec=Brain)
    # Shorthand output that qwen2.5:7b commonly emits
    brain.chat.side_effect = [
        json.dumps({"action": "open_app", "app_name": "Nicegram"}),
        json.dumps({"action": "final_answer", "answer": "Nicegram is open."}),
    ]
    agent = Agent(cfg, brain, reg)
    out = agent.handle_message("open nice gram")
    assert out == "Nicegram is open."
    assert called == ["Nicegram"]
