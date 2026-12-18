"""Phase 1 tests: config validation, 3-tier rotating logging, Brain local Ollama chat & memory, doctor."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests
import yaml

from mac_agent.brain import Brain, BrainError, DEFAULT_SYSTEM_PROMPT
from mac_agent.config import ConfigError, EdithConfig, load_config, validate_config
from mac_agent.doctor import run_doctor
from mac_agent.logging_setup import generate_daily_summary, log_audit_event, setup_logging


def _sample_config_dict(tmp_path: Path) -> dict:
    return {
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
            "temperature": 0.2,
        },
        "logging": {
            "dir": str(tmp_path),
            "max_bytes": 1024 * 1024,
            "backup_count": 3,
        },
        "timeouts": {
            "model_seconds": 30,
            "shell_seconds": 15,
            "ssh_seconds": 15,
            "stt_seconds": 10,
            "screen_control_seconds": 10,
        },
        "safety": {
            "trash_backup_dir": str(tmp_path / "trash_backup"),
            "pid_dir": str(tmp_path / ".edith_pids"),
            "require_touch_id": True,
        },
    }


def _write_cfg(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def test_config_loads_and_validates(tmp_path: Path) -> None:
    cfg_path = _write_cfg(tmp_path, _sample_config_dict(tmp_path))
    cfg = load_config(cfg_path)
    assert cfg.agent_name == "Edith"
    assert cfg.mode == "confirm"
    assert cfg.ollama_model == "qwen2.5:7b"
    assert cfg.dry_run is False


def test_config_rejects_missing_key_with_exact_name(tmp_path: Path) -> None:
    data = _sample_config_dict(tmp_path)
    del data["ollama"]["model"]
    with pytest.raises(ConfigError, match="ollama.model"):
        validate_config(data)


def test_config_rejects_non_local_ollama_url(tmp_path: Path) -> None:
    data = _sample_config_dict(tmp_path)
    data["ollama"]["base_url"] = "https://api.example.com"
    with pytest.raises(ConfigError, match="ollama.base_url"):
        validate_config(data)


def test_config_rejects_disabling_touch_id(tmp_path: Path) -> None:
    data = _sample_config_dict(tmp_path)
    data["safety"]["require_touch_id"] = False
    with pytest.raises(ConfigError, match="safety.require_touch_id"):
        validate_config(data)


def test_config_rejects_invalid_mode(tmp_path: Path) -> None:
    data = _sample_config_dict(tmp_path)
    data["agent"]["mode"] = "yolo"
    with pytest.raises(ConfigError, match="agent.mode"):
        validate_config(data)


def test_three_tier_rotating_logging_and_audit(tmp_path: Path) -> None:
    cfg = load_config(_write_cfg(tmp_path, _sample_config_dict(tmp_path)))
    loggers = setup_logging(cfg)
    loggers["agent"].info("Agent started")
    loggers["debug"].debug("Detailed trace info")
    log_audit_event(
        event_type="tool_call",
        tool_name="get_system_status",
        tool_input={},
        risk_level="safe",
        approval_required=True,
        approved=True,
        touch_id_result="not_required",
        result_summary="Battery 90%",
    )

    assert (tmp_path / "agent.log").exists()
    assert (tmp_path / "debug.log").exists()
    assert (tmp_path / "audit.log").exists()

    audit_lines = (tmp_path / "audit.log").read_text(encoding="utf-8").strip().splitlines()
    assert len(audit_lines) == 1
    rec = json.loads(audit_lines[0])
    assert rec["tool"] == "get_system_status"
    assert rec["approved"] is True

    summary = generate_daily_summary(tmp_path)
    assert "total_events=1" in summary
    assert "get_system_status=1" in summary


def test_brain_system_prompt_and_session_memory(tmp_path: Path) -> None:
    cfg = load_config(_write_cfg(tmp_path, _sample_config_dict(tmp_path)))
    setup_logging(cfg)

    mock_session = MagicMock(spec=requests.Session)
    resp1 = MagicMock()
    resp1.status_code = 200
    resp1.json.return_value = {"message": {"content": "Hello! I am Edith."}}
    resp2 = MagicMock()
    resp2.status_code = 200
    resp2.json.return_value = {"message": {"content": "You told me your favorite color is blue."}}
    mock_session.post.side_effect = [resp1, resp2]

    brain = Brain(cfg, session=mock_session)
    assert "careful assistant" in brain.system_prompt
    assert "only act through the tools" in brain.system_prompt

    out1 = brain.chat("Hi, my favorite color is blue.")
    assert "Edith" in out1
    out2 = brain.chat("What is my favorite color?")
    assert "blue" in out2

    # Second call must include earlier conversation history
    sent_messages = mock_session.post.call_args_list[1].kwargs["json"]["messages"]
    assert len(sent_messages) == 4  # system + user1 + assistant1 + user2
    assert sent_messages[0]["role"] == "system"
    assert sent_messages[1]["content"] == "Hi, my favorite color is blue."

    brain.reset_memory()
    assert len(brain.history) == 1


def test_brain_timeout_raises_clean_error(tmp_path: Path) -> None:
    cfg = load_config(_write_cfg(tmp_path, _sample_config_dict(tmp_path)))
    setup_logging(cfg)

    mock_session = MagicMock(spec=requests.Session)
    mock_session.post.side_effect = requests.Timeout("read timed out")
    brain = Brain(cfg, session=mock_session)

    with pytest.raises(BrainError, match="timed out"):
        brain.chat("Hello?")


def test_doctor_returns_all_ten_checks(tmp_path: Path) -> None:
    cfg_path = _write_cfg(tmp_path, _sample_config_dict(tmp_path))
    results = run_doctor(cfg_path)
    names = [r.name for r in results]
    assert len(results) == 10
    assert "Python version" in names
    assert "Config file valid" in names
    assert "Ollama running" in names
    assert "Model pulled" in names
    assert "Touch ID availability" in names
    assert "SSH to server" in names


def test_live_ollama_if_available() -> None:
    """Integration check: if local Ollama is running and model pulled, verify real local answer."""
    root_cfg = Path(__file__).resolve().parent.parent / "config.yaml"
    cfg = load_config(root_cfg)
    setup_logging(cfg)
    brain = Brain(cfg)
    if not (brain.is_ollama_running() and brain.is_model_available()):
        pytest.skip("Local Ollama or configured model not running yet")
    reply = brain.chat("Reply with the single word: LOCAL_OK")
    assert len(reply) > 0
