"""Phase 7 tests: Continuity call announcements, busy mode auto-reply (known contacts ONLY), missed call log, ntfy."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import requests
import yaml

from mac_agent.config import load_config
from mac_agent.logging_setup import setup_logging
from mac_agent.phone import MissedCallManager, register_phone_tools
from mac_agent.tools import build_core_registry


def _make_p7_config(tmp_path: Path, *, busy_mode: bool = True):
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
            "ntfy_topic": "edith-private-test",
            "ntfy_server": "https://ntfy.sh",
            "busy_mode": busy_mode,
            "busy_reply_message": "I am busy right now and will call you back soon.",
            "allowed_contacts": {"Rahul": "+919999900000", "Mom": "+15551234567"},
            "allowed_shortcuts": [],
            "missed_calls_log": str(tmp_path / "missed_calls.jsonl"),
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(cfg_path)
    setup_logging(cfg)
    return cfg


def test_busy_mode_auto_replies_only_to_known_contacts_and_speaks_summary(tmp_path: Path) -> None:
    cfg = _make_p7_config(tmp_path, busy_mode=True)
    spoken: list[str] = []
    sent_messages: list[tuple[str, str]] = []

    mgr = MissedCallManager(
        cfg,
        speak_fn=lambda txt: (spoken.append(txt) or True),
        messages_sender=lambda num, msg: (sent_messages.append((num, msg)) or True),
    )

    # 1. Incoming call speaks contact name aloud
    ann = mgr.handle_incoming_call("Rahul", "+919999900000")
    assert "Rahul" in ann
    assert any("Rahul" in s for s in spoken)

    # 2. Missed call from known contact gets busy auto-reply & spoken summary
    rec_known = mgr.handle_missed_call("Rahul", "+91 99999 00000")
    assert rec_known["auto_replied"] is True
    assert len(sent_messages) == 1
    assert sent_messages[0] == ("+919999900000", "I am busy right now and will call you back soon.")
    assert "Rahul" in rec_known["spoken_summary"]

    # 3. Missed call from UNKNOWN number MUST NEVER get auto-reply!
    rec_unknown = mgr.handle_missed_call("Spam Caller", "+18005559999")
    assert rec_unknown["auto_replied"] is False
    assert rec_unknown["known_contact"] is False
    assert len(sent_messages) == 1, "Must NEVER send auto-reply to unknown numbers!"

    # 4. Both missed calls are logged cleanly for callback
    summary = mgr.get_missed_calls()
    assert "Rahul" in summary
    assert "[auto-replied]" in summary
    assert "+18005559999" in summary


def test_busy_mode_off_does_not_auto_reply(tmp_path: Path) -> None:
    cfg = _make_p7_config(tmp_path, busy_mode=False)
    sent: list[tuple[str, str]] = []
    mgr = MissedCallManager(
        cfg,
        speak_fn=lambda _: True,
        messages_sender=lambda n, m: (sent.append((n, m)) or True),
    )
    rec = mgr.handle_missed_call("Mom", "+15551234567")
    assert rec["auto_replied"] is False
    assert sent == []

    # Toggle on via tool
    out = mgr.set_busy_mode(True)
    assert "ON" in out
    assert mgr.busy_mode is True


def test_ntfy_notification_and_no_voice_cloning_or_call_answering_tools(tmp_path: Path) -> None:
    cfg = _make_p7_config(tmp_path)
    mock_http = MagicMock(spec=requests.Session)
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_http.post.return_value = mock_resp

    mgr = MissedCallManager(cfg, speak_fn=lambda _: True, http_session=mock_http)
    out = mgr.send_ntfy_notification("Edith Alert", "Missed call from Mom")
    assert "edith-private-test" in out
    mock_http.post.assert_called_once()

    reg = build_core_registry(cfg)
    register_phone_tools(reg, cfg, missed_call_manager=mgr)
    names = {t.name for t in reg.list_tools()}
    assert "set_busy_mode" in names
    assert "get_missed_calls" in names
    assert "send_phone_notification" in names
    assert not any("clone" in n or "answer_call" in n for n in names)
