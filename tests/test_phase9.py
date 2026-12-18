"""Phase 9 tests: WhatsApp & Telegram screen-control drafts, anti-ban rules, auto-send guard, trusted list Touch ID."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from mac_agent.config import load_config
from mac_agent.contact_matcher import ContactMatcher
from mac_agent.logging_setup import setup_logging
from mac_agent.messaging import MessagingManager, ScreenControlDriver, register_messaging_tools
from mac_agent.safety import SafetyGate
from mac_agent.tools import build_core_registry


def _make_p9_config(tmp_path: Path, *, auto_send: bool = False, trusted: list[str] | None = None):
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
        "messaging": {
            "allowed_contacts": {
                "Self": {"phone": "+15550000000", "whatsapp": "Self", "telegram": "Saved Messages"},
                "Rahul": {"phone": "+919999900000", "whatsapp": "Rahul", "telegram": "Rahul"},
            },
            "auto_send": auto_send,
            "trusted_contacts": trusted or [],
            "typing_delay_min_ms": 1,
            "typing_delay_max_ms": 2,
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_config(cfg_path)
    setup_logging(cfg)
    return cfg


def _make_recording_driver():
    scripts: list[str] = []
    sleeps: list[float] = []

    def fake_osa(script: str, timeout: float):
        scripts.append(script)
        return subprocess.CompletedProcess(["osascript"], 0, stdout="", stderr="")

    driver = ScreenControlDriver(
        delay_min_ms=20,
        delay_max_ms=40,
        sleep_fn=sleeps.append,
        osascript_fn=fake_osa,
    )
    return driver, scripts, sleeps


def test_whatsapp_draft_types_with_human_pacing_and_stops_before_send(tmp_path: Path) -> None:
    cfg = _make_p9_config(tmp_path, auto_send=False)
    driver, scripts, sleeps = _make_recording_driver()
    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    mgr = MessagingManager(cfg, safety_gate=gate, driver=driver, speak_fn=lambda _: True)

    out = mgr.draft_message(
        platform="whatsapp",
        contacts=["Rahul"],
        message="I will call back in ten minutes",
    )
    assert "waiting for you to tap Send" in out
    assert any('tell application "WhatsApp" to activate' in s for s in scripts)
    # Last script must NOT be key code 36 (Enter/Send) after typing message
    assert scripts[-1] != 'tell application "System Events" to key code 36'
    assert len(sleeps) > 5, "Human-like pacing delays must be applied!"


def test_telegram_uses_screen_control_only_and_rejects_unlisted_contact(tmp_path: Path) -> None:
    cfg = _make_p9_config(tmp_path, auto_send=False)
    driver, scripts, _ = _make_recording_driver()
    gate = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    mgr = MessagingManager(cfg, safety_gate=gate, driver=driver, speak_fn=lambda _: True)

    out = mgr.draft_message(platform="telegram", contacts=["Self"], message="Test note")
    assert "Telegram" in out
    assert "waiting for you to tap Send" in out
    assert any('tell application "Telegram" to activate' in s for s in scripts)

    with pytest.raises(ValueError, match="not on messaging.allowed_contacts"):
        mgr.draft_message(platform="telegram", contacts=["Stranger"], message="Hi")


def test_money_links_files_and_multi_recipient_require_touch_id_and_never_auto_send(tmp_path: Path) -> None:
    cfg = _make_p9_config(tmp_path, auto_send=True, trusted=["Rahul"])
    driver, scripts, _ = _make_recording_driver()
    gate_fail = SafetyGate(cfg, authenticator=lambda r, t: (False, "failed", "rejected"), display_fn=lambda _: None)
    mgr_fail = MessagingManager(cfg, safety_gate=gate_fail, driver=driver, speak_fn=lambda _: True)

    # Money blocked without Touch ID
    out_money = mgr_fail.draft_message(platform="whatsapp", contacts=["Rahul"], message="Send $500 via UPI")
    assert "blocked by touch id" in out_money.lower()
    assert scripts == []

    # Link blocked without Touch ID
    out_link = mgr_fail.draft_message(platform="whatsapp", contacts=["Rahul"], message="Check https://example.com")
    assert "blocked by touch id" in out_link.lower()
    assert scripts == []

    # Multiple recipients blocked without Touch ID
    out_multi = mgr_fail.draft_message(platform="whatsapp", contacts=["Self", "Rahul"], message="Hi all")
    assert "blocked by touch id" in out_multi.lower()
    assert scripts == []

    # File/voice note attachment blocked without Touch ID; even WITH Touch ID it stops before Send!
    vn = tmp_path / "edith_note.wav"
    vn.write_bytes(b"RIFF")
    out_file_fail = mgr_fail.draft_message(platform="whatsapp", contacts=["Rahul"], attachment_path=str(vn))
    assert "blocked by touch id" in out_file_fail.lower()

    gate_pass = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    mgr_pass = MessagingManager(cfg, safety_gate=gate_pass, driver=driver, speak_fn=lambda _: True)
    out_file_ok = mgr_pass.draft_message(platform="whatsapp", contacts=["Rahul"], attachment_path=str(vn))
    assert "waiting for you to tap Send" in out_file_ok

    # Plain text to trusted contact when auto_send=True DOES press send
    scripts.clear()
    out_auto = mgr_pass.draft_message(platform="whatsapp", contacts=["Rahul"], message="On my way")
    assert "Sent plain-text WhatsApp message to trusted contact 'Rahul'" in out_auto
    assert scripts[-1] == 'tell application "System Events" to key code 36'


def test_trusted_list_voice_commands_read_aloud_and_require_touch_id(tmp_path: Path) -> None:
    cfg = _make_p9_config(tmp_path, auto_send=False, trusted=[])
    spoken: list[str] = []

    # Touch ID fails -> trusted list MUST NOT change
    gate_fail = SafetyGate(cfg, authenticator=lambda r, t: (False, "failed", "Touch ID failed"), display_fn=lambda _: None)
    mgr_fail = MessagingManager(cfg, safety_gate=gate_fail, speak_fn=lambda t: (spoken.append(t) or True))
    res_fail = mgr_fail.modify_trusted_list("add", "Rahul")
    assert "denied" in res_fail.lower()
    assert any("Rahul" in s and "+919999900000" in s for s in spoken)
    assert load_config(cfg.config_path).raw["messaging"]["trusted_contacts"] == []

    # Touch ID passes -> adds Rahul, writes config.yaml and logs
    gate_pass = SafetyGate(cfg, authenticator=lambda r, t: (True, "passed", "ok"), display_fn=lambda _: None)
    mgr_pass = MessagingManager(cfg, safety_gate=gate_pass, speak_fn=lambda t: (spoken.append(t) or True))
    res_add = mgr_pass.modify_trusted_list("add", "Rahul")
    assert "Added Rahul" in res_add
    assert "Rahul" in load_config(cfg.config_path).raw["messaging"]["trusted_contacts"]

    # Remove Rahul with Touch ID
    res_rm = mgr_pass.modify_trusted_list("remove", "Rahul")
    assert "Removed Rahul" in res_rm
    assert load_config(cfg.config_path).raw["messaging"]["trusted_contacts"] == []

    # Registry check
    reg = build_core_registry(cfg)
    register_messaging_tools(reg, cfg, safety_gate=gate_pass, manager=mgr_pass)
    assert reg.get("trusted_list_add").risk_level == "dangerous"
    assert reg.get("trusted_list_remove").risk_level == "dangerous"
    assert reg.get("draft_voice_note_message").risk_level == "safe"


def test_draft_reply_and_voice_note_need_no_touch_id_when_user_taps_send(tmp_path: Path) -> None:
    cfg = _make_p9_config(tmp_path, auto_send=False)
    cfg.raw["messaging"]["draft_any_contact"] = True
    driver, scripts, _ = _make_recording_driver()

    touch_id_called = False

    def fail_if_called(reason: str, timeout: float):
        nonlocal touch_id_called
        touch_id_called = True
        return False, "failed", "Should not have been called for draft-only!"

    gate = SafetyGate(cfg, authenticator=fail_if_called, display_fn=lambda _: None)
    mgr = MessagingManager(cfg, safety_gate=gate, driver=driver, speak_fn=lambda _: True)

    # 1. Plain draft reply to any contact on Nicegram needs NO Touch ID and stops before Send
    out1 = mgr.draft_message(platform="nicegram", contacts=["Ankur Bhai"], message="Calling you back in 5 mins")
    assert "waiting for you to tap Send" in out1
    assert any('tell application "Nicegram" to activate' in s for s in scripts)
    assert touch_id_called is False

    # 2. Voice note draft attachment needs NO Touch ID and stops before Send
    vn = tmp_path / "edith_vn.wav"
    vn.write_bytes(b"RIFF")
    scripts.clear()
    out2 = mgr.draft_message(
        platform="whatsapp",
        contacts=["Ankur Bhai"],
        attachment_path=str(vn),
        is_voice_note_draft=True,
    )
    assert "waiting for you to tap Send" in out2
    assert touch_id_called is False
    assert scripts[-1] != 'tell application "System Events" to key code 36'


def test_screen_control_raises_clear_permission_error_when_accessibility_denied(tmp_path: Path) -> None:
    cfg = _make_p9_config(tmp_path, auto_send=False)
    cfg.raw["messaging"]["draft_any_contact"] = True

    def denied_osa(script: str, timeout: float):
        if "System Events" in script:
            return subprocess.CompletedProcess(
                ["osascript"],
                1,
                stdout="",
                stderr="execution error: System Events got an error: Edith is not allowed assistive access. (-25211)",
            )
        return subprocess.CompletedProcess(["osascript"], 0, stdout="", stderr="")

    driver = ScreenControlDriver(delay_min_ms=0, delay_max_ms=0, osascript_fn=denied_osa)
    mgr = MessagingManager(cfg, driver=driver, speak_fn=lambda _: True)

    with pytest.raises(PermissionError, match="Accessibility permission is not granted"):
        mgr.draft_message(platform="whatsapp", contacts=["Therapist"], message="I am online now!")


def test_hinglish_fuzzy_contact_matcher(tmp_path: Path) -> None:
    cfg = _make_p9_config(tmp_path)
    matcher = ContactMatcher(
        cfg,
        extra_contacts=["Ankur Bhai", "Dhruv Pratap Singh", "Pawan Rai", "Didi", "Bhabhi Ji"],
        load_macos_contacts=False,
    )
    name1, sc1 = matcher.best_match("Bahia")
    assert name1 == "Ankur Bhai" and sc1 >= 0.78

    name2, sc2 = matcher.best_match("deedi")
    assert name2 == "Didi" and sc2 >= 0.9

    name3, sc3 = matcher.best_match("babi")
    assert name3 == "Bhabhi Ji" and sc3 >= 0.78

    name4, sc4 = matcher.best_match("raahool")
    assert name4 == "Rahul" and sc4 >= 0.9

    name5, sc5 = matcher.best_match("dhruv")
    assert name5 == "Dhruv Pratap Singh" and sc5 >= 0.85

    # Unrelated name NOT in Contacts must keep its original spoken name (never match 'Pawan Rai')!
    name6, sc6 = matcher.best_match("Therapist")
    assert name6 == "Therapist" and sc6 < 0.78
