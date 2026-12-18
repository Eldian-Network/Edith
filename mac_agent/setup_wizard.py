"""Phase 11: First-Launch Setup Wizard & User Data Initialization for Edith.app.

Ensures:
- All private user data (config.yaml, agent.log, debug.log, audit.log,
  trash_backup, setup_state.json) lives in ~/Library/Application Support/Edith,
  NEVER inside Edith.app.
- First launch checks Ollama is running and the configured model is pulled,
  telling the user in plain words if not.
- Walks the user one-at-a-time through granting Microphone, Accessibility,
  and Screen Recording permissions.
- Runs and records a Touch ID safety gate check before anything else runs.
- Starts in confirm mode every time until the user switches it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from mac_agent.brain import Brain
from mac_agent.config import EdithConfig, get_app_data_dir, load_config
from mac_agent.doctor import (
    check_accessibility,
    check_microphone,
    check_screen_recording,
)
from mac_agent.safety import TouchIDAuthenticator, macos_touch_id_authenticate


def ensure_user_data_dir(
    data_dir: Path | None = None,
    template_config: Path | None = None,
) -> Path:
    """Create ~/Library/Application Support/Edith (or given dir) and seed config.yaml if missing."""
    target_dir = (data_dir or get_app_data_dir()).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "trash_backup").mkdir(parents=True, exist_ok=True)
    (target_dir / ".edith_pids").mkdir(parents=True, exist_ok=True)

    cfg_path = target_dir / "config.yaml"
    if not cfg_path.exists():
        if template_config and template_config.exists():
            shutil.copy2(template_config, cfg_path)
        else:
            default_cfg = {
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
                    "dir": ".",
                    "max_bytes": 5242880,
                    "backup_count": 5,
                },
                "timeouts": {
                    "model_seconds": 60,
                    "shell_seconds": 30,
                    "ssh_seconds": 20,
                    "stt_seconds": 15,
                    "screen_control_seconds": 15,
                },
                "safety": {
                    "trash_backup_dir": "trash_backup",
                    "pid_dir": ".edith_pids",
                    "require_touch_id": True,
                },
                "bots": {},
                "server": {
                    "host": "",
                    "port": 22,
                    "user": "",
                    "key_path": "~/.ssh/id_ed25519",
                    "allowed_services": [],
                    "deploy_commands": {},
                },
                "phone": {
                    "busy_mode": False,
                    "busy_reply_message": "I am busy right now and will call you back soon.",
                    "allowed_contacts": {},
                    "allowed_shortcuts": [],
                },
                "messaging": {
                    "allowed_contacts": {},
                    "auto_send": False,
                    "trusted_contacts": [],
                    "typing_delay_min_ms": 45,
                    "typing_delay_max_ms": 130,
                },
            }
            cfg_path.write_text(yaml.safe_dump(default_cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


@dataclass
class SetupReport:
    ollama_ready: bool
    ollama_message: str
    microphone_granted: bool
    accessibility_granted: bool
    screen_recording_granted: bool
    touch_id_verified: bool
    touch_id_message: str
    state_file: Path


def check_ollama_prereq(config: EdithConfig, *, brain: Brain | None = None) -> tuple[bool, str]:
    """Verify local Ollama is running and the configured model is pulled, returning plain words."""
    b = brain or Brain(config)
    if not b.is_ollama_running():
        return (
            False,
            f"Ollama is not running at {config.ollama_url}. "
            "Start Ollama with `brew services start ollama` or open the Ollama app, then retry.",
        )
    if not b.is_model_available():
        return (
            False,
            f"Ollama is running, but model '{config.ollama_model}' is not pulled yet. "
            f"Run `ollama pull {config.ollama_model}` in Terminal, then retry.",
        )
    return True, f"Ollama is running locally and '{config.ollama_model}' is ready."


def _open_privacy_pane(pane_anchor: str) -> None:
    try:
        subprocess.run(
            ["open", f"x-apple.systempreferences:com.apple.preference.security?{pane_anchor}"],
            capture_output=True,
            timeout=5,
        )
    except Exception:
        pass


def run_first_launch_setup(
    config: EdithConfig,
    *,
    brain: Brain | None = None,
    authenticator: TouchIDAuthenticator | None = None,
    prompt_fn: Callable[[str], str] | None = None,
    display_fn: Callable[[str], None] | None = None,
    open_settings: bool = False,
) -> SetupReport:
    """Walk the user through Ollama check, permissions (one at a time), and Touch ID verification."""
    say = display_fn or print
    ask = prompt_fn or (lambda msg: input(msg))
    auth = authenticator or macos_touch_id_authenticate

    say("=== Edith First-Launch Setup ===")
    say(f"User data folder: {config.data_dir} (mode={config.mode})")

    # Step 1: Check Ollama (never bundled in Edith.app)
    ollama_ok, ollama_msg = check_ollama_prereq(config, brain=brain)
    say(f"\n[1/5] Local Ollama Check: {ollama_msg}")

    # Step 2: Microphone permission
    mic = check_microphone()
    say(f"\n[2/5] Microphone Permission: {'GRANTED' if mic.passed else 'ACTION NEEDED'} ({mic.detail})")
    if not mic.passed and open_settings:
        _open_privacy_pane("Privacy_Microphone")
        ask("Grant Microphone access to Edith, then press ENTER to continue...")
        mic = check_microphone()

    # Step 3: Accessibility permission
    acc = check_accessibility()
    say(f"\n[3/5] Accessibility Permission: {'GRANTED' if acc.passed else 'ACTION NEEDED'} ({acc.detail})")
    if not acc.passed and open_settings:
        _open_privacy_pane("Privacy_Accessibility")
        ask("Grant Accessibility access to Edith, then press ENTER to continue...")
        acc = check_accessibility()

    # Step 4: Screen Recording permission
    scr = check_screen_recording()
    say(f"\n[4/5] Screen Recording Permission: {'GRANTED' if scr.passed else 'ACTION NEEDED'} ({scr.detail})")
    if not scr.passed and open_settings:
        _open_privacy_pane("Privacy_ScreenCapture")
        ask("Grant Screen Recording access to Edith, then press ENTER to continue...")
        scr = check_screen_recording()

    # Step 5: Mandatory Touch ID safety gate verification before anything else runs
    say("\n[5/5] Touch ID Safety Gate Verification: testing LocalAuthentication now...")
    tid_ok, tid_status, tid_detail = auth(
        "Edith first-launch check: confirm Touch ID safety gate works",
        30.0,
    )
    say(f"Touch ID check result: {'PASSED' if tid_ok else 'FAILED'} ({tid_detail})")

    state_file = config.data_dir / "setup_state.json"
    state = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "ollama_ready": ollama_ok,
        "microphone_granted": mic.passed,
        "accessibility_granted": acc.passed,
        "screen_recording_granted": scr.passed,
        "touch_id_verified": tid_ok,
        "touch_id_status": tid_status,
        "mode_at_setup": config.mode,
    }
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    return SetupReport(
        ollama_ready=ollama_ok,
        ollama_message=ollama_msg,
        microphone_granted=mic.passed,
        accessibility_granted=acc.passed,
        screen_recording_granted=scr.passed,
        touch_id_verified=tid_ok,
        touch_id_message=tid_detail,
        state_file=state_file,
    )


def needs_first_launch_setup(data_dir: Path) -> bool:
    state_file = data_dir / "setup_state.json"
    if not state_file.exists():
        return True
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return not bool(data.get("touch_id_verified", False))
    except Exception:
        return True
