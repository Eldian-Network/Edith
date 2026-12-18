"""Phase 11 tests: macOS app packaging spec, build_app.sh, first-launch wizard, and README instructions."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from mac_agent.brain import Brain
from mac_agent.config import load_config
from mac_agent.setup_wizard import (
    ensure_user_data_dir,
    needs_first_launch_setup,
    run_first_launch_setup,
)

ROOT = Path(__file__).resolve().parent.parent


def test_pyinstaller_spec_has_plist_descriptions_and_excludes_ollama() -> None:
    spec_text = (ROOT / "Edith.spec").read_text(encoding="utf-8")
    assert 'name="Edith.app"' in spec_text
    assert "NSMicrophoneUsageDescription" in spec_text
    assert "NSAppleEventsUsageDescription" in spec_text
    assert "NSScreenCaptureUsageDescription" in spec_text
    assert '"ollama"' in spec_text  # excluded from bundle


def test_build_script_exists_and_runs_steps_in_order() -> None:
    script = ROOT / "build_app.sh"
    assert script.exists()
    text = script.read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    venv_idx = text.index("-m venv")
    pip_idx = text.index("requirements.txt")
    test_idx = text.index("run_regression.py")
    pyi_idx = text.index("Edith.spec")
    dmg_idx = text.index("5/5 Create Edith.dmg")
    assert venv_idx < pip_idx < test_idx < pyi_idx < dmg_idx


def test_readme_documents_gatekeeper_right_click_open() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Right-click" in readme or "right-click" in readme
    assert "Edith.app" in readme
    assert "Open" in readme
    assert "Application Support/Edith" in readme


def test_first_launch_setup_seeds_user_data_checks_ollama_and_records_touch_id(tmp_path: Path) -> None:
    user_dir = tmp_path / "Application Support" / "Edith"
    cfg_path = ensure_user_data_dir(data_dir=user_dir)
    assert cfg_path == user_dir / "config.yaml"
    cfg = load_config(cfg_path)
    assert cfg.mode == "confirm"
    assert needs_first_launch_setup(user_dir) is True

    # Simulate Ollama NOT running -> plain-English warning
    brain_down = MagicMock(spec=Brain)
    brain_down.is_ollama_running.return_value = False
    brain_down.is_model_available.return_value = False

    report_fail = run_first_launch_setup(
        cfg,
        brain=brain_down,
        authenticator=lambda r, t: (False, "failed", "cancelled"),
        prompt_fn=lambda _: "",
        display_fn=lambda _: None,
    )
    assert report_fail.ollama_ready is False
    assert "Ollama is not running" in report_fail.ollama_message
    assert report_fail.touch_id_verified is False
    assert needs_first_launch_setup(user_dir) is True

    # Simulate Ollama running + model pulled + Touch ID passing
    brain_up = MagicMock(spec=Brain)
    brain_up.is_ollama_running.return_value = True
    brain_up.is_model_available.return_value = True

    report_ok = run_first_launch_setup(
        cfg,
        brain=brain_up,
        authenticator=lambda r, t: (True, "passed", "Touch ID ok"),
        prompt_fn=lambda _: "",
        display_fn=lambda _: None,
    )
    assert report_ok.ollama_ready is True
    assert report_ok.touch_id_verified is True
    assert needs_first_launch_setup(user_dir) is False
    saved = json.loads((user_dir / "setup_state.json").read_text(encoding="utf-8"))
    assert saved["touch_id_verified"] is True
    assert saved["mode_at_setup"] == "confirm"
