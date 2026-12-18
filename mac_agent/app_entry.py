"""Phase 11: Standalone macOS Application entry point for Edith.app."""

from __future__ import annotations

import fcntl
import multiprocessing
import sys
from pathlib import Path

from mac_agent.config import load_config
from mac_agent.logging_setup import setup_logging
from mac_agent.menubar import run_menubar_app
from mac_agent.setup_wizard import (
    check_ollama_prereq,
    ensure_user_data_dir,
    needs_first_launch_setup,
    run_first_launch_setup,
)

_INSTANCE_LOCK_FH = None


def _acquire_single_instance_lock(data_dir: Path) -> bool:
    """Prevent duplicate Edith.app instances from ever launching simultaneously."""
    global _INSTANCE_LOCK_FH
    lock_path = data_dir / ".edith_app.lock"
    fh = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _INSTANCE_LOCK_FH = fh
        return True
    except BlockingIOError:
        fh.close()
        return False


def _alert_macos(title: str, message: str) -> None:
    try:
        import rumps  # type: ignore

        rumps.alert(title=title, message=message)
    except Exception:
        print(f"[{title}] {message}", file=sys.stderr)


def main() -> int:
    # Mandatory for frozen PyInstaller macOS apps so worker subprocesses don't re-launch Edith
    multiprocessing.freeze_support()

    # Always store user files in ~/Library/Application Support/Edith when frozen
    template_cfg: Path | None = None
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidate = Path(sys._MEIPASS) / "config.yaml"  # type: ignore[attr-defined]
        if candidate.exists():
            template_cfg = candidate

    cfg_path = ensure_user_data_dir(template_config=template_cfg)
    if not _acquire_single_instance_lock(cfg_path.parent):
        return 0
    config = load_config(cfg_path)
    setup_logging(config)

    # First-launch Ollama + permissions + Touch ID verification
    if needs_first_launch_setup(config.data_dir):
        report = run_first_launch_setup(
            config,
            open_settings=False,
            prompt_fn=lambda _: "",
            display_fn=lambda msg: None,
        )
        if not report.ollama_ready:
            _alert_macos("Edith — Local Ollama Required", report.ollama_message)
        if not report.touch_id_verified:
            _alert_macos(
                "Edith — Touch ID Safety Gate Required",
                "Touch ID verification did not succeed during first-launch setup. "
                "Edith will remain in confirm mode until Touch ID is verified.\n\n"
                f"Detail: {report.touch_id_message}",
            )
    else:
        ok, msg = check_ollama_prereq(config)
        if not ok:
            _alert_macos("Edith — Ollama Not Ready", msg)

    run_menubar_app(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
