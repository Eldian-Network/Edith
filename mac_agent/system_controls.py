"""Phase 6: Kill Switch, LaunchAgent, Screen Lock, and Caffeinate (Keep Awake).

Security invariant:
- Edith NEVER implements voice-based Mac unlocking. macOS login screen stays
  protected by Touch ID and password.
- Edith MAY lock the screen on command and MAY keep the Mac awake via `caffeinate`.
- The global Kill Switch instantly stops the agent loop and terminates any active
  tool subprocess started under Edith's supervision.
"""

from __future__ import annotations

import os
import plistlib
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from mac_agent.config import EdithConfig
from mac_agent.logging_setup import get_agent_logger
from mac_agent.tools import ToolRegistry, ToolSpec

LAUNCH_AGENT_LABEL = "com.edith.macagent"


class KillSwitch:
    """Global emergency stop that halts the agent, voice listener, and active child processes."""

    def __init__(self, hotkey: str = "<cmd>+<shift>+k") -> None:
        self.hotkey = hotkey
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []
        self._active_procs: set[subprocess.Popen[Any]] = set()
        self._triggered = threading.Event()
        self._listener: Any | None = None
        self._log = get_agent_logger()

    @property
    def triggered(self) -> bool:
        return self._triggered.is_set()

    def register_callback(self, fn: Callable[[], None]) -> None:
        with self._lock:
            self._callbacks.append(fn)

    def track_process(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._active_procs.add(proc)

    def untrack_process(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._active_procs.discard(proc)

    def trigger(self) -> int:
        """Immediately halt all registered callbacks and terminate active tool processes."""
        self._triggered.set()
        self._log.warning("KILL SWITCH TRIGGERED! Halting Edith and active tool calls.")
        terminated = 0
        with self._lock:
            callbacks = list(self._callbacks)
            procs = list(self._active_procs)
            self._active_procs.clear()

        for proc in procs:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    terminated += 1
            except Exception:
                pass

        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass

        return terminated

    def reset(self) -> None:
        self._triggered.clear()

    def start_global_hotkey(self) -> bool:
        """Listen for the global hotkey via pynput (requires macOS Accessibility permission)."""
        try:
            from pynput import keyboard  # type: ignore
        except ImportError:
            self._log.warning("pynput not installed; global hotkey kill switch unavailable.")
            return False

        self._listener = keyboard.GlobalHotKeys({self.hotkey: self.trigger})
        self._listener.daemon = True
        self._listener.start()
        self._log.info("Kill switch global hotkey registered: %s", self.hotkey)
        return True

    def stop_global_hotkey(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None


class LaunchAgentManager:
    """Manage ~/Library/LaunchAgents/com.edith.macagent.plist for launch-at-login."""

    def __init__(self, agents_dir: Path | None = None, label: str = LAUNCH_AGENT_LABEL) -> None:
        self.label = label
        self.agents_dir = agents_dir or (Path.home() / "Library" / "LaunchAgents")
        self.plist_path = self.agents_dir / f"{self.label}.plist"

    def build_plist_dict(
        self,
        *,
        program_args: list[str] | None = None,
        working_dir: Path | None = None,
        log_dir: Path | None = None,
    ) -> dict[str, Any]:
        if program_args is None:
            if getattr(sys, "frozen", False):
                program_args = [sys.executable]
            else:
                program_args = [sys.executable, "-m", "mac_agent", "menubar"]
        wd = str(working_dir or Path.cwd())
        ld = log_dir or (Path.home() / "Library" / "Application Support" / "Edith")
        return {
            "Label": self.label,
            "ProgramArguments": program_args,
            "RunAtLoad": True,
            "KeepAlive": False,
            "WorkingDirectory": wd,
            "StandardOutPath": str(ld / "launchagent_stdout.log"),
            "StandardErrorPath": str(ld / "launchagent_stderr.log"),
        }

    def is_installed(self) -> bool:
        return self.plist_path.exists()

    def install(
        self,
        *,
        program_args: list[str] | None = None,
        working_dir: Path | None = None,
        log_dir: Path | None = None,
        load_now: bool = False,
    ) -> Path:
        self.agents_dir.mkdir(parents=True, exist_ok=True)
        plist_data = self.build_plist_dict(
            program_args=program_args,
            working_dir=working_dir,
            log_dir=log_dir,
        )
        with self.plist_path.open("wb") as fh:
            plistlib.dump(plist_data, fh)
        if load_now:
            subprocess.run(["launchctl", "load", str(self.plist_path)], capture_output=True, timeout=10)
        return self.plist_path

    def uninstall(self, *, unload_now: bool = False) -> bool:
        if not self.plist_path.exists():
            return False
        if unload_now:
            subprocess.run(["launchctl", "unload", str(self.plist_path)], capture_output=True, timeout=10)
        self.plist_path.unlink()
        return True


class MacPowerControls:
    """Safe macOS power/lock controls: lock screen and caffeinate (NO voice unlock)."""

    def __init__(self, runner: Callable[..., Any] | None = None) -> None:
        self._caffeinate_proc: subprocess.Popen[Any] | None = None
        self._runner = runner

    def lock_screen(self) -> str:
        """Lock the macOS screen immediately. (Voice unlock is intentionally never built.)"""
        cmd = [
            "osascript",
            "-e",
            'tell application "System Events" to keystroke "q" using {control down, command down}',
        ]
        if self._runner is not None:
            self._runner(cmd)
            return "Screen locked."
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if proc.returncode != 0:
            # Fallback to pmset displaysleepnow
            subprocess.run(["pmset", "displaysleepnow"], capture_output=True, timeout=10)
        return "Screen locked."

    def keep_awake(self, minutes: int = 60) -> str:
        """Keep the Mac awake for the requested duration using built-in `caffeinate`."""
        clamped = max(1, min(int(minutes), 720))
        seconds = clamped * 60
        self.stop_keep_awake()
        cmd = ["caffeinate", "-d", "-i", "-t", str(seconds)]
        if self._runner is not None:
            self._runner(cmd)
            return f"Keeping Mac awake for {clamped} minutes."
        self._caffeinate_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return f"Keeping Mac awake for {clamped} minutes (caffeinate pid={self._caffeinate_proc.pid})."

    def stop_keep_awake(self) -> str:
        if self._caffeinate_proc is not None and self._caffeinate_proc.poll() is None:
            pid = self._caffeinate_proc.pid
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            self._caffeinate_proc = None
            return f"Stopped keeping Mac awake (ended caffeinate pid={pid})."
        self._caffeinate_proc = None
        return "Mac was not being held awake."


def register_system_control_tools(
    registry: ToolRegistry,
    config: EdithConfig,
    *,
    safety_gate: Any | None = None,
    brain: Any | None = None,
    power_controls: MacPowerControls | None = None,
) -> MacPowerControls:
    """Register lock_screen, keep_awake, and stop_keep_awake (never unlock_screen!)."""
    controls = power_controls or MacPowerControls()

    registry.register(
        ToolSpec(
            name="lock_screen",
            description="Lock the Mac screen immediately. Touch ID / password stays required to unlock.",
            parameters={},
            required=[],
            func=controls.lock_screen,
            risk_level="safe",
            preview_fn=lambda _: "Lock the MacBook screen",
        )
    )
    registry.register(
        ToolSpec(
            name="keep_awake",
            description="Keep the Mac awake using macOS caffeinate for a set number of minutes.",
            parameters={
                "minutes": {"type": "integer", "description": "Minutes to keep awake (1 to 720, default 60)."}
            },
            required=[],
            func=controls.keep_awake,
            risk_level="safe",
            preview_fn=lambda a: f"Keep Mac awake using caffeinate for {a.get('minutes', 60)} minutes",
        )
    )
    registry.register(
        ToolSpec(
            name="stop_keep_awake",
            description="Stop macOS caffeinate so normal sleep resumes.",
            parameters={},
            required=[],
            func=controls.stop_keep_awake,
            risk_level="safe",
            preview_fn=lambda _: "Stop caffeinate and resume normal sleep",
        )
    )
    return controls
