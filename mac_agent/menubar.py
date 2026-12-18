"""Phase 6: macOS Menu Bar App (`rumps`) for Edith.

Provides menu bar controls for:
- Start / Stop Edith
- Mute / Unmute Microphone
- Switch between Confirm Mode and Normal Mode (updates config.yaml; dangerous
  tools ALWAYS require Touch ID in both modes!)
- Busy Mode toggle (Phase 7 integration)
- Launch at Login toggle (LaunchAgent plist)
- Daily Summary generation into agent.log
- Kill Switch trigger & global hotkey
"""

from __future__ import annotations

import threading
from typing import Any

from mac_agent.config import EdithConfig
from mac_agent.logging_setup import generate_daily_summary, get_agent_logger
from mac_agent.system_controls import KillSwitch, LaunchAgentManager


class MenuBarController:
    """Pure-Python state controller for Edith's menu bar (testable headless without AppKit)."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        agent: Any | None = None,
        voice_assistant: Any | None = None,
        kill_switch: KillSwitch | None = None,
        launch_agent: LaunchAgentManager | None = None,
    ) -> None:
        self.config = config
        self.agent = agent
        self.voice_assistant = voice_assistant
        self.kill_switch = kill_switch or KillSwitch()
        self.launch_agent = launch_agent or LaunchAgentManager()
        self.running = False
        self.mic_muted = False
        self._log = get_agent_logger()

        # Wire kill switch to stop agent + voice + controller state
        self.kill_switch.register_callback(self._on_kill_switch)

    def _on_kill_switch(self) -> None:
        self.running = False
        if self.agent is not None and hasattr(self.agent, "cancel"):
            self.agent.cancel()
        if self.voice_assistant is not None and hasattr(self.voice_assistant, "stop"):
            self.voice_assistant.stop()

    def start_agent(self) -> str:
        self.kill_switch.reset()
        self.running = True
        self._log.info("Edith started from menu bar (mode=%s).", self.config.mode)
        return "Edith started"

    def stop_agent(self) -> str:
        self.running = False
        if self.agent is not None and hasattr(self.agent, "cancel"):
            self.agent.cancel()
        if self.voice_assistant is not None and hasattr(self.voice_assistant, "stop"):
            self.voice_assistant.stop()
        self._log.info("Edith stopped from menu bar.")
        return "Edith stopped"

    def toggle_mute(self) -> bool:
        self.mic_muted = not self.mic_muted
        if self.voice_assistant is not None and hasattr(self.voice_assistant, "set_muted"):
            self.voice_assistant.set_muted(self.mic_muted)
        self._log.info("Menu bar microphone muted=%s", self.mic_muted)
        return self.mic_muted

    def set_mode(self, new_mode: str) -> str:
        if new_mode not in ("confirm", "normal"):
            raise ValueError(f"Unsupported mode: {new_mode!r}")
        self.config.raw["agent"]["mode"] = new_mode
        self.config.save()
        self._log.info(
            "Safety mode switched via menu bar to '%s' (Touch ID remains mandatory for dangerous tools).",
            new_mode,
        )
        return new_mode

    def toggle_mode(self) -> str:
        target = "normal" if self.config.mode == "confirm" else "confirm"
        return self.set_mode(target)

    def toggle_busy_mode(self) -> bool:
        phone_cfg = self.config.raw.setdefault("phone", {})
        new_val = not bool(phone_cfg.get("busy_mode", False))
        phone_cfg["busy_mode"] = new_val
        self.config.save()
        self._log.info("Busy mode set to %s from menu bar.", new_val)
        return new_val

    def toggle_launch_at_login(self, *, load_now: bool = False) -> bool:
        if self.launch_agent.is_installed():
            self.launch_agent.uninstall(unload_now=load_now)
            return False
        self.launch_agent.install(
            working_dir=self.config.data_dir,
            log_dir=self.config.log_dir,
            load_now=load_now,
        )
        return True

    def write_daily_summary(self) -> str:
        return generate_daily_summary(self.config.log_dir)

    def trigger_kill_switch(self) -> int:
        return self.kill_switch.trigger()


def run_menubar_app(config: EdithConfig) -> None:
    """Launch the macOS menu bar application using rumps."""
    try:
        import rumps  # type: ignore
    except ImportError as exc:
        raise RuntimeError("rumps is not installed. Run `pip install rumps`.") from exc

    from mac_agent.agent import build_default_agent
    from mac_agent.voice import VoiceAssistant

    agent = build_default_agent(config)
    va = VoiceAssistant(config, agent)
    controller = MenuBarController(config, agent=agent, voice_assistant=va)
    controller.kill_switch.start_global_hotkey()

    class EdithMenuBarApp(rumps.App):
        def __init__(self) -> None:
            super().__init__("Edith", quit_button="Quit Edith")
            self.status_item = rumps.MenuItem("Status: Stopped")
            self.start_stop_item = rumps.MenuItem("Start Edith", callback=self.on_start_stop)
            self.mute_item = rumps.MenuItem("Mute Microphone", callback=self.on_mute)
            self.mode_item = rumps.MenuItem(self._mode_label(), callback=self.on_toggle_mode)
            self.busy_item = rumps.MenuItem(self._busy_label(), callback=self.on_toggle_busy)
            self.login_item = rumps.MenuItem(self._login_label(), callback=self.on_toggle_login)
            self.summary_item = rumps.MenuItem("Write Daily Summary", callback=self.on_summary)
            self.kill_item = rumps.MenuItem("KILL SWITCH (Stop Now)", callback=self.on_kill)

            self.menu = [
                self.status_item,
                None,
                self.start_stop_item,
                self.mute_item,
                self.mode_item,
                self.busy_item,
                None,
                self.login_item,
                self.summary_item,
                None,
                self.kill_item,
            ]
            # Periodic daily summary timer (every 6 hours)
            self._summary_timer = rumps.Timer(self._on_timer_summary, 6 * 3600)
            self._summary_timer.start()

        def _mode_label(self) -> str:
            return f"Mode: {config.mode.title()} (Click to Switch)"

        def _busy_label(self) -> str:
            busy = bool(config.raw.get("phone", {}).get("busy_mode", False))
            return f"Busy Mode: {'ON' if busy else 'OFF'}"

        def _login_label(self) -> str:
            installed = controller.launch_agent.is_installed()
            return f"Launch at Login: {'ON' if installed else 'OFF'}"

        def on_start_stop(self, _sender: Any) -> None:
            if controller.running:
                controller.stop_agent()
                self.status_item.title = "Status: Stopped"
                self.start_stop_item.title = "Start Edith"
            else:
                controller.start_agent()
                self.status_item.title = "Status: Running"
                self.start_stop_item.title = "Stop Edith"

        def on_mute(self, _sender: Any) -> None:
            muted = controller.toggle_mute()
            self.mute_item.title = "Unmute Microphone" if muted else "Mute Microphone"

        def on_toggle_mode(self, _sender: Any) -> None:
            new_mode = controller.toggle_mode()
            self.mode_item.title = self._mode_label()
            rumps.notification(
                "Edith Safety Mode",
                f"Switched to {new_mode} mode",
                "Dangerous actions still require Touch ID.",
            )

        def on_toggle_busy(self, _sender: Any) -> None:
            busy = controller.toggle_busy_mode()
            self.busy_item.title = self._busy_label()
            rumps.notification(
                "Edith Busy Mode",
                "Busy mode enabled" if busy else "Busy mode disabled",
                "Missed calls from allowed contacts will get an auto-reply." if busy else "",
            )

        def on_toggle_login(self, _sender: Any) -> None:
            enabled = controller.toggle_launch_at_login(load_now=False)
            self.login_item.title = self._login_label()
            rumps.notification(
                "Edith Launch at Login",
                "Enabled" if enabled else "Disabled",
                str(controller.launch_agent.plist_path),
            )

        def on_summary(self, _sender: Any) -> None:
            summary = controller.write_daily_summary()
            rumps.notification("Edith Daily Summary", "Written to agent.log", summary[:120])

        def _on_timer_summary(self, _timer: Any) -> None:
            threading.Thread(target=controller.write_daily_summary, daemon=True).start()

        def on_kill(self, _sender: Any) -> None:
            controller.trigger_kill_switch()
            self.status_item.title = "Status: KILLED (Stopped)"
            self.start_stop_item.title = "Start Edith"
            rumps.notification("Edith Kill Switch", "All actions halted", "Edith is stopped.")

    EdithMenuBarApp().run()
