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

import subprocess
import threading
from typing import Any

from mac_agent.config import EdithConfig
from mac_agent.language import (
    SUPPORTED_LANGUAGES,
    get_conversation_language,
    set_conversation_language,
)
from mac_agent.logging_setup import generate_daily_summary, get_agent_logger
from mac_agent.system_controls import KillSwitch, LaunchAgentManager


def trigger_macos_permission_prompts() -> str:
    """Actively trigger macOS TCC prompts so Edith appears in Microphone, Automation, and Screen Recording."""
    notes: list[str] = []

    # 1. Trigger Microphone prompt via AVFoundation
    try:
        import AVFoundation  # type: ignore

        done = threading.Event()
        granted_box = {"ok": False}

        def _mic_cb(granted: bool) -> None:
            granted_box["ok"] = bool(granted)
            done.set()

        AVFoundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            AVFoundation.AVMediaTypeAudio, _mic_cb
        )
        done.wait(timeout=10)
        notes.append(f"Microphone: {'Granted' if granted_box['ok'] else 'Prompted (check System Settings)'}")
    except Exception as exc:
        notes.append(f"Microphone: {exc}")

    # 2. Trigger Automation prompt by sending a harmless read-only AppleEvent to System Events
    try:
        proc = subprocess.run(
            ["osascript", "-e", 'tell application "System Events" to get name of first process'],
            capture_output=True,
            text=True,
            timeout=10,
        )
        notes.append("Automation (System Events): OK" if proc.returncode == 0 else "Automation: Prompted / Denied")
    except Exception as exc:
        notes.append(f"Automation: {exc}")

    # 3. Trigger Screen Recording prompt via CGRequestScreenCaptureAccess
    try:
        import Quartz  # type: ignore

        if hasattr(Quartz, "CGRequestScreenCaptureAccess"):
            ok = bool(Quartz.CGRequestScreenCaptureAccess())
            notes.append(f"Screen Recording: {'Granted' if ok else 'Prompted (check System Settings)'}")
    except Exception:
        pass

    return "\n".join(notes)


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

    def set_language(self, language: str) -> str:
        canonical, _reply = set_conversation_language(self.config, language)
        if self.agent is not None and hasattr(self.agent, "refresh_system_prompt"):
            self.agent.refresh_system_prompt()
        self._log.info("Conversation language switched via menu bar to '%s'.", canonical)
        return canonical

    def cycle_language(self) -> str:
        cur = get_conversation_language(self.config)
        idx = SUPPORTED_LANGUAGES.index(cur) if cur in SUPPORTED_LANGUAGES else 0
        nxt = SUPPORTED_LANGUAGES[(idx + 1) % len(SUPPORTED_LANGUAGES)]
        return self.set_language(nxt)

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
    from mac_agent.voice import HandsFreeVoiceLoop, VoiceAssistant, VoiceTurnResult, record_microphone_wav
    import queue

    ui_queue: queue.Queue[tuple[str, str]] = queue.Queue()

    def _gui_confirm(prompt_text: str) -> bool:
        # In normal mode, safe tools never call this; dangerous tools go straight to Touch ID.
        # In confirm mode from background thread, avoid calling AppKit modal off main thread.
        if threading.current_thread() is threading.main_thread():
            resp = rumps.alert(
                title="Edith — Confirm Action",
                message=prompt_text,
                ok="Allow",
                cancel="Deny",
            )
            return resp == 1
        # Off main thread in confirm mode: use osascript native dialog (thread-safe!)
        esc = prompt_text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
        proc = subprocess.run(
            [
                "osascript",
                "-e",
                f'display dialog "{esc}" with title "Edith — Confirm Action" buttons {{"Deny", "Allow"}} default button "Allow"',
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return proc.returncode == 0 and "Allow" in proc.stdout

    agent = build_default_agent(config, confirm_callback=_gui_confirm)
    va = VoiceAssistant(config, agent)
    hands_free = HandsFreeVoiceLoop(
        va,
        on_status=lambda st: ui_queue.put(("status", st)),
        on_turn=lambda res: ui_queue.put(("turn", f"{res.command} -> {res.reply[:120]}")),
    )
    controller = MenuBarController(config, agent=agent, voice_assistant=va)
    controller.kill_switch.register_callback(hands_free.stop)
    controller.kill_switch.start_global_hotkey()

    class EdithMenuBarApp(rumps.App):
        def __init__(self) -> None:
            super().__init__("Edith", quit_button="Quit Edith")
            self.status_item = rumps.MenuItem("Status: Starting hands-free voice...")
            self.last_cmd_item = rumps.MenuItem("Last: (say 'Hey Edith' + command)")
            self.ask_item = rumps.MenuItem("Ask Edith (Type Command)...", callback=self.on_ask_edith)
            self.talk_item = rumps.MenuItem("Talk to Edith (Push-to-Talk 5s)", callback=self.on_talk_edith)
            self.perms_item = rumps.MenuItem("Request Mac Permissions...", callback=self.on_request_permissions)
            self.start_stop_item = rumps.MenuItem("Stop Edith", callback=self.on_start_stop)
            self.mute_item = rumps.MenuItem("Mute Microphone", callback=self.on_mute)
            self.lang_item = rumps.MenuItem(self._language_label(), callback=self.on_cycle_language)
            self.mode_item = rumps.MenuItem(self._mode_label(), callback=self.on_toggle_mode)
            self.busy_item = rumps.MenuItem(self._busy_label(), callback=self.on_toggle_busy)
            self.login_item = rumps.MenuItem(self._login_label(), callback=self.on_toggle_login)
            self.summary_item = rumps.MenuItem("Write Daily Summary", callback=self.on_summary)
            self.kill_item = rumps.MenuItem("KILL SWITCH (Stop Now)", callback=self.on_kill)

            self.menu = [
                self.status_item,
                self.last_cmd_item,
                None,
                self.ask_item,
                self.talk_item,
                self.perms_item,
                None,
                self.start_stop_item,
                self.mute_item,
                self.lang_item,
                self.mode_item,
                self.busy_item,
                None,
                self.login_item,
                self.summary_item,
                None,
                self.kill_item,
            ]
            # Auto-start Edith & hands-free wake-word listener immediately on app launch
            controller.start_agent()
            hands_free.start()

            # Main-thread UI status sync timer (thread-safe AppKit updates)
            self._ui_timer = rumps.Timer(self._drain_ui_queue, 0.3)
            self._ui_timer.start()

            # Periodic daily summary timer (every 6 hours)
            self._summary_timer = rumps.Timer(self._on_timer_summary, 6 * 3600)
            self._summary_timer.start()

        def _drain_ui_queue(self, _timer: Any) -> None:
            while True:
                try:
                    kind, val = ui_queue.get_nowait()
                except queue.Empty:
                    break
                if kind == "status":
                    if val == "listening":
                        self.title = "Edith 🔇" if controller.mic_muted else "Edith 🎙"
                        self.status_item.title = "Status: Listening ('Hey Edith')"
                    elif val == "loading":
                        self.title = "Edith …"
                        self.status_item.title = "Status: Loading local Whisper model..."
                    elif val == "thinking":
                        self.title = "Edith 💭"
                        self.status_item.title = "Status: Thinking..."
                    elif val == "speaking":
                        self.title = "Edith 🔊"
                        self.status_item.title = "Status: Speaking..."
                    elif val == "mic_denied":
                        self.title = "Edith ⚠️"
                        self.status_item.title = "Status: Mic permission needed"
                    elif val == "stopped":
                        self.title = "Edith ⏸"
                        self.status_item.title = "Status: Stopped"
                elif kind == "turn":
                    self.last_cmd_item.title = f"Last: {val[:70]}"
                    self.lang_item.title = self._language_label()

        def on_ask_edith(self, _sender: Any) -> None:
            win = rumps.Window(
                message="Type a command or question for Edith:",
                title="Ask Edith",
                default_text="",
                ok="Send",
                cancel="Cancel",
                dimensions=(360, 80),
            )
            res = win.run()
            if not res.clicked or not res.text.strip():
                return
            reply = agent.handle_message(res.text.strip())
            rumps.alert(title="Edith", message=reply[:1200])

        def on_talk_edith(self, _sender: Any) -> None:
            if controller.mic_muted:
                rumps.alert(title="Edith", message="Microphone is muted. Unmute it first.")
                return
            rumps.notification("Edith", "Listening...", "Speak your command now (5 seconds).")
            wav_path = None
            try:
                wav_path = record_microphone_wav(duration_seconds=5.0)
                turn = va.process_audio_file(wav_path, push_to_talk=True)
                rumps.alert(
                    title="Edith Voice",
                    message=f"Heard: {turn.transcript or '(nothing heard)'}\n\nEdith: {turn.reply}",
                )
            except Exception as exc:
                rumps.alert(title="Edith Voice Error", message=str(exc))
            finally:
                if wav_path is not None:
                    wav_path.unlink(missing_ok=True)

        def on_request_permissions(self, _sender: Any) -> None:
            summary = trigger_macos_permission_prompts()
            rumps.alert(
                title="Edith Permissions Check",
                message=(
                    f"{summary}\n\n"
                    "macOS only lists an app under Microphone and Automation after it requests them. "
                    "You can now enable Edith in System Settings → Privacy & Security."
                ),
            )

        def _language_label(self) -> str:
            lang = get_conversation_language(config)
            pretty = {"english": "English", "hindi": "Hindi (हिंदी)", "hinglish": "Hinglish (Auto)"}.get(lang, lang)
            return f"Language: {pretty} (Click to Switch)"

        def on_cycle_language(self, _sender: Any) -> None:
            new_lang = controller.cycle_language()
            self.lang_item.title = self._language_label()
            pretty = {"english": "English", "hindi": "Hindi (हिंदी)", "hinglish": "Hinglish (Auto)"}.get(new_lang, new_lang)
            rumps.notification("Edith", f"Language: {pretty}", "Edith will now listen and respond in this language.")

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
                hands_free.stop()
                self.title = "Edith ⏸"
                self.status_item.title = "Status: Stopped"
                self.start_stop_item.title = "Start Edith"
            else:
                controller.start_agent()
                hands_free.start()
                self.status_item.title = "Status: Listening ('Hey Edith')"
                self.start_stop_item.title = "Stop Edith"

        def on_mute(self, _sender: Any) -> None:
            muted = controller.toggle_mute()
            self.mute_item.title = "Unmute Microphone" if muted else "Mute Microphone"
            if controller.running:
                self.title = "Edith 🔇" if muted else "Edith 🎙"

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
