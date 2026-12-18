"""Phase 8 (and Phase 7): iPhone Control, Shortcuts, Mirroring Fallback, and Missed Calls.

Phase 8 Routes (strict priority order):
1. Route 1 — Apple Shortcuts:
   - Triggers ONLY shortcuts listed in config.yaml (`phone.allowed_shortcuts`) via
     the free macOS `shortcuts` CLI (or optional Pushcut free-tier trigger).
2. Route 2 — iPhone Mirroring (fallback ONLY when no allowed shortcut exists):
   - Captures a screenshot of the macOS iPhone Mirroring window, analyzes it with
     a free local Ollama vision model, and performs macOS UI clicks/typing.
   - Always emits a clear reliability warning (slow, layout-sensitive, blocked
     while phone is in use, some apps hidden by Apple).

Safety invariant:
- Both routes pass through the Phase 4 SafetyGate.
- Any phone action involving money, deleting data, changing settings, or
  messaging people is classified as DANGEROUS and requires Touch ID.
"""

from __future__ import annotations

import base64
import json
import re
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from mac_agent.config import EdithConfig
from mac_agent.logging_setup import get_agent_logger, log_audit_event
from mac_agent.safety import SafetyGate
from mac_agent.tools import ToolRegistry, ToolSpec
from mac_agent.voice import speak_text

MIRRORING_WARNING = (
    "Warning: Using iPhone Mirroring fallback because no matching Apple Shortcut is configured. "
    "This route is slow, can break if the iPhone screen layout changes, and Apple blocks mirroring "
    "while the iPhone is being used and hides certain sensitive apps."
)

_DANGEROUS_PHONE_ACTION_RE = re.compile(
    r"\b(pay|payment|money|transfer|send\s+money|venmo|zelle|upi|bank|cash\s*app|apple\s*pay|"
    r"delete|erase|remove|wipe|clear\s+data|uninstall|"
    r"settings?|wi-?fi|bluetooth|airplane\s+mode|passcode|password|reset|privacy|"
    r"message|text|sms|imessage|whatsapp|telegram|email|mail|reply|send\s+to)\b",
    re.IGNORECASE,
)


def is_dangerous_phone_action(action_text: str, dangerous_shortcuts: list[str] | None = None) -> bool:
    """Return True if a phone shortcut or mirroring action touches money, deletion, settings, or messaging."""
    if dangerous_shortcuts and action_text in dangerous_shortcuts:
        return True
    return bool(_DANGEROUS_PHONE_ACTION_RE.search(action_text))


@dataclass
class MirroringStepResult:
    route: str
    warning: str
    vision_plan: str
    executed: bool
    detail: str


class iPhoneController:
    """Controls iPhone via Route 1 (Apple Shortcuts allowlist) with Route 2 (iPhone Mirroring) fallback."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        safety_gate: SafetyGate | None = None,
        brain: Any | None = None,
        cmd_runner: Callable[[list[str], float], subprocess.CompletedProcess[str]] | None = None,
        screenshot_fn: Callable[[], bytes] | None = None,
        click_fn: Callable[[int, int], None] | None = None,
        type_fn: Callable[[str], None] | None = None,
        http_session: requests.Session | None = None,
    ) -> None:
        self.config = config
        self.safety_gate = safety_gate
        self.brain = brain
        self._cmd_runner = cmd_runner or self._default_cmd_runner
        self._screenshot_fn = screenshot_fn or self._default_mirroring_screenshot
        self._click_fn = click_fn or self._default_click
        self._type_fn = type_fn or self._default_type
        self._http = http_session or requests.Session()
        self._log = get_agent_logger()

    @staticmethod
    def _default_cmd_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    def _phone_cfg(self) -> dict[str, Any]:
        return self.config.raw.get("phone", {})

    def allowed_shortcuts(self) -> list[str]:
        return list(self._phone_cfg().get("allowed_shortcuts", []))

    def dangerous_shortcuts(self) -> list[str]:
        return list(self._phone_cfg().get("dangerous_shortcuts", []))

    def find_matching_shortcut(self, request: str) -> str | None:
        """Find an allowed shortcut matching the user's request (exact or case-insensitive)."""
        allowed = self.allowed_shortcuts()
        req_low = request.strip().lower()
        for name in allowed:
            if name.lower() == req_low:
                return name
        for name in allowed:
            if name.lower() in req_low or req_low in name.lower():
                return name
        return None

    def _gate_if_dangerous(self, tool_name: str, action_desc: str, arguments: dict[str, Any]) -> str | None:
        """If the phone action is dangerous, enforce Phase 4 Touch ID gate; return denial msg or None."""
        if not is_dangerous_phone_action(action_desc, self.dangerous_shortcuts()):
            return None
        if self.safety_gate is None:
            return "Blocked: Touch ID SafetyGate is required for dangerous iPhone actions."
        decision = self.safety_gate.authorize_dangerous(
            tool_name=tool_name,
            arguments=arguments,
            plain_description=f"iPhone action: {action_desc}",
        )
        if not decision.allowed:
            log_audit_event(
                event_type="iphone_action_denied",
                tool_name=tool_name,
                tool_input=arguments,
                risk_level="dangerous",
                approval_required=True,
                approved=False,
                touch_id_result=decision.touch_id_status,
                result_summary=decision.reason,
            )
            return f"Denied by Touch ID safety gate: {decision.reason}"
        return None

    # --- Route 1: Apple Shortcuts ---

    def run_shortcut(self, shortcut_name: str, input_text: str = "") -> str:
        """Trigger an allowed Apple Shortcut via macOS `shortcuts` CLI (or Pushcut webhook)."""
        allowed = self.allowed_shortcuts()
        if shortcut_name not in allowed:
            allowed_str = ", ".join(allowed) or "(none configured in phone.allowed_shortcuts)"
            raise ValueError(
                f"Shortcut '{shortcut_name}' is not on the allowed list in config.yaml. "
                f"Allowed shortcuts: {allowed_str}"
            )

        denial = self._gate_if_dangerous(
            "iphone_run_shortcut",
            f"Run iPhone Shortcut '{shortcut_name}' ({input_text})" if input_text else shortcut_name,
            {"shortcut_name": shortcut_name, "input_text": input_text},
        )
        if denial:
            return denial

        timeout = self.config.timeout("screen_control")
        pushcut_url = str(self._phone_cfg().get("pushcut_webhook_url", "")).strip()

        cmd = ["shortcuts", "run", shortcut_name]
        if input_text:
            cmd.extend(["--input-path", "-"])

        try:
            proc = self._cmd_runner(cmd, timeout)
            if proc.returncode == 0:
                out = proc.stdout.strip()
                return f"[Route 1: Apple Shortcuts] Ran '{shortcut_name}'." + (f" Output: {out}" if out else "")
            if pushcut_url:
                resp = self._http.post(
                    pushcut_url,
                    json={"shortcut": shortcut_name, "input": input_text},
                    timeout=timeout,
                )
                resp.raise_for_status()
                return f"[Route 1: Pushcut] Triggered '{shortcut_name}'."
            err = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"Apple Shortcuts CLI failed for '{shortcut_name}': {err}")
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Apple Shortcut '{shortcut_name}' timed out after {timeout:.0f}s.") from exc

    # --- Route 2: iPhone Mirroring (fallback ONLY when no shortcut exists) ---

    def _default_mirroring_screenshot(self) -> bytes:
        timeout = self.config.timeout("screen_control")
        # Bring iPhone Mirroring to foreground
        self._cmd_runner(
            ["osascript", "-e", 'tell application "iPhone Mirroring" to activate'],
            timeout,
        )
        tmp = tempfile.NamedTemporaryFile(prefix="edith_mirror_", suffix=".png", delete=False)
        tmp.close()
        tmp_path = Path(tmp.name)
        try:
            proc = self._cmd_runner(["screencapture", "-x", str(tmp_path)], timeout)
            if proc.returncode != 0 or not tmp_path.exists():
                raise RuntimeError("Failed to capture iPhone Mirroring screenshot (check Screen Recording permission).")
            return tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)

    def _default_click(self, x: int, y: int) -> None:
        import Quartz  # type: ignore

        pt = Quartz.CGPoint(x, y)
        down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, pt, Quartz.kCGMouseButtonLeft)
        up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, pt, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)

    def _default_type(self, text: str) -> None:
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        timeout = self.config.timeout("screen_control")
        self._cmd_runner(
            ["osascript", "-e", f'tell application "System Events" to keystroke "{escaped}"'],
            timeout,
        )

    def run_mirroring_fallback(self, instruction: str) -> str:
        """Fallback Route 2: screenshot iPhone Mirroring, read with local Ollama vision, act."""
        denial = self._gate_if_dangerous(
            "iphone_mirroring_control",
            instruction,
            {"instruction": instruction},
        )
        if denial:
            return denial

        self._log.warning(MIRRORING_WARNING)
        if self.brain is None:
            return f"{MIRRORING_WARNING}\nError: Local Ollama vision brain is not initialized."

        png_bytes = self._screenshot_fn()
        img_b64 = base64.b64encode(png_bytes).decode("ascii")
        vision_prompt = (
            f"You are looking at the macOS iPhone Mirroring window. Goal: {instruction}\n"
            "Return JSON ONLY: "
            '{"action": "click"|"type"|"none", "x": <int>, "y": <int>, "text": "<optional>", "reason": "<short>"}'
        )
        raw_plan = self.brain.vision_analyze(img_b64, vision_prompt)

        try:
            start = raw_plan.find("{")
            end = raw_plan.rfind("}")
            plan = json.loads(raw_plan[start : end + 1]) if start != -1 and end != -1 else {}
        except json.JSONDecodeError:
            return (
                f"{MIRRORING_WARNING}\n"
                f"[Route 2: iPhone Mirroring] Vision model returned unparseable plan: {raw_plan[:200]}"
            )

        act = plan.get("action", "none")
        if act == "click" and isinstance(plan.get("x"), int) and isinstance(plan.get("y"), int):
            self._click_fn(plan["x"], plan["y"])
            detail = f"Clicked ({plan['x']}, {plan['y']}) — {plan.get('reason', '')}"
        elif act == "type" and isinstance(plan.get("text"), str):
            self._type_fn(plan["text"])
            detail = f"Typed text into iPhone Mirroring — {plan.get('reason', '')}"
        else:
            detail = f"No UI action performed ({plan.get('reason', 'target not visible or phone locked')})"

        return f"{MIRRORING_WARNING}\n[Route 2: iPhone Mirroring] {detail}"

    # --- Unified Router (Route 1 first, Route 2 ONLY as fallback) ---

    def control_iphone(self, request: str) -> str:
        """Control iPhone: uses Apple Shortcuts FIRST, iPhone Mirroring ONLY when no shortcut exists."""
        matched_shortcut = self.find_matching_shortcut(request)
        if matched_shortcut is not None:
            return self.run_shortcut(matched_shortcut)
        return self.run_mirroring_fallback(request)


@dataclass
class CallEvent:
    event_type: str  # "incoming" or "missed"
    caller_name: str
    phone_number: str
    timestamp: str


def _normalize_phone(number: str) -> str:
    return re.sub(r"[^0-9+]", "", number.strip())


class MissedCallManager:
    """Phase 7: Continuity call announcements, busy-mode Messages auto-reply, ntfy alerts, and missed call log.

    Honest limits enforced:
    - NEVER attempts voice cloning or live call answering.
    - Auto-reply sends via macOS Messages AppleScript ONLY to contacts in
      phone.allowed_contacts (or macOS Contacts), NEVER to unknown numbers.
    """

    def __init__(
        self,
        config: EdithConfig,
        *,
        speak_fn: Callable[[str], bool] | None = None,
        messages_sender: Callable[[str, str], bool] | None = None,
        http_session: requests.Session | None = None,
    ) -> None:
        self.config = config
        tts_voice = config.raw.get("voice", {}).get("tts_voice", "Samantha")
        self._speak = speak_fn or (lambda txt: speak_text(txt, voice=tts_voice))
        self._send_message = messages_sender or self._send_via_messages_applescript
        self._http = http_session or requests.Session()
        self._log = get_agent_logger()

    def _phone_cfg(self) -> dict[str, Any]:
        return self.config.raw.setdefault("phone", {})

    @property
    def busy_mode(self) -> bool:
        return bool(self._phone_cfg().get("busy_mode", False))

    @property
    def missed_log_path(self) -> Path:
        raw_p = self._phone_cfg().get("missed_calls_log", "missed_calls.jsonl")
        p = Path(raw_p).expanduser()
        return p if p.is_absolute() else (self.config.data_dir / p)

    def set_busy_mode(self, enabled: bool) -> str:
        self._phone_cfg()["busy_mode"] = bool(enabled)
        self.config.save()
        state = "ON" if enabled else "OFF"
        self._log.info("Busy mode switched %s.", state)
        return f"Busy mode is now {state}."

    def lookup_allowed_contact(self, caller_name: str = "", phone_number: str = "") -> tuple[str, str] | None:
        """Return (contact_name, number) ONLY if the caller matches phone.allowed_contacts."""
        allowed: dict[str, str] = self._phone_cfg().get("allowed_contacts", {})
        norm_num = _normalize_phone(phone_number) if phone_number else ""
        name_low = caller_name.strip().lower()

        for cname, cnum in allowed.items():
            if norm_num and _normalize_phone(str(cnum)) == norm_num:
                return cname, str(cnum)
            if name_low and cname.strip().lower() == name_low:
                return cname, str(cnum)
        return None

    def _send_via_messages_applescript(self, phone_number: str, text: str) -> bool:
        esc_num = phone_number.replace("\\", "\\\\").replace('"', '\\"')
        esc_msg = text.replace("\\", "\\\\").replace('"', '\\"')
        script = (
            'tell application "Messages"\n'
            "  set targetService to 1st account whose service type = iMessage\n"
            f'  set targetBuddy to participant "{esc_num}" of targetService\n'
            f'  send "{esc_msg}" to targetBuddy\n'
            "end tell"
        )
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=self.config.timeout("screen_control"),
        )
        return proc.returncode == 0

    def send_ntfy_notification(self, title: str, message: str) -> str:
        """Send a free notification between Mac and iPhone via ntfy.sh."""
        topic = str(self._phone_cfg().get("ntfy_topic", "")).strip()
        if not topic:
            return "ntfy_topic is not configured in config.yaml (set phone.ntfy_topic)."
        server = str(self._phone_cfg().get("ntfy_server", "https://ntfy.sh")).rstrip("/")
        resp = self._http.post(
            f"{server}/{topic}",
            data=message.encode("utf-8"),
            headers={"Title": title},
            timeout=10,
        )
        resp.raise_for_status()
        return f"Sent ntfy notification to topic '{topic}': {title}"

    def read_macos_notification_db(self, db_path: Path | None = None) -> list[dict[str, Any]]:
        """Read Continuity/FaceTime call notifications from macOS Notification Center SQLite DB."""
        if db_path is None:
            # macOS Notification Center DB path varies by macOS version
            try:
                user_dir = subprocess.check_output(["getconf", "DARWIN_USER_DIR"], text=True, timeout=3).strip()
                candidate = Path(user_dir) / "com.apple.notificationcenter" / "db2" / "db"
                if candidate.exists():
                    db_path = candidate
            except Exception:
                return []
        if db_path is None or not db_path.exists():
            return []
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3)
            cur = conn.cursor()
            cur.execute("SELECT data FROM record ORDER BY delivered_date DESC LIMIT 20")
            rows = cur.fetchall()
            conn.close()
            return [{"raw_bytes_len": len(r[0]) if r and r[0] else 0} for r in rows]
        except Exception:
            return []

    def handle_incoming_call(self, caller_name: str, phone_number: str = "") -> str:
        """Speak aloud on the Mac who is calling via Continuity."""
        matched = self.lookup_allowed_contact(caller_name, phone_number)
        display_name = matched[0] if matched else (caller_name.strip() or "an unknown caller")
        announcement = f"Incoming call from {display_name}."
        self._speak(announcement)
        self._log.info(announcement)
        return announcement

    def handle_missed_call(
        self,
        caller_name: str,
        phone_number: str,
        *,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Log a missed call, auto-reply via Messages ONLY if busy mode is ON & caller is allowed, and speak summary."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        matched = self.lookup_allowed_contact(caller_name, phone_number)
        display_name = matched[0] if matched else (caller_name.strip() or "Unknown")
        auto_replied = False
        reply_note = "busy mode off"

        if self.busy_mode:
            if matched is None:
                reply_note = "skipped (unknown number not in allowed contacts)"
            else:
                target_num = matched[1]
                reply_text = str(
                    self._phone_cfg().get(
                        "busy_reply_message",
                        "I am busy right now and will call you back soon.",
                    )
                )
                auto_replied = bool(self._send_message(target_num, reply_text))
                reply_note = "auto-reply sent via Messages" if auto_replied else "Messages AppleScript failed"

        record = {
            "timestamp": ts,
            "caller_name": display_name,
            "phone_number": phone_number,
            "known_contact": matched is not None,
            "busy_mode": self.busy_mode,
            "auto_replied": auto_replied,
            "note": reply_note,
        }
        self.missed_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.missed_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        log_audit_event(
            event_type="missed_call",
            tool_name="handle_missed_call",
            tool_input={"caller_name": display_name, "known_contact": matched is not None},
            risk_level="safe",
            approval_required=False,
            approved=True,
            result_summary=reply_note,
        )

        spoken_summary = (
            f"You missed a call from {display_name}. I sent your busy reply."
            if auto_replied
            else f"You missed a call from {display_name}."
        )
        self._speak(spoken_summary)
        record["spoken_summary"] = spoken_summary
        return record

    def get_missed_calls(self, limit: int = 20) -> str:
        """Return a formatted summary of logged missed calls so the user can call back."""
        if not self.missed_log_path.exists():
            return "No missed calls logged."
        lines = [ln.strip() for ln in self.missed_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        recent = lines[-max(1, min(int(limit), 100)) :]
        out = []
        for raw in recent:
            try:
                rec = json.loads(raw)
                replied_tag = " [auto-replied]" if rec.get("auto_replied") else ""
                out.append(
                    f"- {rec.get('timestamp')} | {rec.get('caller_name')} ({rec.get('phone_number')}){replied_tag}"
                )
            except json.JSONDecodeError:
                continue
        return "\n".join(out) if out else "No missed calls logged."


def register_phone_tools(
    registry: ToolRegistry,
    config: EdithConfig,
    *,
    safety_gate: SafetyGate | None = None,
    brain: Any | None = None,
    controller: iPhoneController | None = None,
    missed_call_manager: MissedCallManager | None = None,
) -> tuple[iPhoneController, MissedCallManager]:
    """Register Phase 8 iPhone control tools and Phase 7 missed-call / busy-mode tools."""
    ctrl = controller or iPhoneController(config, safety_gate=safety_gate, brain=brain)
    calls = missed_call_manager or MissedCallManager(config)

    allowed_sc = ctrl.allowed_shortcuts()
    shortcut_param: dict[str, Any] = {
        "type": "string",
        "description": f"Exact shortcut name from phone.allowed_shortcuts: {allowed_sc or ['(none configured)']}",
    }
    if allowed_sc:
        shortcut_param["enum"] = allowed_sc

    registry.register(
        ToolSpec(
            name="iphone_control",
            description=(
                "Control the iPhone using Route 1 (Apple Shortcuts allowlist) first, "
                "and Route 2 (iPhone Mirroring + local vision) ONLY as a fallback when no shortcut exists. "
                "Actions involving money, deleting data, settings, or messaging require Touch ID."
            ),
            parameters={
                "request": {"type": "string", "description": "What to do on the iPhone, e.g. 'play my workout playlist' or 'open Notes'."}
            },
            required=["request"],
            func=ctrl.control_iphone,
            risk_level="safe",
            preview_fn=lambda a: f"Control iPhone (Shortcuts first, Mirroring fallback): {a.get('request')}",
        )
    )
    registry.register(
        ToolSpec(
            name="iphone_run_shortcut",
            description="Run a specific allowed Apple Shortcut by exact name from config.yaml.",
            parameters={
                "shortcut_name": shortcut_param,
                "input_text": {"type": "string", "description": "Optional input string for the shortcut."},
            },
            required=["shortcut_name"],
            func=ctrl.run_shortcut,
            risk_level="safe",
            preview_fn=lambda a: f"Run allowed Apple Shortcut '{a.get('shortcut_name')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="set_busy_mode",
            description="Turn busy mode ON or OFF. When ON, missed calls from allowed contacts get an automatic Messages reply.",
            parameters={
                "enabled": {"type": "boolean", "description": "True to turn busy mode on, False to turn it off."}
            },
            required=["enabled"],
            func=calls.set_busy_mode,
            risk_level="safe",
            preview_fn=lambda a: f"Set busy mode to {'ON' if a.get('enabled') else 'OFF'}",
        )
    )
    registry.register(
        ToolSpec(
            name="get_missed_calls",
            description="List logged missed calls with time, caller name, and auto-reply status.",
            parameters={
                "limit": {"type": "integer", "description": "Max recent missed calls to return (default 20)."}
            },
            required=[],
            func=calls.get_missed_calls,
            risk_level="safe",
            preview_fn=lambda _: "Read missed calls log",
        )
    )
    registry.register(
        ToolSpec(
            name="send_phone_notification",
            description="Send a free push notification to the user's iPhone via the configured ntfy.sh topic.",
            parameters={
                "title": {"type": "string", "description": "Notification title."},
                "message": {"type": "string", "description": "Notification body text."},
            },
            required=["title", "message"],
            func=calls.send_ntfy_notification,
            risk_level="safe",
            preview_fn=lambda a: f"Send ntfy.sh notification '{a.get('title')}' to phone",
        )
    )
    return ctrl, calls
