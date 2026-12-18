"""Phase 9: WhatsApp & Telegram Screen-Control Messaging (Draft-First, Ban-Safe).

Strict safety & anti-ban invariants:
- WhatsApp: screen control ONLY on WhatsApp Desktop / Web. Drafts and stops so
  the user taps Send manually (optional auto_send is OFF by default and ONLY
  applies to trusted_contacts + plain text).
- Telegram: screen control ONLY via macOS Accessibility on Telegram Desktop.
  NEVER uses any session string, userbot, or API login on the user's account.
- Allowed-list only: Edith may only message contacts listed in config.yaml
  (`messaging.allowed_contacts`).
- Dangerous rules requiring Touch ID (and never auto-sent):
  * sending to more than one person
  * any message containing money amounts/payment terms, URLs/links, or files
  * any addition/removal on `messaging.trusted_contacts` (Edith repeats contact
    name + phone number aloud BEFORE prompting Touch ID, then persists & logs)
- Human-like typing/clicking delays so screen control is never robotic.
"""

from __future__ import annotations

import random
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from mac_agent.config import EdithConfig
from mac_agent.contact_matcher import ContactMatcher
from mac_agent.input_control import (
    KEYCODE_A,
    KEYCODE_DELETE,
    KEYCODE_DOWN,
    KEYCODE_ESCAPE,
    KEYCODE_F,
    KEYCODE_K,
    KEYCODE_RETURN,
    activate_mac_app,
    click_point,
    get_app_window_bounds,
    get_focused_ax_info,
    inspect_app_ax_elements,
    paste_file_clipboard,
    paste_text_clipboard,
    post_keycode,
    type_unicode_human,
)
from mac_agent.logging_setup import get_agent_logger, log_audit_event
from mac_agent.safety import SafetyGate
from mac_agent.tools import ToolRegistry, ToolSpec
from mac_agent.voice import speak_text

_LINK_RE = re.compile(r"(https?://|www\.|\b[a-z0-9-]+\.(com|org|net|io|in|co|me|ly|gg|app)/?)", re.IGNORECASE)
_MONEY_RE = re.compile(
    r"(\$|₹|€|£|\b(usd|inr|rs\.?|rupees?|dollars?|pay|paid|payment|transfer|upi|venmo|zelle|send\s+\d+|money|bank|account\s+number|otp)\b)",
    re.IGNORECASE,
)


def message_contains_link(text: str) -> bool:
    return bool(_LINK_RE.search(text))


def message_contains_money(text: str) -> bool:
    return bool(_MONEY_RE.search(text))


@dataclass
class DraftResult:
    platform: str
    contact: str
    typed: bool
    attached_file: str | None
    sent: bool
    waiting_for_user_send: bool
    detail: str


class ScreenControlDriver:
    """macOS Accessibility screen-control driver with human-like pacing.

    Uses in-process Quartz CGEvent by default (so Edith.app's own Accessibility
    permission is used directly — avoids macOS `osascript is not allowed to send
    keystrokes (1002)` errors). Supports `osascript_fn` injection for unit tests.
    """

    def __init__(
        self,
        *,
        delay_min_ms: int = 45,
        delay_max_ms: int = 130,
        timeout: float = 15.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        osascript_fn: Callable[[str, float], subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.delay_min_ms = max(0, int(delay_min_ms))
        self.delay_max_ms = max(self.delay_min_ms, int(delay_max_ms))
        self.timeout = timeout
        self._sleep = sleep_fn
        self._custom_osascript = osascript_fn
        self._osascript = osascript_fn or self._default_osascript

    @staticmethod
    def _default_osascript(script: str, timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def _run_osa(self, script: str) -> str:
        """Execute AppleScript (used when custom osascript_fn is injected in tests)."""
        proc = self._osascript(script, self.timeout)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip() or f"osascript exited with code {proc.returncode}"
            if (
                "not allowed assistive access" in err.lower()
                or "not allowed to send keystrokes" in err.lower()
                or "-25211" in err
                or "-1719" in err
                or "(1002)" in err
            ):
                raise PermissionError(
                    "macOS Accessibility permission is not granted for Edith. "
                    "Open System Settings -> Privacy & Security -> Accessibility, "
                    "remove & re-add Edith.app (turn ON), then try again."
                )
            if "not authorized to send apple events" in err.lower() or "-1743" in err:
                raise PermissionError(
                    "macOS Automation permission is not granted for Edith. "
                    "Open System Settings -> Privacy & Security -> Automation and enable Edith."
                )
            raise RuntimeError(f"Screen control failed: {err}")
        return proc.stdout.strip()

    def human_pause(self, multiplier: float = 1.0) -> float:
        ms = random.uniform(self.delay_min_ms, self.delay_max_ms) * multiplier
        sec = ms / 1000.0
        if sec > 0:
            self._sleep(sec)
        return sec

    @staticmethod
    def _esc(text: str) -> str:
        return text.replace("\\", "\\\\").replace('"', '\\"')

    def activate_app(self, app_name: str) -> None:
        if self._custom_osascript is not None:
            self._run_osa(f'tell application "{self._esc(app_name)}" to activate')
        else:
            activate_mac_app(app_name, timeout=self.timeout)
        self.human_pause(4.0)

    def open_chat(self, app_name: str, search_query: str) -> None:
        """Open chat search in WhatsApp/Telegram/Nicegram Desktop, select contact, focus message box."""
        self.activate_app(app_name)
        if self._custom_osascript is not None:
            if app_name == "WhatsApp":
                self._run_osa(
                    'tell application "System Events" to tell process "WhatsApp" to keystroke "f" using {command down}'
                )
                self.human_pause(3.0)
                self._run_osa('tell application "System Events" to keystroke "a" using {command down}')
                self.human_pause(1.0)
                self.type_human(search_query)
                self.human_pause(5.0)
                self._run_osa('tell application "System Events" to key code 125')
                self.human_pause(1.5)
                self._run_osa('tell application "System Events" to key code 36')
                self.human_pause(3.5)
            else:
                self._run_osa('tell application "System Events" to keystroke "k" using {command down}')
                self.human_pause(2.5)
                self.type_human(search_query)
                self.human_pause(3.5)
                self._run_osa('tell application "System Events" to key code 36')
                self.human_pause(2.5)
            return

        # Live macOS path: native in-process Quartz CGEvent + Accessibility UI tree
        if app_name == "WhatsApp":
            self._open_whatsapp_chat_and_focus_composer(search_query)
        else:
            post_keycode(KEYCODE_K, cmd=True)
            self._sleep(0.3)
            post_keycode(KEYCODE_A, cmd=True)
            self._sleep(0.08)
            post_keycode(KEYCODE_DELETE)
            self._sleep(0.1)
            paste_text_clipboard(search_query, sleep_fn=self._sleep)
            self._sleep(0.65)
            post_keycode(KEYCODE_RETURN)
            self._sleep(0.4)

    def _open_whatsapp_chat_and_focus_composer(self, search_query: str) -> None:
        """Select a WhatsApp chat via Accessibility UI inspection and focus 'Compose message'."""
        q_low = search_query.strip().lower()
        bounds = get_app_window_bounds("WhatsApp")
        if bounds is None:
            self._sleep(0.45)
            bounds = get_app_window_bounds("WhatsApp")

        wx, wy, ww, wh = bounds if bounds is not None else (0, 33, 1440, 860)
        elements = inspect_app_ax_elements("WhatsApp")

        def _is_chat_open(elems: list[dict[str, object]]) -> bool:
            for el in elems:
                desc = str(el.get("desc", "")).lower()
                title = str(el.get("title", "")).lower()
                role = str(el.get("role", ""))
                if f"messages in chat with {q_low}" in desc:
                    return True
                if (
                    role == "AXButton"
                    and bool(el.get("has_rect"))
                    and float(el.get("x", 0)) > wx + ww * 0.4
                    and float(el.get("y", 0)) < wy + 95
                    and (desc == q_low or title == q_low)
                ):
                    return True
            return False

        def _find_sidebar_row(elems: list[dict[str, object]], min_y: float) -> tuple[int, int] | None:
            exact: tuple[int, int] | None = None
            partial: tuple[int, int] | None = None
            for el in elems:
                if not bool(el.get("has_rect")):
                    continue
                x = float(el.get("x", 0))
                y = float(el.get("y", 0))
                h = float(el.get("h", 0))
                if x >= wx + ww * 0.45 or y < min_y or h < 24 or h > 140:
                    continue
                desc = str(el.get("desc", "")).lower()
                title = str(el.get("title", "")).lower()
                if not desc and not title:
                    continue
                # Click squarely inside the Chats middle column (avoid left navigation rail)
                click_x = max(int(el.get("cx", 0)), wx + int(ww * 0.28))
                click_y = int(el.get("cy", 0))
                if desc == q_low or title == q_low:
                    exact = (click_x, click_y)
                    break
                if partial is None and (q_low in desc or q_low in title):
                    partial = (click_x, click_y)
            return exact or partial

        def _find_search_field(elems: list[dict[str, object]]) -> dict[str, object] | None:
            for el in elems:
                if not bool(el.get("has_rect")):
                    continue
                subrole = str(el.get("subrole", ""))
                desc = str(el.get("desc", "")).lower()
                if subrole == "AXSearchField" or (desc == "search" and float(el.get("y", 0)) < wy + 150):
                    return el
            return None

        def _find_compose_box(elems: list[dict[str, object]]) -> tuple[int, int] | None:
            fallback: tuple[int, int] | None = None
            for el in elems:
                if not bool(el.get("has_rect")):
                    continue
                role = str(el.get("role", ""))
                desc = str(el.get("desc", "")).lower()
                if role == "AXTextArea" and ("compose" in desc or "message" in desc):
                    return int(el.get("cx", 0)), int(el.get("cy", 0))
                if (
                    role == "AXTextArea"
                    and float(el.get("x", 0)) > wx + ww * 0.4
                    and float(el.get("y", 0)) > wy + wh - 160
                ):
                    fallback = (int(el.get("cx", 0)), int(el.get("cy", 0)))
            return fallback

        if not _is_chat_open(elements):
            row = _find_sidebar_row(elements, min_y=wy + 125)
            if row is not None:
                click_point(row[0], row[1])
                self._sleep(0.45)
            else:
                search_el = _find_search_field(elements)
                if search_el is not None:
                    click_point(int(search_el["cx"]), int(search_el["cy"]))
                    search_bottom = float(search_el["y"]) + float(search_el["h"])
                else:
                    post_keycode(KEYCODE_F, cmd=True)
                    search_bottom = float(wy + 125)
                self._sleep(0.25)
                post_keycode(KEYCODE_A, cmd=True)
                self._sleep(0.08)
                post_keycode(KEYCODE_DELETE)
                self._sleep(0.1)
                paste_text_clipboard(search_query, sleep_fn=self._sleep)
                self._sleep(0.85)

                elements = inspect_app_ax_elements("WhatsApp")
                row = _find_sidebar_row(elements, min_y=search_bottom + 5)
                if row is not None:
                    click_point(row[0], row[1])
                else:
                    click_point(wx + int(ww * 0.28), int(search_bottom + 75))
                self._sleep(0.45)

        # Always click the 'Compose message' input box and verify focus left the Search bar
        elements = inspect_app_ax_elements("WhatsApp")
        compose = _find_compose_box(elements)
        target_pt = compose if compose is not None else (wx + int(ww * 0.65), wy + wh - 32)
        click_point(target_pt[0], target_pt[1])
        self._sleep(0.3)

        focused = get_focused_ax_info("WhatsApp")
        if focused.get("subrole") == "AXSearchField" or focused.get("desc", "").lower() == "search":
            post_keycode(KEYCODE_ESCAPE)
            self._sleep(0.2)
            click_point(target_pt[0], target_pt[1])
            self._sleep(0.3)

    def type_human(self, text: str) -> None:
        """Type text in natural chunks with randomized human-like pacing."""
        if self._custom_osascript is not None:
            idx = 0
            while idx < len(text):
                chunk_len = random.randint(2, 5)
                chunk = text[idx : idx + chunk_len]
                idx += chunk_len
                self._run_osa(
                    f'tell application "System Events" to keystroke "{self._esc(chunk)}"'
                )
                self.human_pause(1.0)
            return

        type_unicode_human(
            text,
            delay_min_ms=min(self.delay_min_ms, 30),
            delay_max_ms=min(self.delay_max_ms, 80),
            sleep_fn=self._sleep,
        )

    def attach_file_via_clipboard(self, file_path: Path) -> None:
        """Copy file to macOS clipboard and paste into active chat without pressing Send."""
        if self._custom_osascript is not None:
            posix = self._esc(str(file_path.resolve()))
            self._run_osa(f'set the clipboard to (POSIX file "{posix}")')
            self.human_pause(2.0)
            self._run_osa('tell application "System Events" to keystroke "v" using {command down}')
            self.human_pause(3.0)
            return

        paste_file_clipboard(file_path, sleep_fn=self._sleep)
        self._sleep(0.4)

    def press_send(self) -> None:
        self.human_pause(2.0)
        if self._custom_osascript is not None:
            self._run_osa('tell application "System Events" to key code 36')
        else:
            post_keycode(KEYCODE_RETURN)


class MessagingManager:
    """Draft-first WhatsApp & Telegram messaging via macOS screen control only."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        safety_gate: SafetyGate | None = None,
        driver: ScreenControlDriver | None = None,
        speak_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self.config = config
        self.safety_gate = safety_gate
        msg_cfg = self._msg_cfg()
        self.driver = driver or ScreenControlDriver(
            delay_min_ms=int(msg_cfg.get("typing_delay_min_ms", 45)),
            delay_max_ms=int(msg_cfg.get("typing_delay_max_ms", 130)),
            timeout=config.timeout("screen_control"),
        )
        self.contact_matcher = ContactMatcher(
            config,
            load_macos_contacts=(driver is None),
        )
        tts_voice = config.raw.get("voice", {}).get("tts_voice", "Samantha")
        self._speak = speak_fn or (lambda txt: speak_text(txt, voice=tts_voice))
        self._log = get_agent_logger()

    def _msg_cfg(self) -> dict[str, Any]:
        return self.config.raw.setdefault("messaging", {})

    def allowed_contacts(self) -> dict[str, dict[str, Any]]:
        return dict(self._msg_cfg().get("allowed_contacts", {}))

    def trusted_contacts(self) -> list[str]:
        return list(self._msg_cfg().get("trusted_contacts", []))

    def auto_send_enabled(self) -> bool:
        return bool(self._msg_cfg().get("auto_send", False))

    def _resolve_contact(self, contact_name: str) -> tuple[str, dict[str, Any]] | None:
        allowed = self.allowed_contacts()
        target = contact_name.strip().lower()
        for cname, info in allowed.items():
            if cname.strip().lower() == target:
                return cname, (info if isinstance(info, dict) else {"phone": str(info)})
        return None

    def _is_trusted(self, canonical_name: str) -> bool:
        return any(t.strip().lower() == canonical_name.lower() for t in self.trusted_contacts())

    def draft_any_contact_enabled(self) -> bool:
        return bool(self._msg_cfg().get("draft_any_contact", False))

    def draft_message(
        self,
        *,
        platform: str,
        contacts: list[str],
        message: str = "",
        attachment_path: str | None = None,
        is_voice_note_draft: bool = False,
    ) -> str:
        """Draft a message or voice note and STOP so the user taps Send.

        - Drafting a plain reply or Edith voice note to a contact requires NO Touch ID
          because Edith never presses Send (the user reviews and taps Send themselves).
        - Money, links, non-voice-note file attachments, and multiple recipients
          still require Touch ID and never auto-send.
        - Optional auto_send applies ONLY when messaging.auto_send=true, contact is
          in messaging.trusted_contacts, and the message is plain text.
        """
        plat = platform.strip().lower()
        if plat not in ("whatsapp", "telegram", "nicegram"):
            raise ValueError("Platform must be 'whatsapp', 'telegram', or 'nicegram'.")
        if not contacts:
            raise ValueError("At least one contact name is required.")

        # 1. Resolve contacts (with Hinglish fuzzy matching against Contacts, Notes, and config.yaml)
        resolved: list[tuple[str, dict[str, Any]]] = []
        for raw_c in contacts:
            found = self._resolve_contact(raw_c)
            if found is None:
                matched_name, score = self.contact_matcher.best_match(raw_c)
                found_fuzzy = self._resolve_contact(matched_name) if score >= 0.78 else None
                if found_fuzzy is not None:
                    resolved.append(found_fuzzy)
                elif self.draft_any_contact_enabled():
                    best = matched_name if score >= 0.78 else raw_c.strip()
                    resolved.append((best, {plat: best}))
                else:
                    allowed_names = ", ".join(sorted(self.allowed_contacts().keys())) or "(none configured)"
                    raise ValueError(
                        f"Contact '{raw_c}' is not on messaging.allowed_contacts in config.yaml. "
                        f"Edith may only message allowed contacts: {allowed_names}"
                    )
            else:
                resolved.append(found)

        # 2. Check danger rules: multiple recipients, money, links, or non-voice-note file attachment
        has_multiple = len(resolved) > 1
        has_money = message_contains_money(message)
        has_link = message_contains_link(message)
        has_file = bool(attachment_path)

        file_obj: Path | None = None
        if has_file:
            file_obj = Path(str(attachment_path)).expanduser().resolve()
            if not file_obj.exists() or not file_obj.is_file():
                raise FileNotFoundError(f"Attachment file not found: {file_obj}")

        reasons: list[str] = []
        if has_multiple:
            reasons.append("multiple recipients")
        if has_money:
            reasons.append("money/payment content")
        if has_link:
            reasons.append("URL/link content")
        # Voice note drafts (where user taps Send) do NOT need Touch ID; arbitrary files still do
        if has_file and not is_voice_note_draft:
            reasons.append("file attachment")

        is_dangerous = bool(reasons)
        if is_dangerous:
            if self.safety_gate is None:
                return f"Blocked: Touch ID SafetyGate required for dangerous message ({', '.join(reasons)})."
            names_str = ", ".join(c[0] for c in resolved)
            decision = self.safety_gate.authorize_dangerous(
                tool_name=f"message_{plat}",
                arguments={"platform": plat, "contacts": [c[0] for c in resolved], "has_file": has_file},
                plain_description=f"Draft {plat.title()} message to {names_str} (flags: {', '.join(reasons)})",
            )
            if not decision.allowed:
                log_audit_event(
                    event_type="message_denied",
                    tool_name=f"message_{plat}",
                    tool_input={"contacts": [c[0] for c in resolved], "reasons": reasons},
                    risk_level="dangerous",
                    approval_required=True,
                    approved=False,
                    touch_id_result=decision.touch_id_status,
                    result_summary=decision.reason,
                )
                return f"Message blocked by Touch ID: {decision.reason}"

        app_map = {"whatsapp": "WhatsApp", "telegram": "Telegram", "nicegram": "Nicegram"}
        app_name = app_map[plat]
        summaries: list[str] = []
        last_auto_sent = False

        for canonical_name, info in resolved:
            handle = str(info.get(plat) or canonical_name)
            self.driver.open_chat(app_name, handle)

            if file_obj is not None:
                self.driver.attach_file_via_clipboard(file_obj)
            if message:
                self.driver.type_human(message)

            # Auto-send ONLY when ALL conditions hold:
            # 1) messaging.auto_send is True in config.yaml
            # 2) single recipient, plain text ONLY (no money, no links, no files/voice notes)
            # 3) contact is on messaging.trusted_contacts
            can_auto_send = (
                self.auto_send_enabled()
                and not is_dangerous
                and not has_file
                and not is_voice_note_draft
                and self._is_trusted(canonical_name)
                and bool(message)
            )
            last_auto_sent = can_auto_send
            if can_auto_send:
                self.driver.press_send()
                summaries.append(f"Sent plain-text {app_name} message to trusted contact '{canonical_name}'.")
            else:
                attach_note = f" and attached '{file_obj.name}'" if file_obj else ""
                summaries.append(
                    f"Drafted in {app_name} chat with '{canonical_name}'{attach_note} "
                    "and stopped — waiting for you to tap Send."
                )

        result_text = "\n".join(summaries)
        log_audit_event(
            event_type="message_drafted",
            tool_name=f"message_{plat}",
            tool_input={"contacts": [c[0] for c in resolved], "auto_sent": last_auto_sent if len(resolved) == 1 else False},
            risk_level="dangerous" if is_dangerous else "safe",
            approval_required=is_dangerous,
            approved=True,
            result_summary=result_text,
        )
        return result_text

    # --- Trusted List Management (ALWAYS dangerous + spoken readback + Touch ID) ---

    def modify_trusted_list(self, action: str, contact_name: str) -> str:
        """Add or remove a contact on messaging.trusted_contacts. ALWAYS requires Touch ID + readback."""
        act = action.strip().lower()
        if act not in ("add", "remove"):
            raise ValueError("Action must be 'add' or 'remove'.")

        found = self._resolve_contact(contact_name)
        if found is None:
            raise ValueError(
                f"Contact '{contact_name}' is not in messaging.allowed_contacts. "
                "Add them to config.yaml allowed_contacts first."
            )
        canonical_name, info = found
        phone_number = str(info.get("phone", "unknown number"))

        # Repeat contact name and phone number aloud BEFORE asking for Touch ID
        readback = (
            f"You asked to {act} {canonical_name}, phone number {phone_number}, "
            f"{'to' if act == 'add' else 'from'} your trusted list. Please confirm with Touch ID."
        )
        self._speak(readback)

        if self.safety_gate is None:
            return "Blocked: Touch ID SafetyGate is required to change the trusted list."

        decision = self.safety_gate.authorize_dangerous(
            tool_name=f"trusted_list_{act}",
            arguments={"action": act, "contact": canonical_name, "phone": phone_number},
            plain_description=f"{act.title()} '{canonical_name}' ({phone_number}) {'to' if act == 'add' else 'from'} trusted auto-send list",
        )
        if not decision.allowed:
            log_audit_event(
                event_type="trusted_list_denied",
                tool_name=f"trusted_list_{act}",
                tool_input={"contact": canonical_name, "phone": phone_number},
                risk_level="dangerous",
                approval_required=True,
                approved=False,
                touch_id_result=decision.touch_id_status,
                result_summary=decision.reason,
            )
            return f"Trusted list change denied by Touch ID: {decision.reason}"

        trusted: list[str] = list(self._msg_cfg().get("trusted_contacts", []))
        if act == "add":
            if not any(t.lower() == canonical_name.lower() for t in trusted):
                trusted.append(canonical_name)
            msg = f"Added {canonical_name} ({phone_number}) to trusted list and saved config.yaml."
        else:
            trusted = [t for t in trusted if t.lower() != canonical_name.lower()]
            msg = f"Removed {canonical_name} ({phone_number}) from trusted list and saved config.yaml."

        self._msg_cfg()["trusted_contacts"] = trusted
        self.config.save()
        self._log.info(msg)
        log_audit_event(
            event_type="trusted_list_updated",
            tool_name=f"trusted_list_{act}",
            tool_input={"contact": canonical_name, "phone": phone_number},
            risk_level="dangerous",
            approval_required=True,
            approved=True,
            touch_id_result=decision.touch_id_status,
            result_summary=msg,
        )
        return msg


def register_messaging_tools(
    registry: ToolRegistry,
    config: EdithConfig,
    *,
    safety_gate: SafetyGate | None = None,
    brain: Any | None = None,
    manager: MessagingManager | None = None,
) -> MessagingManager:
    """Register WhatsApp & Telegram screen-control tools and trusted-list management tools."""
    mgr = manager or MessagingManager(config, safety_gate=safety_gate)

    registry.register(
        ToolSpec(
            name="draft_whatsapp_message",
            description=(
                "Draft a reply or message in WhatsApp Desktop via screen control and STOP so the user taps Send. "
                "Requires no permission prompt for plain drafts."
            ),
            parameters={
                "contact": {"type": "string", "description": "Contact name to open chat with."},
                "message": {"type": "string", "description": "Message text to type into the chat."},
                "attachment_path": {"type": "string", "description": "Optional path to a file to attach."},
            },
            required=["contact"],
            func=lambda contact, message="", attachment_path=None: mgr.draft_message(
                platform="whatsapp",
                contacts=[contact],
                message=message,
                attachment_path=attachment_path,
            ),
            risk_level="safe",
            preview_fn=lambda a: f"Draft WhatsApp message to '{a.get('contact')}' (stops before Send)",
        )
    )
    registry.register(
        ToolSpec(
            name="draft_telegram_message",
            description=(
                "Draft a reply or message in Telegram or Nicegram Desktop via macOS Accessibility screen control ONLY "
                "(never session strings/userbots) and STOP so the user taps Send. No permission prompt for plain drafts."
            ),
            parameters={
                "contact": {"type": "string", "description": "Contact name to open chat with."},
                "message": {"type": "string", "description": "Message text to type into the chat."},
                "platform": {"type": "string", "enum": ["telegram", "nicegram"], "description": "Desktop client: 'telegram' or 'nicegram' (default 'telegram')."},
                "attachment_path": {"type": "string", "description": "Optional path to a file to attach."},
            },
            required=["contact"],
            func=lambda contact, message="", platform="telegram", attachment_path=None: mgr.draft_message(
                platform=platform,
                contacts=[contact],
                message=message,
                attachment_path=attachment_path,
            ),
            risk_level="safe",
            preview_fn=lambda a: f"Draft {a.get('platform', 'telegram').title()} message to '{a.get('contact')}' (stops before Send)",
        )
    )

    def draft_voice_note_message(platform: str, contact: str, text: str) -> str:
        from mac_agent.voice_notes import VoiceNoteGenerator

        vn_path = VoiceNoteGenerator(config).generate(text)
        return mgr.draft_message(
            platform=platform,
            contacts=[contact],
            message="",
            attachment_path=str(vn_path),
            is_voice_note_draft=True,
        )

    registry.register(
        ToolSpec(
            name="draft_voice_note_message",
            description=(
                "Generate a voice note in Edith's own voice, attach it as a draft in WhatsApp, Telegram, or Nicegram, "
                "and STOP so the user taps Send. Requires no Touch ID or permission prompt."
            ),
            parameters={
                "platform": {"type": "string", "enum": ["whatsapp", "telegram", "nicegram"], "description": "App to draft the voice note in."},
                "contact": {"type": "string", "description": "Contact name to draft the voice note for."},
                "text": {"type": "string", "description": "Spoken message text for Edith's voice note."},
            },
            required=["platform", "contact", "text"],
            func=draft_voice_note_message,
            risk_level="safe",
            preview_fn=lambda a: f"Draft voice note in {a.get('platform')} for '{a.get('contact')}' (stops before Send)",
        )
    )
    registry.register(
        ToolSpec(
            name="trusted_list_add",
            description="Add an allowed contact to messaging.trusted_contacts (speaks contact name & number, requires Touch ID).",
            parameters={"contact_name": {"type": "string", "description": "Contact name from allowed_contacts."}},
            required=["contact_name"],
            func=lambda contact_name: mgr.modify_trusted_list("add", contact_name),
            risk_level="dangerous",
            preview_fn=lambda a: f"Add '{a.get('contact_name')}' to trusted auto-send list",
        )
    )
    registry.register(
        ToolSpec(
            name="trusted_list_remove",
            description="Remove a contact from messaging.trusted_contacts (speaks contact name & number, requires Touch ID).",
            parameters={"contact_name": {"type": "string", "description": "Contact name to remove."}},
            required=["contact_name"],
            func=lambda contact_name: mgr.modify_trusted_list("remove", contact_name),
            risk_level="dangerous",
            preview_fn=lambda a: f"Remove '{a.get('contact_name')}' from trusted auto-send list",
        )
    )
    return mgr
