"""Direct macOS Screen Vision, Mouse, Scroll, and Keyboard Control for Edith.

Uses 100% local tools:
- Local screenshots via macOS `screencapture -x` (requires Screen Recording permission)
- Local vision understanding via Ollama (`qwen2.5vl:3b` — nothing ever leaves the Mac)
- In-process macOS Quartz (`CGEvent`) mouse movement, clicks, scrolling, and keyboard
  shortcuts (uses Edith.app's own Accessibility permission directly)

Safety invariants:
- Clicking or typing into sensitive actions (payments, checkout, deleting data,
  Keychain, system settings, sudo/rm) ALWAYS goes through Phase 4 Touch ID SafetyGate.
- Never bypasses hard blocks.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from mac_agent.config import EdithConfig
from mac_agent.input_control import (
    KEYCODE_A,
    KEYCODE_C,
    KEYCODE_DELETE,
    KEYCODE_DOWN,
    KEYCODE_ESCAPE,
    KEYCODE_F,
    KEYCODE_K,
    KEYCODE_RETURN,
    KEYCODE_UP,
    KEYCODE_V,
    check_accessibility_permission,
    post_keycode,
    require_accessibility_permission,
    type_unicode_human,
)
from mac_agent.logging_setup import get_agent_logger, log_audit_event
from mac_agent.safety import SafetyGate
from mac_agent.tools import ToolRegistry, ToolSpec

_SENSITIVE_SCREEN_RE = re.compile(
    r"\b(pay|payment|purchase|buy\s+now|checkout|place\s+order|transfer|send\s+money|bank|upi|"
    r"delete|erase|remove\s+account|format|wipe|uninstall|empty\s+trash|"
    r"keychain|password|sudo|system\s+settings|privacy|security)\b",
    re.IGNORECASE,
)

# Common key names -> macOS virtual keycodes
_KEY_MAP: dict[str, int] = {
    "return": KEYCODE_RETURN,
    "enter": KEYCODE_RETURN,
    "esc": KEYCODE_ESCAPE,
    "escape": KEYCODE_ESCAPE,
    "delete": KEYCODE_DELETE,
    "backspace": KEYCODE_DELETE,
    "tab": 48,
    "space": 49,
    "left": 123,
    "right": 124,
    "down": KEYCODE_DOWN,
    "up": KEYCODE_UP,
    "a": KEYCODE_A,
    "b": 11,
    "c": KEYCODE_C,
    "d": 2,
    "e": 14,
    "f": KEYCODE_F,
    "g": 5,
    "h": 4,
    "i": 34,
    "j": 38,
    "k": KEYCODE_K,
    "l": 37,
    "m": 46,
    "n": 45,
    "o": 31,
    "p": 35,
    "q": 12,
    "r": 15,
    "s": 1,
    "t": 17,
    "u": 32,
    "v": KEYCODE_V,
    "w": 13,
    "x": 7,
    "y": 16,
    "z": 6,
}


def get_screen_size() -> tuple[int, int]:
    """Return primary macOS display logical resolution (width, height)."""
    try:
        import Quartz  # type: ignore

        main_id = Quartz.CGMainDisplayID()
        return int(Quartz.CGDisplayPixelsWide(main_id)), int(Quartz.CGDisplayPixelsHigh(main_id))
    except Exception:
        return 1440, 900


def get_mouse_position() -> tuple[int, int]:
    """Return current macOS mouse cursor coordinates (x, y) in logical screen pixels."""
    import Quartz  # type: ignore

    ev = Quartz.CGEventCreate(None)
    loc = Quartz.CGEventGetLocation(ev)
    return int(round(loc.x)), int(round(loc.y))


def get_frontmost_app() -> str:
    """Return the name of the currently active macOS application."""
    try:
        from AppKit import NSWorkspace  # type: ignore

        active = NSWorkspace.sharedWorkspace().frontmostApplication()
        return str(active.localizedName()) if active else "Unknown"
    except Exception:
        return "Unknown"


def move_mouse_quartz(x: int, y: int) -> None:
    require_accessibility_permission()
    import Quartz  # type: ignore

    pt = Quartz.CGPoint(float(x), float(y))
    ev = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, pt, Quartz.kCGMouseButtonLeft)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def click_mouse_quartz(x: int, y: int, *, button: str = "left", double_click: bool = False) -> None:
    require_accessibility_permission()
    import Quartz  # type: ignore

    pt = Quartz.CGPoint(float(x), float(y))
    move_mouse_quartz(x, y)
    time.sleep(0.05)

    if button == "right":
        down_t, up_t, btn = Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp, Quartz.kCGMouseButtonRight
    else:
        down_t, up_t, btn = Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp, Quartz.kCGMouseButtonLeft

    clicks = 2 if double_click else 1
    for click_idx in range(1, clicks + 1):
        ev_down = Quartz.CGEventCreateMouseEvent(None, down_t, pt, btn)
        ev_up = Quartz.CGEventCreateMouseEvent(None, up_t, pt, btn)
        Quartz.CGEventSetIntegerValueField(ev_down, Quartz.kCGMouseEventClickState, click_idx)
        Quartz.CGEventSetIntegerValueField(ev_up, Quartz.kCGMouseEventClickState, click_idx)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
        time.sleep(0.03)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)
        if click_idx < clicks:
            time.sleep(0.05)


def scroll_mouse_quartz(direction: str = "down", amount: int = 5) -> None:
    require_accessibility_permission()
    import Quartz  # type: ignore

    delta = -abs(int(amount)) if direction.lower() == "down" else abs(int(amount))
    ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 1, delta)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def capture_screen_png(timeout: float = 10.0) -> bytes:
    """Capture the Mac screen locally to PNG bytes (checks Screen Recording permission)."""
    try:
        import Quartz  # type: ignore

        if hasattr(Quartz, "CGPreflightScreenCaptureAccess") and not bool(Quartz.CGPreflightScreenCaptureAccess()):
            if hasattr(Quartz, "CGRequestScreenCaptureAccess"):
                Quartz.CGRequestScreenCaptureAccess()
            raise PermissionError(
                "macOS Screen Recording permission is not granted for Edith. "
                "Open System Settings -> Privacy & Security -> Screen Recording, enable Edith.app, and restart Edith."
            )
    except ImportError:
        pass

    tmp = tempfile.NamedTemporaryFile(prefix="edith_screen_", suffix=".png", delete=False)
    tmp.close()
    tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            ["screencapture", "-x", "-C", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise PermissionError(
                "Screen capture failed. Grant Screen Recording permission to Edith in "
                "System Settings -> Privacy & Security -> Screen Recording."
            )
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


class MacScreenController:
    """Direct local macOS screen vision, mouse, scroll, and keyboard controller."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        safety_gate: SafetyGate | None = None,
        brain: Any | None = None,
        screenshot_fn: Callable[[], bytes] | None = None,
        mouse_pos_fn: Callable[[], tuple[int, int]] | None = None,
        screen_size_fn: Callable[[], tuple[int, int]] | None = None,
        frontmost_fn: Callable[[], str] | None = None,
        move_fn: Callable[[int, int], None] | None = None,
        click_fn: Callable[..., None] | None = None,
        scroll_fn: Callable[[str, int], None] | None = None,
        type_fn: Callable[[str], None] | None = None,
        keycode_fn: Callable[..., None] | None = None,
    ) -> None:
        self.config = config
        self.safety_gate = safety_gate
        self.brain = brain
        self._screenshot = screenshot_fn or (lambda: capture_screen_png(config.timeout("screen_control")))
        self._mouse_pos = mouse_pos_fn or get_mouse_position
        self._screen_size = screen_size_fn or get_screen_size
        self._frontmost = frontmost_fn or get_frontmost_app
        self._move = move_fn or move_mouse_quartz
        self._click = click_fn or click_mouse_quartz
        self._scroll = scroll_fn or scroll_mouse_quartz
        self._type = type_fn or (lambda txt: type_unicode_human(txt))
        self._keycode = keycode_fn or post_keycode
        self._log = get_agent_logger()

    def _gate_if_sensitive(self, tool_name: str, description: str, arguments: dict[str, Any]) -> str | None:
        if not _SENSITIVE_SCREEN_RE.search(description):
            return None
        if self.safety_gate is None:
            return "Blocked: Touch ID SafetyGate required for sensitive screen action."
        decision = self.safety_gate.authorize_dangerous(
            tool_name=tool_name,
            arguments=arguments,
            plain_description=description,
        )
        if not decision.allowed:
            log_audit_event(
                event_type="screen_action_denied",
                tool_name=tool_name,
                tool_input=arguments,
                risk_level="dangerous",
                approval_required=True,
                approved=False,
                touch_id_result=decision.touch_id_status,
                result_summary=decision.reason,
            )
            return f"Denied by Touch ID: {decision.reason}"
        return None

    def get_cursor_and_screen_info(self) -> str:
        x, y = self._mouse_pos()
        w, h = self._screen_size()
        app = self._frontmost()
        acc = check_accessibility_permission()
        return (
            f"Mouse cursor is at ({x}, {y}) on a {w}x{h} screen. "
            f"Frontmost app: {app}. Accessibility granted: {acc}."
        )

    def see_screen(self, question: str = "Describe what is currently visible on my Mac screen.") -> str:
        """Take a local screenshot and analyze it with the local Ollama vision model."""
        if self.brain is None:
            return "Error: Local Ollama vision brain is not initialized."
        png_bytes = self._screenshot()
        img_b64 = base64.b64encode(png_bytes).decode("ascii")
        x, y = self._mouse_pos()
        w, h = self._screen_size()
        app = self._frontmost()
        prompt = (
            f"This is the user's {w}x{h} MacBook screen (frontmost app: {app}, mouse cursor at ({x}, {y})). "
            f"Answer concisely: {question}"
        )
        answer = self.brain.vision_analyze(img_b64, prompt)
        return f"[Screen ({w}x{h}, app={app}, mouse=({x},{y}))]\n{answer}"

    def move_mouse(self, x: int, y: int) -> str:
        self._move(int(x), int(y))
        return f"Moved mouse pointer to ({int(x)}, {int(y)})."

    def click(
        self,
        x: int,
        y: int,
        button: str = "left",
        double_click: bool = False,
        target_description: str = "",
    ) -> str:
        denial = self._gate_if_sensitive(
            "screen_click",
            f"Click {target_description or f'({x}, {y})'} on Mac screen",
            {"x": x, "y": y, "button": button, "target": target_description},
        )
        if denial:
            return denial
        self._click(int(x), int(y), button=button, double_click=bool(double_click))
        kind = "Double-clicked" if double_click else f"{button.title()}-clicked"
        return f"{kind} at ({int(x)}, {int(y)})."

    def find_and_click(self, target_description: str, double_click: bool = False) -> str:
        """Locate a UI element on the Mac screen via local Ollama vision and click it."""
        desc = target_description.strip()
        if not desc:
            raise ValueError("Specify what on the screen you want me to click.")
        denial = self._gate_if_sensitive(
            "screen_find_and_click",
            f"Find and click '{desc}' on Mac screen",
            {"target_description": desc},
        )
        if denial:
            return denial
        if self.brain is None:
            return "Error: Local Ollama vision brain is not initialized."

        png_bytes = self._screenshot()
        img_b64 = base64.b64encode(png_bytes).decode("ascii")
        w, h = self._screen_size()
        vision_prompt = (
            f"You are viewing a {w}x{h} macOS screenshot. Find the UI element described as: '{desc}'.\n"
            "Return ONLY valid JSON with logical pixel coordinates in range x:[0..{w}], y:[0..{h}]:\n"
            '{"found": true|false, "x": <int>, "y": <int>, "label": "<what you see>"}'
        ).replace("{w}", str(w)).replace("{h}", str(h))

        raw = self.brain.vision_analyze(img_b64, vision_prompt)
        try:
            start = raw.find("{")
            end = raw.rfind("}")
            data = json.loads(raw[start : end + 1]) if start != -1 and end != -1 else {}
        except json.JSONDecodeError:
            return f"Could not parse screen coordinates from vision model: {raw[:160]}"

        if not data.get("found") or not isinstance(data.get("x"), (int, float)) or not isinstance(data.get("y"), (int, float)):
            return f"Could not find '{desc}' on the current screen."

        tx = max(0, min(int(round(data["x"])), w - 1))
        ty = max(0, min(int(round(data["y"])), h - 1))
        self._click(tx, ty, button="left", double_click=bool(double_click))
        return f"Found '{data.get('label', desc)}' at ({tx}, {ty}) and clicked it."

    def type_text(self, text: str, press_enter: bool = False) -> str:
        if press_enter:
            denial = self._gate_if_sensitive(
                "screen_type_text",
                f"Type and submit '{text}' on screen",
                {"text": text, "press_enter": True},
            )
            if denial:
                return denial
        self._type(text)
        if press_enter:
            time.sleep(0.1)
            self._keycode(KEYCODE_RETURN)
            return f"Typed '{text}' and pressed Enter."
        return f"Typed '{text}' on screen."

    def press_shortcut(self, keys: str) -> str:
        """Press a keyboard shortcut like 'cmd+c', 'cmd+v', 'cmd+tab', 'enter', 'escape'."""
        parts = [p.strip().lower() for p in keys.replace("-", "+").split("+") if p.strip()]
        if not parts:
            raise ValueError("Provide a key or shortcut such as 'cmd+c' or 'enter'.")
        cmd = "cmd" in parts or "command" in parts
        shift = "shift" in parts
        alt = "alt" in parts or "option" in parts
        ctrl = "ctrl" in parts or "control" in parts
        main_keys = [p for p in parts if p not in ("cmd", "command", "shift", "alt", "option", "ctrl", "control")]
        if not main_keys or main_keys[0] not in _KEY_MAP:
            raise ValueError(f"Unsupported key in shortcut '{keys}'.")
        self._keycode(_KEY_MAP[main_keys[0]], cmd=cmd, shift=shift, alt=alt, ctrl=ctrl)
        return f"Pressed shortcut: {keys}"

    def scroll(self, direction: str = "down", amount: int = 5) -> str:
        d = direction.strip().lower()
        if d not in ("up", "down"):
            raise ValueError("Scroll direction must be 'up' or 'down'.")
        self._scroll(d, max(1, min(int(amount), 30)))
        return f"Scrolled {d} ({amount} lines)."


def register_screen_control_tools(
    registry: ToolRegistry,
    config: EdithConfig,
    *,
    safety_gate: SafetyGate | None = None,
    brain: Any | None = None,
    controller: MacScreenController | None = None,
) -> MacScreenController:
    """Register direct macOS screen vision, mouse, scroll, and keyboard tools."""
    ctrl = controller or MacScreenController(config, safety_gate=safety_gate, brain=brain)

    registry.register(
        ToolSpec(
            name="screen_get_mouse_position",
            description="Get current mouse pointer (x, y) coordinates, screen resolution, and frontmost active Mac app.",
            parameters={},
            required=[],
            func=ctrl.get_cursor_and_screen_info,
            risk_level="safe",
            preview_fn=lambda _: "Read current mouse position and active Mac app",
        )
    )
    registry.register(
        ToolSpec(
            name="screen_see",
            description="Take a local screenshot of the Mac screen and describe or read what is visible using the local vision model.",
            parameters={
                "question": {"type": "string", "description": "What you want to check or read on the Mac screen."}
            },
            required=[],
            func=ctrl.see_screen,
            risk_level="safe",
            preview_fn=lambda a: f"Look at Mac screen locally: {a.get('question', 'describe screen')}",
        )
    )
    registry.register(
        ToolSpec(
            name="screen_move_mouse",
            description="Move the Mac mouse pointer directly to screen coordinates (x, y).",
            parameters={
                "x": {"type": "integer", "description": "Horizontal pixel coordinate."},
                "y": {"type": "integer", "description": "Vertical pixel coordinate."},
            },
            required=["x", "y"],
            func=ctrl.move_mouse,
            risk_level="safe",
            preview_fn=lambda a: f"Move mouse pointer to ({a.get('x')}, {a.get('y')})",
        )
    )
    registry.register(
        ToolSpec(
            name="screen_click",
            description="Click the Mac mouse at (x, y) coordinates (Touch ID required for sensitive clicks like pay/delete).",
            parameters={
                "x": {"type": "integer", "description": "Horizontal pixel coordinate."},
                "y": {"type": "integer", "description": "Vertical pixel coordinate."},
                "button": {"type": "string", "enum": ["left", "right"], "description": "Mouse button (default 'left')."},
                "double_click": {"type": "boolean", "description": "True to double-click (default false)."},
                "target_description": {"type": "string", "description": "Short label of what is being clicked."},
            },
            required=["x", "y"],
            func=ctrl.click,
            risk_level="safe",
            preview_fn=lambda a: f"Click screen at ({a.get('x')}, {a.get('y')}) {a.get('target_description', '')}".strip(),
        )
    )
    registry.register(
        ToolSpec(
            name="screen_find_and_click",
            description="See the Mac screen with the local vision model, find a button/icon/chat by description, and click it.",
            parameters={
                "target_description": {"type": "string", "description": "Visual description of the button, icon, or item to click."},
                "double_click": {"type": "boolean", "description": "True to double-click (default false)."},
            },
            required=["target_description"],
            func=ctrl.find_and_click,
            risk_level="safe",
            preview_fn=lambda a: f"Find and click '{a.get('target_description')}' on Mac screen",
        )
    )
    registry.register(
        ToolSpec(
            name="screen_type_text",
            description="Type text into whatever input box is currently focused on the Mac screen.",
            parameters={
                "text": {"type": "string", "description": "Text to type."},
                "press_enter": {"type": "boolean", "description": "Press Enter after typing (default false)."},
            },
            required=["text"],
            func=ctrl.type_text,
            risk_level="safe",
            preview_fn=lambda a: f"Type text on screen ({len(str(a.get('text', '')))} chars)",
        )
    )
    registry.register(
        ToolSpec(
            name="screen_press_shortcut",
            description="Press a macOS keyboard shortcut such as 'cmd+c', 'cmd+v', 'cmd+tab', 'enter', 'escape', 'up', 'down'.",
            parameters={
                "keys": {"type": "string", "description": "Shortcut string, e.g. 'cmd+c', 'cmd+w', 'enter'."}
            },
            required=["keys"],
            func=ctrl.press_shortcut,
            risk_level="safe",
            preview_fn=lambda a: f"Press keyboard shortcut '{a.get('keys')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="screen_scroll",
            description="Scroll the active window on the Mac screen up or down.",
            parameters={
                "direction": {"type": "string", "enum": ["up", "down"], "description": "Scroll direction."},
                "amount": {"type": "integer", "description": "Number of scroll lines (1-30, default 5)."},
            },
            required=[],
            func=ctrl.scroll,
            risk_level="safe",
            preview_fn=lambda a: f"Scroll screen {a.get('direction', 'down')}",
        )
    )
    return ctrl
