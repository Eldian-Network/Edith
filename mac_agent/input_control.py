"""In-process macOS Quartz (CGEvent) keyboard & clipboard automation.

Why Quartz CGEvent instead of `osascript` `System Events -> keystroke`?
- Spawning `/usr/bin/osascript` fails inside packaged `.app` bundles with:
  `System Events got an error: osascript is not allowed to send keystrokes. (1002)`
- Posting CGEvent keyboard events directly from inside Edith.app uses Edith.app's
  OWN macOS Accessibility permission, handles Unicode/Hinglish/emojis cleanly,
  and never fails with error 1002 once Edith.app has Accessibility enabled!
"""

from __future__ import annotations

import random
import subprocess
import time
from pathlib import Path
from typing import Callable

# macOS virtual keycodes (Carbon/HIToolbox Events.h)
KEYCODE_RETURN = 36
KEYCODE_ESCAPE = 53
KEYCODE_DELETE = 51
KEYCODE_DOWN = 125
KEYCODE_UP = 126
KEYCODE_A = 0
KEYCODE_F = 3
KEYCODE_K = 40
KEYCODE_V = 9
KEYCODE_C = 8


def check_accessibility_permission() -> bool:
    """Return True if the current process (Edith.app / Terminal) has macOS Accessibility permission."""
    try:
        import ApplicationServices  # type: ignore

        return bool(ApplicationServices.AXIsProcessTrusted())
    except ImportError:
        return True


def require_accessibility_permission() -> None:
    if not check_accessibility_permission():
        raise PermissionError(
            "macOS Accessibility permission is not granted for Edith.app. "
            "Open System Settings -> Privacy & Security -> Accessibility, "
            "remove any old Edith entry, add dist/Edith.app (toggle ON), then restart Edith."
        )


def post_keycode(keycode: int, *, cmd: bool = False, shift: bool = False, alt: bool = False, ctrl: bool = False) -> None:
    """Post a virtual key press + release directly via Quartz CGEvent (in-process)."""
    require_accessibility_permission()
    import Quartz  # type: ignore

    flags = 0
    if cmd:
        flags |= Quartz.kCGEventFlagMaskCommand
    if shift:
        flags |= Quartz.kCGEventFlagMaskShift
    if alt:
        flags |= Quartz.kCGEventFlagMaskAlternate
    if ctrl:
        flags |= Quartz.kCGEventFlagMaskControl

    ev_down = Quartz.CGEventCreateKeyboardEvent(None, keycode, True)
    ev_up = Quartz.CGEventCreateKeyboardEvent(None, keycode, False)
    if flags:
        Quartz.CGEventSetFlags(ev_down, flags)
        Quartz.CGEventSetFlags(ev_up, flags)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
    time.sleep(0.025)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)


def type_unicode_human(
    text: str,
    *,
    delay_min_ms: int = 25,
    delay_max_ms: int = 75,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Type arbitrary Unicode/English/Hinglish text directly via Quartz CGEvent with human pacing."""
    require_accessibility_permission()
    import Quartz  # type: ignore

    idx = 0
    while idx < len(text):
        ch = text[idx]
        idx += 1
        if ch == "\n":
            post_keycode(KEYCODE_RETURN, shift=True)
        else:
            ev_down = Quartz.CGEventCreateKeyboardEvent(None, 0, True)
            ev_up = Quartz.CGEventCreateKeyboardEvent(None, 0, False)
            Quartz.CGEventKeyboardSetUnicodeString(ev_down, len(ch), ch)
            Quartz.CGEventKeyboardSetUnicodeString(ev_up, len(ch), ch)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
            sleep_fn(0.012)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)
        pause = random.uniform(delay_min_ms, delay_max_ms) / 1000.0
        if pause > 0:
            sleep_fn(pause)


def paste_text_clipboard(text: str, *, sleep_fn: Callable[[float], None] = time.sleep) -> None:
    """Copy text to macOS clipboard via pbcopy and press Cmd+V via Quartz CGEvent."""
    require_accessibility_permission()
    subprocess.run(["pbcopy"], input=text, text=True, timeout=5, check=True)
    sleep_fn(0.08)
    post_keycode(KEYCODE_V, cmd=True)


def paste_file_clipboard(file_path: Path, *, sleep_fn: Callable[[float], None] = time.sleep) -> None:
    """Put a POSIX file on the macOS clipboard and press Cmd+V via Quartz CGEvent."""
    require_accessibility_permission()
    posix = str(file_path.resolve()).replace("\\", "\\\\").replace('"', '\\"')
    proc = subprocess.run(
        ["osascript", "-e", f'set the clipboard to (POSIX file "{posix}")'],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to copy file to clipboard: {proc.stderr.strip()}")
    sleep_fn(0.12)
    post_keycode(KEYCODE_V, cmd=True)


def _strip_format_chars(text: str) -> str:
    """Remove invisible Unicode directional/format marks (like WhatsApp's U+200E)."""
    import unicodedata

    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf").strip()


def _normalize_owner_name(name: str) -> str:
    """Strip invisible Unicode directional/format marks (e.g. WhatsApp's leading U+200E)."""
    return _strip_format_chars(name).lower()


def get_app_pid(app_name: str) -> int | None:
    """Return the PID of the main on-screen window for app_name via Quartz."""
    try:
        import Quartz  # type: ignore

        wins = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        )
        target = _normalize_owner_name(app_name)
        best_pid: int | None = None
        best_area = 0
        for w in wins or []:
            owner = _normalize_owner_name(str(w.get("kCGWindowOwnerName", "")))
            if (owner != target and target not in owner) or int(w.get("kCGWindowLayer", 0)) != 0:
                continue
            b = w.get("kCGWindowBounds") or {}
            area = int(b.get("Width", 0)) * int(b.get("Height", 0))
            if area > best_area:
                best_area = area
                pid = w.get("kCGWindowOwnerPID")
                if pid is not None:
                    best_pid = int(pid)
        return best_pid
    except Exception:
        return None


def inspect_app_ax_elements(app_name: str, *, max_nodes: int = 500) -> list[dict[str, object]]:
    """Walk the main window's macOS Accessibility tree and return UI elements with coordinates."""
    if not check_accessibility_permission():
        return []
    pid = get_app_pid(app_name)
    if pid is None:
        return []
    try:
        import ApplicationServices  # type: ignore

        app_el = ApplicationServices.AXUIElementCreateApplication(pid)
        err, windows = ApplicationServices.AXUIElementCopyAttributeValue(app_el, "AXWindows", None)
        if err != 0 or not windows:
            return []

        results: list[dict[str, object]] = []
        stack = [windows[0]]
        seen = 0
        while stack and seen < max_nodes:
            el = stack.pop()
            seen += 1
            _, role = ApplicationServices.AXUIElementCopyAttributeValue(el, "AXRole", None)
            _, subrole = ApplicationServices.AXUIElementCopyAttributeValue(el, "AXSubrole", None)
            _, title = ApplicationServices.AXUIElementCopyAttributeValue(el, "AXTitle", None)
            _, desc = ApplicationServices.AXUIElementCopyAttributeValue(el, "AXDescription", None)
            _, pos_val = ApplicationServices.AXUIElementCopyAttributeValue(el, "AXPosition", None)
            _, size_val = ApplicationServices.AXUIElementCopyAttributeValue(el, "AXSize", None)

            x = y = w = h = 0.0
            has_rect = False
            if pos_val is not None and size_val is not None:
                ok_p, pt = ApplicationServices.AXValueGetValue(pos_val, ApplicationServices.kAXValueCGPointType, None)
                ok_s, sz = ApplicationServices.AXValueGetValue(size_val, ApplicationServices.kAXValueCGSizeType, None)
                if ok_p and ok_s:
                    x, y = float(pt.x), float(pt.y)
                    w, h = float(sz.width), float(sz.height)
                    has_rect = w > 0 and h > 0

            results.append(
                {
                    "role": str(role or ""),
                    "subrole": str(subrole or ""),
                    "title": _strip_format_chars(str(title or "")),
                    "desc": _strip_format_chars(str(desc or "")),
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "cx": int(x + w / 2.0),
                    "cy": int(y + h / 2.0),
                    "has_rect": has_rect,
                }
            )
            _, children = ApplicationServices.AXUIElementCopyAttributeValue(el, "AXChildren", None)
            if children:
                for ch in reversed(children[:80]):
                    stack.append(ch)
        return results
    except Exception:
        return []


def get_focused_ax_info(app_name: str) -> dict[str, str]:
    """Return role/subrole/desc/value of the currently focused UI element in app_name."""
    if not check_accessibility_permission():
        return {}
    pid = get_app_pid(app_name)
    if pid is None:
        return {}
    try:
        import ApplicationServices  # type: ignore

        app_el = ApplicationServices.AXUIElementCreateApplication(pid)
        err, focused = ApplicationServices.AXUIElementCopyAttributeValue(app_el, "AXFocusedUIElement", None)
        if err != 0 or not focused:
            return {}
        info: dict[str, str] = {}
        for key, attr in (("role", "AXRole"), ("subrole", "AXSubrole"), ("desc", "AXDescription"), ("value", "AXValue")):
            e, v = ApplicationServices.AXUIElementCopyAttributeValue(focused, attr, None)
            if e == 0 and v is not None:
                info[key] = _strip_format_chars(str(v))
        return info
    except Exception:
        return {}


def get_app_window_bounds(app_name: str) -> tuple[int, int, int, int] | None:
    """Return (x, y, width, height) of the main on-screen window for app_name via Quartz."""
    try:
        import Quartz  # type: ignore

        wins = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        )
        best: tuple[int, int, int, int] | None = None
        best_area = 0
        target = _normalize_owner_name(app_name)
        for w in wins or []:
            owner = _normalize_owner_name(str(w.get("kCGWindowOwnerName", "")))
            if (owner != target and target not in owner) or int(w.get("kCGWindowLayer", 0)) != 0:
                continue
            b = w.get("kCGWindowBounds") or {}
            width = int(b.get("Width", 0))
            height = int(b.get("Height", 0))
            area = width * height
            if area > best_area and width >= 300 and height >= 200:
                best_area = area
                best = (int(b.get("X", 0)), int(b.get("Y", 0)), width, height)
        return best
    except Exception:
        return None


def click_point(x: int, y: int) -> None:
    """Left-click a screen coordinate in-process via Quartz CGEvent."""
    require_accessibility_permission()
    import Quartz  # type: ignore

    pt = Quartz.CGPoint(float(x), float(y))
    ev_move = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, pt, Quartz.kCGMouseButtonLeft)
    ev_down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, pt, Quartz.kCGMouseButtonLeft)
    ev_up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, pt, Quartz.kCGMouseButtonLeft)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_move)
    time.sleep(0.04)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_down)
    time.sleep(0.03)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev_up)


def activate_mac_app(app_name: str, *, timeout: float = 10.0) -> None:
    """Bring a macOS application to the foreground using `open -a` (works reliably without System Events)."""
    proc = subprocess.run(["open", "-a", app_name], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        # Fallback to AppleScript activate
        esc = app_name.replace("\\", "\\\\").replace('"', '\\"')
        proc2 = subprocess.run(
            ["osascript", "-e", f'tell application "{esc}" to activate'],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc2.returncode != 0:
            raise RuntimeError(f"Could not open/activate app '{app_name}': {proc2.stderr.strip() or proc.stderr.strip()}")
