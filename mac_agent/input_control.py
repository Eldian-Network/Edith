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
        chunk_len = random.randint(1, 3)
        chunk = text[idx : idx + chunk_len]
        idx += chunk_len
        if chunk == "\n":
            post_keycode(KEYCODE_RETURN, shift=True)
        else:
            ev_down = Quartz.CGEventCreateKeyboardEvent(None, 0, True)
            ev_up = Quartz.CGEventCreateKeyboardEvent(None, 0, False)
            Quartz.CGEventKeyboardSetUnicodeString(ev_down, len(chunk), chunk)
            Quartz.CGEventKeyboardSetUnicodeString(ev_up, len(chunk), chunk)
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
