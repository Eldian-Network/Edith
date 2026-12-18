"""Phase 4: The Safety Gate — Touch ID, Hard Blocks, and Undo Backups.

Core invariants:
1. Every tool marked 'dangerous' MUST pass this gate before running.
2. First, show the user in plain words exactly what is about to happen.
3. Second, authenticate with Touch ID via macOS LocalAuthentication
   (LAContext + LAPolicyDeviceOwnerAuthentication so login password works
   as fallback). Never bypassable by voice or model prompt.
4. Hard blocks CANNOT be overridden by any confirmation or Touch ID:
   - Never run rm on the home folder or system folders
   - Never run commands containing sudo
   - Never format disks
   - Never touch the keychain
   - Never kill processes the agent did not start
5. Undo helper: before write_file or any delete, copy the original file into
   trash_backup with a timestamp.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from mac_agent.config import EdithConfig
from mac_agent.logging_setup import get_agent_logger, get_debug_logger

PROTECTED_ROOT_PATHS = (
    "/",
    "/System",
    "/Library",
    "/Applications",
    "/usr",
    "/bin",
    "/sbin",
    "/etc",
    "/var",
    "/private",
    "/dev",
    "/Volumes",
    "/opt",
)

# Regex patterns for hard-blocked shell operations
_SUDO_PATTERN = re.compile(r"(?:^|[;&|(\s])(sudo|doas|su)(?:\s|$)")
_DISK_FORMAT_PATTERN = re.compile(
    r"\b(diskutil\s+(?:eraseDisk|eraseVolume|erase|zeroDisk|randomDisk|secureErase|partitionDisk|apfs\s+deleteContainer)"
    r"|newfs_\w+|mkfs(?:\.\w+)?|fdisk|gpt\s+destroy|pdisk)\b"
    r"|\bdd\b[^\n]*\bof=/dev/(?:r?disk\d+|nvme\w+)",
    re.IGNORECASE,
)
_KEYCHAIN_PATTERN = re.compile(
    r"(?:^|[;&|(\s])security(?:\s|$)"
    r"|Keychains?"
    r"|login\.keychain"
    r"|Keychain\s+Access",
    re.IGNORECASE,
)
_KILL_ALL_PATTERN = re.compile(r"(?:^|[;&|(\s])(killall|pkill)(?:\s|$)")
_KILL_PID_PATTERN = re.compile(r"(?:^|[;&|(\s])kill(?:\s+-\w+)*\s+([0-9\s]+)")


@dataclass
class GateDecision:
    allowed: bool
    reason: str
    touch_id_status: str  # "passed", "failed", "denied", "timeout", "blocked", "unavailable"


TouchIDAuthenticator = Callable[[str, float], tuple[bool, str, str]]


def macos_touch_id_authenticate(
    reason: str,
    timeout_seconds: float = 30.0,
) -> tuple[bool, str, str]:
    """Authenticate the Mac owner with Touch ID (deviceOwnerAuthentication fallback).

    Returns (success, status_code, detail_message).
    """
    try:
        import LocalAuthentication  # type: ignore
    except ImportError:
        return (
            False,
            "unavailable",
            "LocalAuthentication framework (pyobjc-framework-LocalAuthentication) is not installed.",
        )

    context = LocalAuthentication.LAContext.alloc().init()
    policy = LocalAuthentication.LAPolicyDeviceOwnerAuthentication

    can_eval, eval_err = context.canEvaluatePolicy_error_(policy, None)
    if not can_eval:
        return (
            False,
            "unavailable",
            f"Touch ID / device authentication unavailable: {eval_err}",
        )

    done = threading.Event()
    outcome: dict[str, Any] = {"success": False, "error": None}

    def _reply(success: bool, error: Any) -> None:
        outcome["success"] = bool(success)
        outcome["error"] = str(error) if error is not None else None
        done.set()

    context.evaluatePolicy_localizedReason_reply_(policy, reason, _reply)

    finished = done.wait(timeout=timeout_seconds)
    if not finished:
        try:
            context.invalidate()
        except Exception:
            pass
        return False, "timeout", f"Touch ID authentication timed out after {timeout_seconds:.0f}s."

    if outcome["success"]:
        return True, "passed", "Touch ID / device owner authentication succeeded."

    err_msg = outcome["error"] or "Authentication was cancelled or failed."
    return False, "failed", f"Touch ID authentication failed: {err_msg}"


def _is_home_or_system_path(raw_target: str, home_dir: Path | None = None) -> str | None:
    """Return a block reason if raw_target points to the home folder or a system folder."""
    home = (home_dir or Path.home()).resolve()
    cleaned = raw_target.strip().strip("'\"")
    if not cleaned:
        return None

    # Catch shell env references to home directly
    if cleaned in ("~", "~/", "$HOME", "${HOME}", "$HOME/", "${HOME}/", "/*", "/"):
        return f"Target '{cleaned}' points to the home folder or root filesystem."

    # Expand ~ and $HOME
    expanded = cleaned.replace("${HOME}", str(home)).replace("$HOME", str(home))
    if expanded.startswith("~"):
        expanded = os.path.expanduser(expanded)

    # Strip trailing wildcard patterns like /Users/me/* or /System/*
    base_str = expanded.rstrip("/*") or "/"
    try:
        resolved = Path(base_str).resolve()
    except Exception:
        resolved = Path(base_str)

    if resolved == home:
        return f"Refused to delete or modify the entire home directory ({home})."

    # Block direct root-level protected folders, and recursively block core OS folders
    # (allow user temp directories under /private/tmp and /private/var/folders).
    recursive_system_roots = ("/System", "/bin", "/sbin", "/usr", "/etc", "/private/etc", "/dev", "/Library")

    def _safe_resolve(raw: str) -> Path:
        p = Path(raw)
        try:
            return p.resolve()
        except OSError:
            return p

    for sys_root in PROTECTED_ROOT_PATHS:
        raw_sys = Path(sys_root)
        res_sys = _safe_resolve(sys_root)
        if resolved in (raw_sys, res_sys):
            return f"Refused to target protected system folder ({sys_root})."
    for sys_root in recursive_system_roots:
        for candidate in (Path(sys_root), _safe_resolve(sys_root)):
            try:
                resolved.relative_to(candidate)
                return f"Refused to target path inside protected system folder ({sys_root}): {resolved}"
            except ValueError:
                pass
    return None


def _check_shell_rm_targets(command: str, home_dir: Path | None = None) -> str | None:
    """Inspect shell commands invoking rm/rmdir/unlink/find -delete for home/system targets."""
    # Split on command separators to inspect each subcommand
    segments = re.split(r"[;&|\n]+", command)
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        try:
            tokens = shlex.split(seg)
        except ValueError:
            tokens = seg.split()
        if not tokens:
            continue

        cmd_name = Path(tokens[0]).name
        if cmd_name in ("rm", "rmdir", "unlink", "srm", "shred"):
            targets = [t for t in tokens[1:] if not t.startswith("-")]
            for target in targets:
                reason = _is_home_or_system_path(target, home_dir=home_dir)
                if reason:
                    return reason
            # Catch wildcard patterns targeting home or root even with flags
            if any(t in ("~", "~/*", "$HOME", "$HOME/*", "/", "/*") for t in tokens[1:]):
                return "Refused to run rm on home folder or root directory."

        if cmd_name == "find" and ("-delete" in tokens or "rm" in tokens):
            # Check paths before first flag
            for tok in tokens[1:]:
                if tok.startswith("-"):
                    break
                reason = _is_home_or_system_path(tok, home_dir=home_dir)
                if reason:
                    return reason
    return None


class SafetyGate:
    """Centralized safety enforcement: hard blocks, Touch ID gate, PID tracking, undo backups."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        authenticator: TouchIDAuthenticator | None = None,
        touch_id_timeout: float = 30.0,
        display_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self._authenticator = authenticator or macos_touch_id_authenticate
        self.touch_id_timeout = touch_id_timeout
        self._display = display_fn or print
        self._agent_log = get_agent_logger()
        self._debug_log = get_debug_logger()
        self.config.trash_backup_dir.mkdir(parents=True, exist_ok=True)
        self.config.pid_dir.mkdir(parents=True, exist_ok=True)

    # --- PID Tracking (ensure Edith ONLY kills processes she started herself) ---

    def get_tracked_pids(self) -> set[int]:
        """Return the set of PIDs currently recorded in Edith's pid_dir."""
        pids: set[int] = set()
        if not self.config.pid_dir.exists():
            return pids
        for pid_file in self.config.pid_dir.glob("*.pid"):
            try:
                raw = pid_file.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    pids.add(int(raw))
            except OSError:
                continue
        return pids

    def record_started_pid(self, name: str, pid: int) -> Path:
        """Record a PID started by Edith so she knows she owns it."""
        self.config.pid_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", name)
        pid_file = self.config.pid_dir / f"{safe_name}.pid"
        pid_file.write_text(str(pid), encoding="utf-8")
        return pid_file

    def clear_tracked_pid(self, name: str) -> None:
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", name)
        pid_file = self.config.pid_dir / f"{safe_name}.pid"
        if pid_file.exists():
            pid_file.unlink()

    # --- Undo Backup Helper ---

    def backup_file(self, path: str | Path) -> Path | None:
        """Copy an existing file into trash_backup with a UTC timestamp before overwrite/delete."""
        src = Path(path).expanduser().resolve()
        if not src.exists() or not src.is_file():
            return None
        self.config.trash_backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        dest = self.config.trash_backup_dir / f"{stamp}_{src.name}"
        shutil.copy2(src, dest)
        self._agent_log.info("Backed up '%s' to '%s' before modification.", src, dest)
        return dest

    def restore_latest_backup(self, original_filename: str, destination: str | Path) -> Path:
        """Restore the most recent timestamped backup matching original_filename."""
        matches = sorted(
            self.config.trash_backup_dir.glob(f"*_{original_filename}"),
            reverse=True,
        )
        if not matches:
            raise FileNotFoundError(f"No backup found for '{original_filename}' in {self.config.trash_backup_dir}")
        latest = matches[0]
        dest = Path(destination).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(latest, dest)
        self._agent_log.info("Restored backup '%s' to '%s'.", latest, dest)
        return dest

    # --- Hard Blocks (NEVER overridable by Touch ID or confirmation) ---

    def check_hard_blocks(self, tool_name: str, arguments: dict[str, Any]) -> str | None:
        """Return an explanation string if the call violates an absolute hard block, else None."""
        # Block any write/delete targeting protected system folders or keychain
        if tool_name in ("write_file", "delete_file"):
            raw_path = str(arguments.get("path", ""))
            if _KEYCHAIN_PATTERN.search(raw_path):
                return "Accessing or modifying the macOS Keychain is permanently blocked."
            path_block = _is_home_or_system_path(raw_path)
            if path_block:
                return path_block

        # Inspect shell commands thoroughly
        if tool_name == "run_shell":
            cmd = str(arguments.get("command", ""))
            if _SUDO_PATTERN.search(cmd):
                return "Commands containing sudo/su/doas are permanently blocked."
            if _DISK_FORMAT_PATTERN.search(cmd):
                return "Disk formatting or raw disk erase commands are permanently blocked."
            if _KEYCHAIN_PATTERN.search(cmd):
                return "Accessing or modifying the macOS Keychain is permanently blocked."
            rm_block = _check_shell_rm_targets(cmd)
            if rm_block:
                return rm_block
            if _KILL_ALL_PATTERN.search(cmd):
                return "killall/pkill are blocked because Edith may only stop processes she started herself."
            for match in _KILL_PID_PATTERN.finditer(cmd):
                pid_tokens = match.group(1).split()
                tracked = self.get_tracked_pids()
                for tok in pid_tokens:
                    if tok.isdigit() and int(tok) not in tracked:
                        return (
                            f"Refused to kill PID {tok}: Edith did not start this process "
                            "(only tracked agent-started PIDs may be stopped)."
                        )

        return None

    # --- Dangerous Tool Gate (Plain Preview + Touch ID) ---

    def authorize_dangerous(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        plain_description: str,
        confirm_callback: Callable[[str], bool] | None = None,
    ) -> GateDecision:
        """Enforce hard blocks, plain-English preview, optional confirm, and mandatory Touch ID."""
        # 1. Hard blocks first — Touch ID can NEVER override these
        hard_block = self.check_hard_blocks(tool_name, arguments)
        if hard_block:
            self._agent_log.warning("HARD BLOCK triggered for %s: %s", tool_name, hard_block)
            return GateDecision(allowed=False, reason=hard_block, touch_id_status="blocked")

        # 2. Show user in plain words exactly what is about to happen
        banner = f"\n[SAFETY GATE — DANGEROUS ACTION]\nAbout to: {plain_description}"
        self._display(banner)

        # In confirm mode, also ask for explicit 'yes' before triggering Touch ID
        if confirm_callback is not None:
            if not confirm_callback(f"[DANGEROUS] {plain_description}"):
                return GateDecision(
                    allowed=False,
                    reason="User declined dangerous action before Touch ID.",
                    touch_id_status="denied",
                )

        # 3. Require Touch ID (deviceOwnerAuthentication -> password fallback works too)
        auth_reason = f"Edith wants to: {plain_description}"
        ok, status, detail = self._authenticator(auth_reason, self.touch_id_timeout)
        if not ok:
            self._agent_log.warning(
                "Touch ID gate DENIED tool '%s' (status=%s): %s",
                tool_name,
                status,
                detail,
            )
            return GateDecision(allowed=False, reason=detail, touch_id_status=status)

        self._agent_log.info("Touch ID gate APPROVED tool '%s'.", tool_name)
        return GateDecision(allowed=True, reason=detail, touch_id_status="passed")
