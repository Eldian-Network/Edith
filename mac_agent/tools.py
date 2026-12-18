"""Phase 2: Tool Registry and core macOS tools for Edith.

Master Rules enforced here:
- Tools are small, named, fixed functions registered in ToolRegistry.
- Each tool has: name, description, parameters (JSON-schema-like dict),
  func, and risk_level ("safe" or "dangerous").
- Every tool execution is wrapped in try/except: full traceback goes to
  debug.log and a short plain message is returned so a failing tool never
  crashes Edith.
- Unknown tool names and invalid parameters are rejected before execution.
- Supports dry-run mode (describes what would happen without side effects).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from mac_agent.config import EdithConfig
from mac_agent.logging_setup import get_agent_logger, get_debug_logger

VALID_RISK_LEVELS = ("safe", "dangerous")


class ToolValidationError(ValueError):
    """Raised when a tool call references an unknown tool or invalid arguments."""


@dataclass
class ToolSpec:
    """Definition of a single fixed tool in Edith's registry."""

    name: str
    description: str
    parameters: dict[str, dict[str, Any]]
    func: Callable[..., str]
    risk_level: str
    required: list[str] = field(default_factory=list)
    preview_fn: Callable[[dict[str, Any]], str] | None = None

    def __post_init__(self) -> None:
        if self.risk_level not in VALID_RISK_LEVELS:
            raise ValueError(
                f"Tool '{self.name}' has invalid risk_level {self.risk_level!r}; "
                f"must be one of {VALID_RISK_LEVELS}"
            )

    def to_prompt_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "risk_level": self.risk_level,
            "parameters": self.parameters,
            "required": self.required,
        }

    def describe_action(self, arguments: dict[str, Any]) -> str:
        """Return a human-readable plain-English description of what will happen."""
        if self.preview_fn is not None:
            try:
                return self.preview_fn(arguments)
            except Exception:
                pass
        arg_pairs = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
        return f"Run tool '{self.name}' ({arg_pairs})"


class ToolRegistry:
    """Strict allowlist registry of fixed callable tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or not spec.name.replace("_", "").isalnum():
            raise ValueError(f"Invalid tool name: {spec.name!r}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def to_prompt_list(self) -> list[dict[str, Any]]:
        return [t.to_prompt_schema() for t in self._tools.values()]

    def validate_call(self, name: str, arguments: Any) -> tuple[ToolSpec, dict[str, Any]]:
        """Validate tool name and arguments against schema; reject anything unknown."""
        if not isinstance(name, str) or name not in self._tools:
            raise ToolValidationError(
                f"Rejected unknown tool '{name}'. Only registered tools may be called."
            )
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise ToolValidationError(
                f"Invalid arguments for '{name}': expected JSON object, got {type(arguments).__name__}"
            )

        spec = self._tools[name]

        # Reject unexpected extra keys
        unknown_keys = [k for k in arguments if k not in spec.parameters]
        if unknown_keys:
            raise ToolValidationError(
                f"Unexpected parameter(s) for '{name}': {', '.join(unknown_keys)}"
            )

        # Check required parameters
        missing = [k for k in spec.required if k not in arguments or arguments[k] is None]
        if missing:
            raise ToolValidationError(
                f"Missing required parameter(s) for '{name}': {', '.join(missing)}"
            )

        # Type-check provided arguments
        type_map = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "array": list,
            "object": dict,
        }
        for key, val in arguments.items():
            param_schema = spec.parameters[key]
            expected = param_schema.get("type")
            if expected in type_map:
                py_type = type_map[expected]
                if expected == "integer" and isinstance(val, bool):
                    raise ToolValidationError(
                        f"Parameter '{key}' for '{name}' must be integer, got bool"
                    )
                if not isinstance(val, py_type):
                    raise ToolValidationError(
                        f"Parameter '{key}' for '{name}' must be {expected}, got {type(val).__name__}"
                    )
            if "enum" in param_schema and val not in param_schema["enum"]:
                raise ToolValidationError(
                    f"Parameter '{key}' for '{name}' must be one of {param_schema['enum']}, got {val!r}"
                )

        return spec, arguments

    def execute_safely(
        self,
        spec: ToolSpec,
        arguments: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> str:
        """Execute a validated tool inside try/except so failures never crash Edith."""
        if dry_run:
            preview = spec.describe_action(arguments)
            return f"[DRY-RUN] Would perform: {preview}"

        try:
            result = spec.func(**arguments)
            return str(result)
        except subprocess.TimeoutExpired as exc:
            msg = f"Tool '{spec.name}' timed out after {exc.timeout}s."
            get_agent_logger().error(msg)
            get_debug_logger().debug("Tool timeout traceback:\n%s", traceback.format_exc())
            return f"Error: {msg}"
        except Exception as exc:
            msg = f"Tool '{spec.name}' failed: {exc}"
            get_agent_logger().error(msg)
            get_debug_logger().debug("Tool exception traceback:\n%s", traceback.format_exc())
            return f"Error: {msg}"


def discover_installed_apps(limit: int = 80) -> list[str]:
    """Return sorted names of installed macOS .app bundles (without '.app' suffix)."""
    names: set[str] = set()
    search_dirs = [
        Path("/Applications"),
        Path.home() / "Applications",
        Path("/System/Applications"),
    ]
    for folder in search_dirs:
        try:
            if not folder.exists():
                continue
            for item in folder.iterdir():
                if item.suffix == ".app":
                    names.add(item.stem)
        except OSError:
            continue
    return sorted(names)[:limit]


def resolve_app_name(requested: str, installed_apps: list[str] | None = None) -> str:
    """Resolve spoken/fuzzy app names like 'nice gram' -> 'Nicegram' or 'chrome' -> 'Google Chrome'."""
    clean = requested.strip()
    if not clean:
        return clean
    apps = installed_apps if installed_apps is not None else discover_installed_apps(limit=200)
    if not apps:
        return clean

    def _norm(s: str) -> str:
        return "".join(ch for ch in s.lower() if ch.isalnum())

    req_low = clean.lower()
    req_norm = _norm(clean)

    # 1. Exact case-insensitive match
    for app in apps:
        if app.lower() == req_low:
            return app
    # 2. Normalized alphanumeric match (e.g. "nice gram" == "Nicegram")
    for app in apps:
        if _norm(app) == req_norm:
            return app
    # 3. Substring match (e.g. "brave" -> "Brave Browser", "chrome" -> "Google Chrome")
    for app in apps:
        an = _norm(app)
        if len(req_norm) >= 4 and (req_norm in an or an in req_norm):
            return app
    return clean


def _escape_applescript_string(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _run_applescript(script: str, timeout: float = 15.0) -> str:
    proc = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or f"osascript exited with code {proc.returncode}"
        raise RuntimeError(err)
    return proc.stdout.strip()


def build_core_registry(
    config: EdithConfig,
    *,
    backup_hook: Callable[[Path], Path | None] | None = None,
) -> ToolRegistry:
    """Create the Phase 2 tool registry with the core macOS tools."""
    registry = ToolRegistry()
    shell_timeout = config.timeout("shell")

    # 1. open_app (safe)
    def open_app(app_name: str) -> str:
        clean = app_name.strip()
        if not clean or "\n" in clean or "\r" in clean:
            raise ValueError("Invalid application name.")
        resolved = resolve_app_name(clean)
        escaped = _escape_applescript_string(resolved)
        _run_applescript(f'tell application "{escaped}" to activate', timeout=15.0)
        return f"Opened application: {resolved}"

    registry.register(
        ToolSpec(
            name="open_app",
            description="Open or bring a macOS application to the foreground using AppleScript.",
            parameters={
                "app_name": {"type": "string", "description": "Name of the macOS app, e.g. 'Safari' or 'Notes'."}
            },
            required=["app_name"],
            func=open_app,
            risk_level="safe",
            preview_fn=lambda a: f"Open macOS application '{a.get('app_name')}'",
        )
    )

    # 2. close_app (dangerous - closing an app could lose unsaved user work)
    def close_app(app_name: str) -> str:
        clean = app_name.strip()
        if not clean or "\n" in clean or "\r" in clean:
            raise ValueError("Invalid application name.")
        resolved = resolve_app_name(clean)
        escaped = _escape_applescript_string(resolved)
        _run_applescript(f'tell application "{escaped}" to quit', timeout=15.0)
        return f"Closed application: {resolved}"

    registry.register(
        ToolSpec(
            name="close_app",
            description="Quit a running macOS application gracefully using AppleScript.",
            parameters={
                "app_name": {"type": "string", "description": "Name of the macOS app to quit, e.g. 'Safari'."}
            },
            required=["app_name"],
            func=close_app,
            risk_level="dangerous",
            preview_fn=lambda a: f"Quit macOS application '{a.get('app_name')}'",
        )
    )

    # 3. read_file (safe)
    def read_file(path: str, max_chars: int = 8000) -> str:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"File not found: {p}"
        if not p.is_file():
            return f"Path is not a file: {p}"
        content = p.read_text(encoding="utf-8", errors="replace")
        if len(content) > max_chars:
            return content[:max_chars] + f"\n... [truncated, total {len(content)} chars]"
        return content

    registry.register(
        ToolSpec(
            name="read_file",
            description="Read the text contents of a local file.",
            parameters={
                "path": {"type": "string", "description": "Path to the file to read."},
                "max_chars": {"type": "integer", "description": "Maximum characters to return (default 8000)."},
            },
            required=["path"],
            func=read_file,
            risk_level="safe",
            preview_fn=lambda a: f"Read file '{a.get('path')}'",
        )
    )

    # 4. list_folder (safe)
    def list_folder(path: str = ".") -> str:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"Folder not found: {p}"
        if not p.is_dir():
            return f"Path is not a folder: {p}"
        entries = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        lines = []
        for entry in entries[:200]:
            tag = "[DIR] " if entry.is_dir() else "[FILE]"
            lines.append(f"{tag} {entry.name}")
        if len(entries) > 200:
            lines.append(f"... and {len(entries) - 200} more items")
        return "\n".join(lines) if lines else "(empty folder)"

    registry.register(
        ToolSpec(
            name="list_folder",
            description="List files and subfolders inside a directory.",
            parameters={
                "path": {"type": "string", "description": "Directory path to list."}
            },
            required=["path"],
            func=list_folder,
            risk_level="safe",
            preview_fn=lambda a: f"List contents of folder '{a.get('path')}'",
        )
    )

    # 5. write_file (dangerous)
    def write_file(path: str, content: str) -> str:
        p = Path(path).expanduser().resolve()
        backup_note = ""
        if p.exists() and backup_hook is not None:
            backed_up = backup_hook(p)
            if backed_up is not None:
                backup_note = f" (previous version backed up to {backed_up})"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {p}{backup_note}"

    registry.register(
        ToolSpec(
            name="write_file",
            description="Create or overwrite a local file with text content. Existing files are backed up first.",
            parameters={
                "path": {"type": "string", "description": "Target file path to write."},
                "content": {"type": "string", "description": "Full text content to write to the file."},
            },
            required=["path", "content"],
            func=write_file,
            risk_level="dangerous",
            preview_fn=lambda a: f"Write {len(str(a.get('content', '')))} chars to file '{a.get('path')}'",
        )
    )

    # 6. delete_file (dangerous, backs up to trash_backup before deleting)
    def delete_file(path: str) -> str:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"File not found: {p}"
        if not p.is_file():
            return f"Refused: '{p}' is not a regular file."
        backup_note = ""
        if backup_hook is not None:
            backed_up = backup_hook(p)
            if backed_up is not None:
                backup_note = f" (backed up to {backed_up})"
        p.unlink()
        return f"Deleted file {p}{backup_note}"

    registry.register(
        ToolSpec(
            name="delete_file",
            description="Delete a single local file after backing it up to trash_backup. Always dangerous and requires Touch ID.",
            parameters={
                "path": {"type": "string", "description": "Path to the file to delete."}
            },
            required=["path"],
            func=delete_file,
            risk_level="dangerous",
            preview_fn=lambda a: f"Delete file '{a.get('path')}' (with timestamped backup to trash_backup)",
        )
    )

    # 7. run_shell (always dangerous)
    def run_shell(command: str) -> str:
        # Undo safety: if shell command uses rm on existing files, back them up first
        if backup_hook is not None:
            import shlex as _shlex

            try:
                tokens = _shlex.split(command)
            except ValueError:
                tokens = command.split()
            if tokens and Path(tokens[0]).name in ("rm", "unlink"):
                for tok in tokens[1:]:
                    if not tok.startswith("-"):
                        candidate = Path(tok).expanduser()
                        if candidate.exists() and candidate.is_file():
                            backup_hook(candidate)
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=shell_timeout,
            cwd=str(os.getcwd()),
        )
        out = proc.stdout.strip()
        err = proc.stderr.strip()
        parts = [f"exit_code={proc.returncode}"]
        if out:
            parts.append(f"stdout:\n{out[:4000]}")
        if err:
            parts.append(f"stderr:\n{err[:2000]}")
        return "\n".join(parts)

    registry.register(
        ToolSpec(
            name="run_shell",
            description="Run a shell command on the Mac. Always classified as dangerous and strictly checked by safety rules.",
            parameters={
                "command": {"type": "string", "description": "Shell command to execute."}
            },
            required=["command"],
            func=run_shell,
            risk_level="dangerous",
            preview_fn=lambda a: f"Run shell command: {a.get('command')}",
        )
    )

    # 7. get_system_status (safe)
    def get_system_status() -> str:
        # Battery
        battery_info = "unknown"
        try:
            batt_proc = subprocess.run(
                ["pmset", "-g", "batt"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            lines = [ln.strip() for ln in batt_proc.stdout.splitlines() if ln.strip()]
            battery_info = " | ".join(lines[:2]) if lines else "no battery info"
        except Exception as exc:
            battery_info = f"unavailable ({exc})"

        # Disk
        usage = shutil.disk_usage("/")
        gb = 1024 ** 3
        disk_info = (
            f"{usage.free / gb:.1f} GB free / {usage.total / gb:.1f} GB total "
            f"({(usage.used / usage.total) * 100:.1f}% used)"
        )

        # Running foreground apps
        apps_info = "unavailable"
        try:
            apps_out = _run_applescript(
                'tell application "System Events" to get name of every process whose background only is false',
                timeout=5.0,
            )
            apps_info = apps_out or "none"
        except Exception:
            try:
                ps_proc = subprocess.run(
                    ["ps", "-eo", "comm"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                app_names = sorted(
                    {
                        Path(ln.strip()).name
                        for ln in ps_proc.stdout.splitlines()
                        if ".app/" in ln
                    }
                )
                apps_info = ", ".join(app_names[:20]) or "none detected"
            except Exception as exc:
                apps_info = f"unavailable ({exc})"

        return f"Battery: {battery_info}\nDisk (/): {disk_info}\nRunning Apps: {apps_info}"

    registry.register(
        ToolSpec(
            name="get_system_status",
            description="Check MacBook battery level, disk space, and currently running applications.",
            parameters={},
            required=[],
            func=get_system_status,
            risk_level="safe",
            preview_fn=lambda _: "Check MacBook battery, disk usage, and running apps",
        )
    )

    return registry
