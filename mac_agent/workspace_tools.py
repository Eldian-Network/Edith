"""Workspace Productivity Tools: Termius SSH, Antigravity Prompt Refiner, Local File Search, and Google Chrome.

Safety invariants:
- Termius command execution (`termius_run_command`) is ALWAYS 'dangerous' (requires
  Touch ID) AND checked against Phase 4 hard blocks (`sudo`, home/system `rm`, disk
  format, Keychain).
- Local file search skips system folders, Keychain paths, `.git`, `.venv`, and `node_modules`.
- Antigravity prompt refinement runs 100% locally via Ollama (`qwen2.5:7b`) and pastes
  cleanly into Antigravity IDE (draft-first by default; submits only if requested).
- Google Chrome tasks use native macOS AppleScript; clicking any button/link involving
  payments, checkout, deleting, or sending triggers Phase 4 Touch ID.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from mac_agent.config import EdithConfig
from mac_agent.input_control import (
    KEYCODE_K,
    KEYCODE_RETURN,
    activate_mac_app,
    paste_text_clipboard,
    post_keycode,
    type_unicode_human,
)
from mac_agent.logging_setup import get_agent_logger, log_audit_event
from mac_agent.safety import SafetyGate
from mac_agent.tools import ToolRegistry, ToolSpec

_DANGEROUS_CHROME_CLICK_RE = re.compile(
    r"\b(pay|purchase|buy\s+now|checkout|place\s+order|transfer|send\s+money|confirm\s+payment|"
    r"delete|remove\s+account|erase|terminate|wipe|unsubscribe\s+all|publish|send)\b",
    re.IGNORECASE,
)

_SKIP_SEARCH_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "Library",
    "System",
    "Applications",
}


def _esc_as(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _default_osascript(script: str, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class TermiusController:
    """Controls the macOS Termius desktop app via Accessibility screen control."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        safety_gate: SafetyGate | None = None,
        osascript_fn: Callable[[str, float], subprocess.CompletedProcess[str]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.safety_gate = safety_gate
        self._custom_osa = osascript_fn
        self._osa = osascript_fn or _default_osascript
        self._sleep = sleep_fn
        self._timeout = config.timeout("screen_control")

    def connect_host(self, host_name: str = "") -> str:
        """Open Termius and optionally quick-connect to a saved SSH host."""
        clean = host_name.strip()
        if self._custom_osa is not None:
            self._osa('tell application "Termius" to activate', self._timeout)
            self._sleep(0.35)
            if not clean:
                return "Opened Termius."
            self._osa('tell application "System Events" to keystroke "k" using {command down}', self._timeout)
            self._sleep(0.25)
            self._osa(f'tell application "System Events" to keystroke "{_esc_as(clean)}"', self._timeout)
            self._sleep(0.35)
            self._osa('tell application "System Events" to key code 36', self._timeout)
            return f"Opened Termius and initiated SSH connection to saved host '{clean}'."

        activate_mac_app("Termius", timeout=self._timeout)
        self._sleep(0.4)
        if not clean:
            return "Opened Termius."
        post_keycode(KEYCODE_K, cmd=True)
        self._sleep(0.25)
        type_unicode_human(clean, sleep_fn=self._sleep)
        self._sleep(0.35)
        post_keycode(KEYCODE_RETURN)
        return f"Opened Termius and initiated SSH connection to saved host '{clean}'."

    def run_command(self, command: str, host_name: str = "") -> str:
        """Type and run a command in the active Termius SSH terminal (dangerous; Touch ID + hard blocks)."""
        clean_cmd = command.strip()
        if not clean_cmd:
            raise ValueError("Command must not be empty.")

        # Enforce Phase 4 hard blocks (sudo, rm home/system, disk format, keychain) even on Termius commands
        if self.safety_gate is not None:
            blocked = self.safety_gate.check_hard_blocks("run_shell", {"command": clean_cmd})
            if blocked:
                return f"BLOCKED by safety rule (cannot be overridden): {blocked}"

        if host_name.strip():
            self.connect_host(host_name)
            self._sleep(1.0)
        elif self._custom_osa is not None:
            self._osa('tell application "Termius" to activate', self._timeout)
            self._sleep(0.25)
        else:
            activate_mac_app("Termius", timeout=self._timeout)
            self._sleep(0.25)

        if self._custom_osa is not None:
            self._osa(f'tell application "System Events" to keystroke "{_esc_as(clean_cmd)}"', self._timeout)
            self._sleep(0.15)
            self._osa('tell application "System Events" to key code 36', self._timeout)
        else:
            type_unicode_human(clean_cmd, sleep_fn=self._sleep)
            self._sleep(0.15)
            post_keycode(KEYCODE_RETURN)
        return f"Sent command to Termius terminal: {clean_cmd}"


class AntigravityCoderAssistant:
    """Refines spoken coding ideas using local files + Ollama and pastes into Antigravity IDE."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        brain: Any | None = None,
        osascript_fn: Callable[[str, float], subprocess.CompletedProcess[str]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.brain = brain
        self._custom_osa = osascript_fn
        self._osa = osascript_fn or _default_osascript
        self._sleep = sleep_fn
        self._timeout = config.timeout("screen_control")

    def search_local_files(self, query: str, folder: str = "~", max_results: int = 20) -> str:
        """Search user directories for files whose name matches query (skips system/keychain/venv dirs)."""
        q = query.strip().lower()
        if not q:
            raise ValueError("Search query must not be empty.")
        root = Path(folder).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            return f"Folder not found: {root}"

        limit = max(1, min(int(max_results), 50))
        matches: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root):
            # Prune skipped/hidden/keychain directories in place
            dirnames[:] = [
                d for d in dirnames
                if d not in _SKIP_SEARCH_DIRS and not d.startswith(".") and "keychain" not in d.lower()
            ]
            for fname in filenames:
                if q in fname.lower():
                    matches.append(str(Path(dirpath) / fname))
                    if len(matches) >= limit:
                        break
            if len(matches) >= limit:
                break

        if not matches:
            return f"No files matching '{query}' found under {root}."
        return "\n".join(matches)

    def _collect_context(self, project_folder: str = "", target_files: str = "") -> str:
        parts: list[str] = []
        if project_folder.strip():
            pf = Path(project_folder).expanduser().resolve()
            if pf.exists() and pf.is_dir():
                entries = sorted(
                    p.name for p in pf.iterdir()
                    if not p.name.startswith(".") and p.name not in _SKIP_SEARCH_DIRS
                )[:40]
                parts.append(f"Project folder: {pf}\nTop-level entries: {', '.join(entries)}")

        if target_files.strip():
            for raw_f in [x.strip() for x in target_files.split(",") if x.strip()][:3]:
                fp = Path(raw_f).expanduser()
                if not fp.is_absolute() and project_folder.strip():
                    fp = (Path(project_folder).expanduser() / fp).resolve()
                if fp.exists() and fp.is_file():
                    snippet = fp.read_text(encoding="utf-8", errors="replace")[:1500]
                    parts.append(f"File {fp.name} (excerpt):\n{snippet}")
        return "\n\n".join(parts)

    def _detect_antigravity_app(self) -> str:
        for candidate in ("Antigravity IDE", "Antigravity"):
            if Path(f"/Applications/{candidate}.app").exists():
                return candidate
        return "Antigravity IDE"

    def refine_and_send(
        self,
        rough_idea: str,
        project_folder: str = "",
        target_files: str = "",
        paste_into_antigravity: bool = True,
        submit: bool = False,
    ) -> str:
        """Refine a spoken coding idea with local Ollama + local file context and paste into Antigravity IDE."""
        idea = rough_idea.strip()
        if not idea:
            raise ValueError("Please describe what you want to build or fix.")

        context = self._collect_context(project_folder, target_files)
        if self.brain is not None:
            refiner_prompt = (
                "Rewrite the user's rough spoken coding request into a concise, structured, high-clarity "
                "engineering prompt ready to paste into Antigravity IDE.\n"
                "Include:\n"
                "1. Goal (1-2 clear sentences)\n"
                "2. Relevant files/context (only what was provided)\n"
                "3. Concrete requirements & edge cases\n"
                "4. Verification steps\n"
                "Output ONLY the refined prompt text with no extra chatter.\n\n"
                f"User's rough request: {idea}\n"
                + (f"\nLocal workspace context:\n{context}\n" if context else "")
            )
            refined = self.brain.chat(refiner_prompt, json_mode=False, remember=False)
        else:
            refined = (
                f"Goal: {idea}\n"
                + (f"Context:\n{context}\n" if context else "")
                + "Requirements: Implement cleanly, preserve existing safety rules, and run tests to verify."
            )

        if not paste_into_antigravity:
            return f"Refined Antigravity prompt:\n\n{refined}"

        app_name = self._detect_antigravity_app()
        if self._custom_osa is not None:
            subprocess.run(["pbcopy"], input=refined, text=True, timeout=5, check=False)
            self._osa(f'tell application "{_esc_as(app_name)}" to activate', self._timeout)
            self._sleep(0.35)
            self._osa('tell application "System Events" to keystroke "v" using {command down}', self._timeout)
            if submit:
                self._sleep(0.2)
                self._osa('tell application "System Events" to key code 36', self._timeout)
                return f"Refined and submitted prompt to {app_name}:\n\n{refined}"
            return f"Pasted refined prompt into {app_name} (ready for you to review and press Enter):\n\n{refined}"

        # Live macOS path: activate Antigravity + in-process Quartz Cmd+V (never hits osascript error 1002!)
        activate_mac_app(app_name, timeout=self._timeout)
        self._sleep(0.4)
        paste_text_clipboard(refined, sleep_fn=self._sleep)
        if submit:
            self._sleep(0.2)
            post_keycode(KEYCODE_RETURN)
            return f"Refined and submitted prompt to {app_name}:\n\n{refined}"

        return f"Pasted refined prompt into {app_name} (ready for you to review and press Enter):\n\n{refined}"


class ChromeController:
    """Native macOS AppleScript controller for Google Chrome tasks."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        safety_gate: SafetyGate | None = None,
        osascript_fn: Callable[[str, float], subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.config = config
        self.safety_gate = safety_gate
        self._osa = osascript_fn or _default_osascript
        self._timeout = config.timeout("screen_control")

    def _run_as(self, script: str) -> str:
        proc = self._osa(script, self._timeout)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip() or f"osascript exited with code {proc.returncode}"
            raise RuntimeError(err)
        return proc.stdout.strip()

    def open_url(self, url: str, new_tab: bool = True) -> str:
        target = url.strip()
        if not target:
            raise ValueError("URL must not be empty.")
        if not re.match(r"^https?://", target, re.IGNORECASE):
            target = "https://" + target
        esc = _esc_as(target)
        if new_tab:
            script = (
                'tell application "Google Chrome"\n'
                "  activate\n"
                "  if (count of windows) = 0 then make new window\n"
                f'  make new tab at end of tabs of front window with properties {{URL:"{esc}"}}\n'
                "end tell"
            )
        else:
            script = (
                'tell application "Google Chrome"\n'
                "  activate\n"
                "  if (count of windows) = 0 then make new window\n"
                f'  set URL of active tab of front window to "{esc}"\n'
                "end tell"
            )
        self._run_as(script)
        return f"Opened {target} in Google Chrome."

    def search(self, query: str) -> str:
        q = query.strip()
        if not q:
            raise ValueError("Search query must not be empty.")
        url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(q)
        return self.open_url(url, new_tab=True)

    def list_tabs(self) -> str:
        script = (
            'tell application "Google Chrome"\n'
            "  set outList to {}\n"
            "  set wIdx to 1\n"
            "  repeat with w in windows\n"
            "    set tIdx to 1\n"
            "    repeat with t in tabs of w\n"
            '      set end of outList to "[W" & wIdx & " T" & tIdx & "] " & (title of t) & " — " & (URL of t)\n'
            "      set tIdx to tIdx + 1\n"
            "    end repeat\n"
            "    set wIdx to wIdx + 1\n"
            "  end repeat\n"
            '  set AppleScript\'s text item delimiters to linefeed\n'
            "  return outList as text\n"
            "end tell"
        )
        out = self._run_as(script)
        return out or "No open tabs in Google Chrome."

    def switch_tab(self, query: str) -> str:
        q = query.strip()
        if not q:
            raise ValueError("Provide a tab title or URL keyword to switch to.")
        esc = _esc_as(q.lower())
        script = (
            'tell application "Google Chrome"\n'
            "  activate\n"
            "  repeat with w in windows\n"
            "    set tIdx to 1\n"
            "    repeat with t in tabs of w\n"
            f'      if ((title of t) contains "{esc}") or ((URL of t) contains "{esc}") then\n'
            "        set active tab index of w to tIdx\n"
            "        set index of w to 1\n"
            '        return "Switched to tab: " & (title of t)\n'
            "      end if\n"
            "      set tIdx to tIdx + 1\n"
            "    end repeat\n"
            "  end repeat\n"
            '  return "No matching Chrome tab found."\n'
            "end tell"
        )
        return self._run_as(script)

    def read_active_tab(self, max_chars: int = 3500) -> str:
        clamped = max(200, min(int(max_chars), 8000))
        meta = self._run_as(
            'tell application "Google Chrome"\n'
            '  if (count of windows) = 0 then return "NO_WINDOWS"\n'
            "  return (title of active tab of front window) & linefeed & (URL of active tab of front window)\n"
            "end tell"
        )
        if meta == "NO_WINDOWS":
            return "No Google Chrome window is open right now."
        js = f"document.body ? document.body.innerText.slice(0, {clamped}) : ''"
        try:
            body = self._run_as(
                f'tell application "Google Chrome" to execute active tab of front window javascript "{_esc_as(js)}"'
            )
            return f"{meta}\n\n{body}"
        except RuntimeError as exc:
            if "JavaScript" in str(exc) or "Apple Events" in str(exc):
                return (
                    f"{meta}\n\n(Note: To let Edith read page content in Chrome, enable "
                    "Chrome -> View -> Developer -> Allow JavaScript from Apple Events once.)"
                )
            raise

    def click_element(self, text: str) -> str:
        target = text.strip()
        if not target:
            raise ValueError("Specify the button or link text to click.")

        # Sensitive actions in Chrome (payments, checkout, delete, send) require Touch ID!
        if _DANGEROUS_CHROME_CLICK_RE.search(target):
            if self.safety_gate is None:
                return "Blocked: Touch ID SafetyGate required for sensitive Chrome click."
            decision = self.safety_gate.authorize_dangerous(
                tool_name="chrome_click_element",
                arguments={"text": target},
                plain_description=f"Click sensitive button/link '{target}' in Google Chrome",
            )
            if not decision.allowed:
                log_audit_event(
                    event_type="chrome_click_denied",
                    tool_name="chrome_click_element",
                    tool_input={"text": target},
                    risk_level="dangerous",
                    approval_required=True,
                    approved=False,
                    touch_id_result=decision.touch_id_status,
                    result_summary=decision.reason,
                )
                return f"Denied by Touch ID: {decision.reason}"

        js_target = json.dumps(target.lower())
        js = (
            "(function(){"
            f"var q={js_target};"
            "var els=Array.from(document.querySelectorAll('a,button,[role=button],input[type=submit],input[type=button]'));"
            "var hit=els.find(function(e){return ((e.innerText||e.value||e.getAttribute('aria-label')||'').toLowerCase().indexOf(q)!==-1);});"
            "if(!hit) return 'NOT_FOUND';"
            "hit.click();"
            "return 'CLICKED:' + (hit.innerText||hit.value||q).trim().slice(0,80);"
            "})()"
        )
        script = (
            'tell application "Google Chrome"\n'
            '  if (count of windows) = 0 then return "NO_WINDOWS"\n'
            f'  return execute active tab of front window javascript "{_esc_as(js)}"\n'
            "end tell"
        )
        out = self._run_as(script)
        if out == "NO_WINDOWS":
            return "No Google Chrome window is open right now."
        if out == "NOT_FOUND":
            return f"Could not find a clickable button or link matching '{target}' on the active Chrome tab."
        return f"Google Chrome: {out}"

    def close_tab(self, query: str = "") -> str:
        q = query.strip()
        if not q:
            out = self._run_as(
                'tell application "Google Chrome"\n'
                '  if (count of windows) = 0 then return "NO_WINDOWS"\n'
                "  close active tab of front window\n"
                '  return "Closed active Google Chrome tab."\n'
                "end tell"
            )
            return "No Google Chrome window is open right now." if out == "NO_WINDOWS" else out
        esc = _esc_as(q.lower())
        script = (
            'tell application "Google Chrome"\n'
            "  repeat with w in windows\n"
            "    repeat with t in tabs of w\n"
            f'      if ((title of t) contains "{esc}") or ((URL of t) contains "{esc}") then\n'
            "        set tTitle to title of t\n"
            "        close t\n"
            '        return "Closed Chrome tab: " & tTitle\n'
            "      end if\n"
            "    end repeat\n"
            "  end repeat\n"
            '  return "No matching Chrome tab found to close."\n'
            "end tell"
        )
        return self._run_as(script)


def register_workspace_tools(
    registry: ToolRegistry,
    config: EdithConfig,
    *,
    safety_gate: SafetyGate | None = None,
    brain: Any | None = None,
    termius: TermiusController | None = None,
    antigravity: AntigravityCoderAssistant | None = None,
    chrome: ChromeController | None = None,
) -> tuple[TermiusController, AntigravityCoderAssistant, ChromeController]:
    """Register Termius, Antigravity coding refiner, local file search, and Google Chrome tools."""
    t_ctrl = termius or TermiusController(config, safety_gate=safety_gate)
    ag_ctrl = antigravity or AntigravityCoderAssistant(config, brain=brain)
    ch_ctrl = chrome or ChromeController(config, safety_gate=safety_gate)

    # --- Termius ---
    registry.register(
        ToolSpec(
            name="termius_connect",
            description="Open Termius and connect to a saved SSH server host by name.",
            parameters={
                "host_name": {"type": "string", "description": "Saved Termius host/server name (optional to just open Termius)."}
            },
            required=[],
            func=t_ctrl.connect_host,
            risk_level="safe",
            preview_fn=lambda a: f"Open Termius and connect to SSH host '{a.get('host_name', '')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="termius_run_command",
            description="Run a shell command inside a Termius SSH terminal session (always dangerous; requires Touch ID).",
            parameters={
                "command": {"type": "string", "description": "Command to execute in the Termius SSH terminal."},
                "host_name": {"type": "string", "description": "Optional saved Termius host to connect to first."},
            },
            required=["command"],
            func=t_ctrl.run_command,
            risk_level="dangerous",
            preview_fn=lambda a: f"Run SSH command in Termius ({a.get('host_name') or 'active tab'}): {a.get('command')}",
        )
    )

    # --- Local Files + Antigravity Prompt Refiner ---
    registry.register(
        ToolSpec(
            name="search_local_files",
            description="Search local user folders for project files by filename.",
            parameters={
                "query": {"type": "string", "description": "Filename keyword to search for."},
                "folder": {"type": "string", "description": "Folder to search under (default '~')."},
                "max_results": {"type": "integer", "description": "Max matching files to return (default 20)."},
            },
            required=["query"],
            func=ag_ctrl.search_local_files,
            risk_level="safe",
            preview_fn=lambda a: f"Search local files matching '{a.get('query')}' in {a.get('folder', '~')}",
        )
    )
    registry.register(
        ToolSpec(
            name="refine_prompt_for_antigravity",
            description=(
                "Refine a rough spoken coding idea into a structured engineering prompt using local file context "
                "and paste it into Antigravity IDE so the user can code easily."
            ),
            parameters={
                "rough_idea": {"type": "string", "description": "The user's spoken coding task or feature idea."},
                "project_folder": {"type": "string", "description": "Optional local project folder path for context."},
                "target_files": {"type": "string", "description": "Optional comma-separated local file paths to include."},
                "paste_into_antigravity": {"type": "boolean", "description": "Paste into Antigravity IDE (default true)."},
                "submit": {"type": "boolean", "description": "Press Enter to submit immediately (default false)."},
            },
            required=["rough_idea"],
            func=ag_ctrl.refine_and_send,
            risk_level="safe",
            preview_fn=lambda a: f"Refine coding prompt and paste into Antigravity IDE: {str(a.get('rough_idea', ''))[:60]!r}",
        )
    )

    # --- Google Chrome Tasks ---
    registry.register(
        ToolSpec(
            name="chrome_open_url",
            description="Open a website URL in Google Chrome.",
            parameters={
                "url": {"type": "string", "description": "Website URL to open, e.g. 'github.com'."},
                "new_tab": {"type": "boolean", "description": "Open in a new tab (default true)."},
            },
            required=["url"],
            func=ch_ctrl.open_url,
            risk_level="safe",
            preview_fn=lambda a: f"Open URL '{a.get('url')}' in Google Chrome",
        )
    )
    registry.register(
        ToolSpec(
            name="chrome_search",
            description="Search Google in a new Google Chrome tab.",
            parameters={"query": {"type": "string", "description": "Search query."}},
            required=["query"],
            func=ch_ctrl.search,
            risk_level="safe",
            preview_fn=lambda a: f"Search Google Chrome for '{a.get('query')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="chrome_list_tabs",
            description="List all open tabs (titles and URLs) in Google Chrome.",
            parameters={},
            required=[],
            func=ch_ctrl.list_tabs,
            risk_level="safe",
            preview_fn=lambda _: "List open Google Chrome tabs",
        )
    )
    registry.register(
        ToolSpec(
            name="chrome_switch_tab",
            description="Switch to an open Google Chrome tab matching a title or URL keyword.",
            parameters={"query": {"type": "string", "description": "Tab title or URL keyword."}},
            required=["query"],
            func=ch_ctrl.switch_tab,
            risk_level="safe",
            preview_fn=lambda a: f"Switch Google Chrome to tab matching '{a.get('query')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="chrome_read_active_tab",
            description="Read the title, URL, and visible page text of the active Google Chrome tab.",
            parameters={"max_chars": {"type": "integer", "description": "Max text length to return (default 3500)."}},
            required=[],
            func=ch_ctrl.read_active_tab,
            risk_level="safe",
            preview_fn=lambda _: "Read active Google Chrome tab",
        )
    )
    registry.register(
        ToolSpec(
            name="chrome_click_element",
            description="Click a button or link by visible text on the active Google Chrome tab (Touch ID required for payment/delete/send).",
            parameters={"text": {"type": "string", "description": "Visible text of the button or link to click."}},
            required=["text"],
            func=ch_ctrl.click_element,
            risk_level="safe",
            preview_fn=lambda a: f"Click '{a.get('text')}' in Google Chrome",
        )
    )
    registry.register(
        ToolSpec(
            name="chrome_close_tab",
            description="Close the active Google Chrome tab or a tab matching a title/URL keyword.",
            parameters={"query": {"type": "string", "description": "Optional tab title/URL keyword to close (default active tab)."}},
            required=[],
            func=ch_ctrl.close_tab,
            risk_level="safe",
            preview_fn=lambda a: f"Close Google Chrome tab ({a.get('query') or 'active tab'})",
        )
    )

    return t_ctrl, ag_ctrl, ch_ctrl
