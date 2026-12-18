"""Phase 2: The Agent Loop — structured JSON tool calling with safety confirmation.

Master & Debugging Rules enforced:
- Sends user message + registered tool list to the local Ollama model.
- Parses structured JSON response (`tool_call` or `final_answer`).
- Validates every tool call against ToolRegistry; rejects unknown tools.
- On malformed tool call: logs it, asks the model ONCE to fix its JSON, and if
  it fails again, tells the user in plain words to rephrase (never crashes).
- Enforces max_steps (default 10) so the loop can never run away.
- Starts in confirm mode (prints every tool call and waits for 'yes').
- Plugs cleanly into Phase 4 SafetyGate for Touch ID, hard blocks, and backups.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from mac_agent.brain import Brain, BrainError
from mac_agent.config import EdithConfig
from mac_agent.language import (
    build_language_prompt_instruction,
    set_conversation_language,
)
from mac_agent.logging_setup import get_agent_logger, get_debug_logger, log_audit_event
from mac_agent.tools import (
    ToolRegistry,
    ToolSpec,
    ToolValidationError,
    build_core_registry,
    discover_installed_apps,
)

ConfirmCallback = Callable[[str], bool]


def _default_terminal_confirm(prompt_text: str) -> bool:
    print(f"\n[CONFIRM] {prompt_text}")
    try:
        answer = input("Type 'yes' to allow this action: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer == "yes"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from model output (handles optional markdown fences)."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    elif not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Model output JSON must be an object.")
    return parsed


def _format_compact_tools(registry: ToolRegistry) -> str:
    """Render a compact, token-efficient tool list for fast local LLM inference."""
    lines: list[str] = []
    for spec in registry.list_tools():
        params: list[str] = []
        for pname, pinfo in spec.parameters.items():
            ptype = pinfo.get("type", "string")
            req_mark = "" if pname in spec.required else "?"
            if "enum" in pinfo:
                ptype = "|".join(repr(v) for v in pinfo["enum"])
            params.append(f"{pname}{req_mark}: {ptype}")
        sig = f"{spec.name}({', '.join(params)})"
        desc = spec.description.split(".")[0].strip()
        lines.append(f"- {sig} [{spec.risk_level}]: {desc}")
    return "\n".join(lines)


def _load_saved_notes_block(config: EdithConfig) -> str:
    try:
        from mac_agent.memory_notes import NotesMemoryStore

        block = NotesMemoryStore(config).format_for_system_prompt()
        if block:
            return (
                "Saved User Notes (always refer to these facts/preferences when helping the user):\n"
                f"{block}\n\n"
            )
    except Exception:
        pass
    return ""


def _build_tool_system_prompt(config: EdithConfig, registry: ToolRegistry) -> str:
    tools_text = _format_compact_tools(registry)
    apps = discover_installed_apps(limit=50)
    apps_line = f"Installed Mac apps: {', '.join(apps)}\n\n" if apps else ""
    notes_block = _load_saved_notes_block(config)
    lang_block = build_language_prompt_instruction(config)
    return (
        f"You are {config.agent_name}, a careful local assistant on the user's MacBook.\n"
        "You can ONLY act through the tools below. Never guess a command; when unsure, ask the user.\n"
        "Never attempt to switch safety mode or bypass Touch ID.\n"
        "When asked to open or close an app, ALWAYS use the exact app the user named (matching Installed Mac apps, e.g. 'nice gram' -> 'Nicegram') — NEVER substitute a different app like WhatsApp.\n"
        "When the user asks you to save or remember something as a note, call save_note so you remember it permanently in future sessions.\n\n"
        f"{lang_block}\n"
        "Respond with a SINGLE JSON object in one of two exact formats:\n"
        '1) Tool call: {"action": "tool_call", "tool": "<name>", "arguments": {<params>}}\n'
        '2) Final answer: {"action": "final_answer", "answer": "<reply>"}\n\n'
        "Rules: use only exact tool names listed below; omit optional params if unused; no extra text outside JSON.\n\n"
        f"{notes_block}"
        f"{apps_line}"
        f"Tools:\n{tools_text}"
    )


class Agent:
    """Bounded tool-calling agent loop backed by local Ollama Brain."""

    def __init__(
        self,
        config: EdithConfig,
        brain: Brain,
        registry: ToolRegistry,
        *,
        safety_gate: Any | None = None,
        confirm_callback: ConfirmCallback | None = None,
    ) -> None:
        self.config = config
        self.brain = brain
        self.registry = registry
        self.safety_gate = safety_gate
        self.confirm_callback = confirm_callback or _default_terminal_confirm
        self._agent_log = get_agent_logger()
        self._debug_log = get_debug_logger()
        self._cancelled = False
        self.refresh_system_prompt()

    def refresh_system_prompt(self) -> None:
        self.brain.set_system_prompt(_build_tool_system_prompt(self.config, self.registry))

    def cancel(self) -> None:
        """Immediately halt the current agent loop (used by Phase 6 kill switch)."""
        self._cancelled = True
        self._agent_log.warning("Agent loop cancelled via kill switch.")

    def reset_cancel(self) -> None:
        self._cancelled = False

    def _authorize_and_run(self, spec: ToolSpec, arguments: dict[str, Any]) -> str:
        """Apply SafetyGate (if configured) and confirm-mode approval, then execute."""
        preview = spec.describe_action(arguments)
        dry_run = self.config.dry_run
        mode = self.config.mode

        # Phase 4 Safety Gate: hard blocks ALWAYS run first (even in dry-run / confirm mode)
        if self.safety_gate is not None:
            hard_block_reason = self.safety_gate.check_hard_blocks(spec.name, arguments)
            if hard_block_reason:
                log_audit_event(
                    event_type="hard_block",
                    tool_name=spec.name,
                    tool_input=arguments,
                    risk_level=spec.risk_level,
                    approval_required=True,
                    approved=False,
                    touch_id_result="blocked",
                    result_summary=hard_block_reason,
                    dry_run=dry_run,
                )
                return f"BLOCKED by safety rule (cannot be overridden): {hard_block_reason}"

        # Dry-run shows what would happen without executing side effects
        if dry_run:
            result = self.registry.execute_safely(spec, arguments, dry_run=True)
            log_audit_event(
                event_type="dry_run",
                tool_name=spec.name,
                tool_input=arguments,
                risk_level=spec.risk_level,
                approval_required=False,
                approved=True,
                touch_id_result="dry_run",
                result_summary=result,
                dry_run=True,
            )
            return result

        # Dangerous tools MUST pass the Phase 4 Touch ID gate (or confirm fallback if gate not wired yet)
        if spec.risk_level == "dangerous":
            if self.safety_gate is not None:
                gate_decision = self.safety_gate.authorize_dangerous(
                    tool_name=spec.name,
                    arguments=arguments,
                    plain_description=preview,
                    confirm_callback=self.confirm_callback if mode == "confirm" else None,
                )
                if not gate_decision.allowed:
                    log_audit_event(
                        event_type="tool_denied",
                        tool_name=spec.name,
                        tool_input=arguments,
                        risk_level=spec.risk_level,
                        approval_required=True,
                        approved=False,
                        touch_id_result=gate_decision.touch_id_status,
                        result_summary=gate_decision.reason,
                    )
                    return f"Action denied: {gate_decision.reason}"

                result = self.registry.execute_safely(spec, arguments, dry_run=False)
                log_audit_event(
                    event_type="tool_executed",
                    tool_name=spec.name,
                    tool_input=arguments,
                    risk_level=spec.risk_level,
                    approval_required=True,
                    approved=True,
                    touch_id_result=gate_decision.touch_id_status,
                    result_summary=result,
                )
                return result

            # Pre-Phase-4 confirm-mode gate
            approved = self.confirm_callback(f"[DANGEROUS] {preview}")
            if not approved:
                log_audit_event(
                    event_type="tool_denied",
                    tool_name=spec.name,
                    tool_input=arguments,
                    risk_level=spec.risk_level,
                    approval_required=True,
                    approved=False,
                    touch_id_result="not_configured",
                    result_summary="User declined confirmation",
                )
                return "Action denied by user."
            result = self.registry.execute_safely(spec, arguments, dry_run=False)
            log_audit_event(
                event_type="tool_executed",
                tool_name=spec.name,
                tool_input=arguments,
                risk_level=spec.risk_level,
                approval_required=True,
                approved=True,
                touch_id_result="not_configured",
                result_summary=result,
            )
            return result

        # Safe tools: require confirmation in confirm mode, auto-run in normal mode
        approval_required = mode == "confirm"
        if approval_required:
            approved = self.confirm_callback(f"[SAFE] {preview}")
            if not approved:
                log_audit_event(
                    event_type="tool_denied",
                    tool_name=spec.name,
                    tool_input=arguments,
                    risk_level=spec.risk_level,
                    approval_required=True,
                    approved=False,
                    touch_id_result="not_required",
                    result_summary="User declined confirmation",
                )
                return "Action denied by user."

        result = self.registry.execute_safely(spec, arguments, dry_run=False)
        log_audit_event(
            event_type="tool_executed",
            tool_name=spec.name,
            tool_input=arguments,
            risk_level=spec.risk_level,
            approval_required=approval_required,
            approved=True,
            touch_id_result="not_required",
            result_summary=result,
        )
        return result

    def _parse_model_step(self, raw_reply: str) -> tuple[str, Any]:
        """Parse and validate a model reply into ('final_answer', str) or ('tool_call', (spec, args)).

        Accepts both canonical format:
          {"action": "tool_call", "tool": "<name>", "arguments": {...}}
        and common 7B local-model shorthand (still strictly validated against ToolRegistry):
          {"action": "<registered_tool_name>", ...params...}
          {"tool": "<registered_tool_name>", "arguments": {...}}
        """
        obj = _extract_json_object(raw_reply)
        action = obj.get("action")

        if action == "final_answer":
            answer = obj.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                raise ToolValidationError("final_answer must contain a non-empty string 'answer'.")
            return "final_answer", answer.strip()

        if action == "tool_call":
            tool_name = obj.get("tool")
            arguments = obj.get("arguments", {})
            spec, validated_args = self.registry.validate_call(tool_name, arguments)
            return "tool_call", (spec, validated_args)

        # Shorthand 1: {"action": "<registered_tool_name>", "arguments": {...}} or flat args
        if isinstance(action, str) and self.registry.has(action):
            if "arguments" in obj and isinstance(obj["arguments"], dict):
                arguments = obj["arguments"]
            else:
                arguments = {k: v for k, v in obj.items() if k not in ("action", "tool")}
                # Handle {"action": "open_app", "tool": "WhatsApp"} edge case where model put single arg in 'tool'
                spec_obj = self.registry.get(action)
                if not arguments and "tool" in obj and spec_obj and len(spec_obj.required) == 1:
                    arguments = {spec_obj.required[0]: obj["tool"]}
            spec, validated_args = self.registry.validate_call(action, arguments)
            return "tool_call", (spec, validated_args)

        # Shorthand 2: {"tool": "<registered_tool_name>", "arguments": {...}} without "action"
        if action is None and isinstance(obj.get("tool"), str) and self.registry.has(obj["tool"]):
            tool_name = obj["tool"]
            arguments = obj.get("arguments")
            if arguments is None:
                arguments = {k: v for k, v in obj.items() if k != "tool"}
            spec, validated_args = self.registry.validate_call(tool_name, arguments)
            return "tool_call", (spec, validated_args)

        raise ToolValidationError(
            f"Malformed response: 'action' must be 'tool_call' or 'final_answer', got {action!r}"
        )

    def handle_message(self, user_message: str) -> str:
        """Run up to max_steps (10) of the structured tool-calling loop."""
        self._cancelled = False
        max_steps = self.config.max_steps
        next_prompt = user_message

        for step in range(1, max_steps + 1):
            if self._cancelled:
                return "Stopped: Edith was halted by the kill switch."

            if self.config.debug:
                print(f"[DEBUG][step {step}/{max_steps}] Sending to model: {next_prompt}")

            try:
                raw_reply = self.brain.chat(next_prompt, json_mode=True)
            except BrainError as exc:
                return f"I could not reach the local model: {exc}"

            if self.config.debug:
                print(f"[DEBUG][step {step}/{max_steps}] Raw model output: {raw_reply}")

            # Try parsing; if malformed, log and ask the model ONCE to fix it
            try:
                kind, payload = self._parse_model_step(raw_reply)
            except (json.JSONDecodeError, ValueError, ToolValidationError) as exc:
                self._agent_log.warning("Malformed tool call on step %d: %s", step, exc)
                self._debug_log.debug("Malformed raw output: %s", raw_reply)
                log_audit_event(
                    event_type="malformed_tool_call",
                    tool_name=str(raw_reply[:60]),
                    tool_input={},
                    risk_level="unknown",
                    approval_required=False,
                    approved=False,
                    result_summary=str(exc),
                )
                fix_prompt = (
                    f"Your previous JSON response was invalid ({exc}). "
                    "Fix it now. Do NOT claim you completed an action in a final_answer if you have not called the tool yet. "
                    "Respond ONLY with a valid JSON object matching either "
                    '{"action": "tool_call", "tool": "<registered_tool>", "arguments": {...}} '
                    'or {"action": "final_answer", "answer": "..."}.'
                )
                try:
                    retry_reply = self.brain.chat(fix_prompt, json_mode=True)
                except BrainError as bexc:
                    return f"I could not reach the local model while recovering: {bexc}"
                if self.config.debug:
                    print(f"[DEBUG][step {step}/{max_steps}] Retry raw output: {retry_reply}")
                try:
                    kind, payload = self._parse_model_step(retry_reply)
                except (json.JSONDecodeError, ValueError, ToolValidationError) as exc2:
                    self._agent_log.error("Model failed malformed-call retry: %s", exc2)
                    return (
                        "I had trouble formatting a valid action for your request. "
                        "Could you please rephrase what you would like me to do?"
                    )

            if kind == "final_answer":
                return str(payload)

            spec, validated_args = payload
            if self.config.debug:
                print(f"[DEBUG][step {step}/{max_steps}] Tool call: {spec.name}({validated_args})")

            tool_result = self._authorize_and_run(spec, validated_args)

            if self.config.debug:
                print(f"[DEBUG][step {step}/{max_steps}] Tool result: {tool_result}")

            next_prompt = (
                f"Tool '{spec.name}' returned:\n{tool_result}\n\n"
                "Continue and either call another registered tool or return a final_answer JSON."
            )

        self._agent_log.warning("Agent loop reached max_steps (%d).", max_steps)
        return (
            f"I stopped after reaching the safety limit of {max_steps} steps. "
            "Please check the logs or rephrase your request."
        )


def build_default_agent(
    config: EdithConfig,
    *,
    confirm_callback: ConfirmCallback | None = None,
) -> Agent:
    """Build an Agent wired with SafetyGate (when available) and all registered tools."""
    brain = Brain(config)
    safety_gate = None
    backup_hook = None
    try:
        from mac_agent.safety import SafetyGate  # type: ignore

        safety_gate = SafetyGate(config)
        backup_hook = safety_gate.backup_file
    except ImportError:
        pass

    registry = build_core_registry(config, backup_hook=backup_hook)

    # Dynamically register higher-phase tools as those modules are built
    for module_name, register_fn in (
        ("mac_agent.project_tools", "register_project_tools"),
        ("mac_agent.system_controls", "register_system_control_tools"),
        ("mac_agent.phone", "register_phone_tools"),
        ("mac_agent.messaging", "register_messaging_tools"),
        ("mac_agent.voice_notes", "register_voice_note_tools"),
        ("mac_agent.workspace_tools", "register_workspace_tools"),
        ("mac_agent.memory_notes", "register_memory_note_tools"),
        ("mac_agent.screen_control", "register_screen_control_tools"),
    ):
        try:
            mod = __import__(module_name, fromlist=[register_fn])
            fn = getattr(mod, register_fn, None)
            if callable(fn):
                fn(registry, config, safety_gate=safety_gate, brain=brain)
        except ImportError:
            continue

    # Register built-in conversation language switcher (safe, works across English / Hindi / Hinglish)
    def _tool_switch_language(language: str) -> str:
        _canonical, confirmation = set_conversation_language(config, language)
        return confirmation

    registry.register(
        ToolSpec(
            name="switch_language",
            description=(
                "Switch Edith's conversation, listening, and speaking language between "
                "'english', 'hindi' (हिंदी), and 'hinglish' (bilingual auto)."
            ),
            risk_level="safe",
            parameters={
                "language": {
                    "type": "string",
                    "enum": ["english", "hindi", "hinglish"],
                    "description": "Target conversation language: 'english', 'hindi', or 'hinglish'.",
                }
            },
            required=("language",),
            func=_tool_switch_language,
        )
    )

    agent = Agent(
        config=config,
        brain=brain,
        registry=registry,
        safety_gate=safety_gate,
        confirm_callback=confirm_callback,
    )
    # Refresh system prompt immediately after save_note / delete_note / switch_language executes
    orig_exec = registry.execute_safely

    def _exec_with_note_refresh(spec: ToolSpec, arguments: dict[str, Any], *, dry_run: bool = False) -> str:
        out = orig_exec(spec, arguments, dry_run=dry_run)
        if not dry_run and spec.name in ("save_note", "delete_note", "switch_language"):
            agent.refresh_system_prompt()
        return out

    registry.execute_safely = _exec_with_note_refresh  # type: ignore[method-assign]
    return agent


def run_agent_cli(config: EdithConfig) -> None:
    """Interactive terminal loop for Edith with tool calling."""
    agent = build_default_agent(config)
    print(
        f"=== {config.agent_name} Agent (model={config.ollama_model}, "
        f"mode={config.mode}, dry_run={config.dry_run}) ==="
    )
    print(f"Loaded {len(agent.registry.list_tools())} tools. Type 'exit' to quit, '/reset' to clear memory.\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        if user_input.lower() == "/reset":
            agent.brain.reset_memory()
            agent.refresh_system_prompt()
            print(f"{config.agent_name}> Session memory cleared.\n")
            continue

        print(f"{config.agent_name} is thinking...", end="\r", flush=True)
        try:
            reply = agent.handle_message(user_input)
            print(" " * 40, end="\r", flush=True)
            print(f"{config.agent_name}> {reply}\n")
        except KeyboardInterrupt:
            agent.cancel()
            print(" " * 40, end="\r", flush=True)
            print(f"\n[{config.agent_name}] Request cancelled. Type another message or 'exit' to quit.\n")
