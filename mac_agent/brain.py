"""Phase 1: The Brain — Local Ollama chat interface with session memory.

Privacy guarantee:
- Connects ONLY to the local Ollama HTTP API (127.0.0.1 / localhost).
- Enforces timeouts on every model request so Edith can never hang.
"""

from __future__ import annotations

import json
import traceback
from typing import Any

import requests

from mac_agent.config import EdithConfig
from mac_agent.logging_setup import get_agent_logger, get_debug_logger

DEFAULT_SYSTEM_PROMPT = (
    "You are Edith, a careful assistant running locally on the user's MacBook. "
    "You can only act through the tools you are given. "
    "You must never guess a command, and when unsure you ask the user. "
    "Never claim you ran an action unless a tool actually executed and returned a result. "
    "Never attempt to change your own safety mode or bypass Touch ID."
)


class BrainError(RuntimeError):
    """Raised when the local Ollama model fails or times out."""


class Brain:
    """Manages local Ollama conversation state and completions."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        system_prompt: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.http = session or requests.Session()
        self.history: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt}
        ]
        self._agent_log = get_agent_logger()
        self._debug_log = get_debug_logger()

    def reset_memory(self) -> None:
        """Clear session conversation history while preserving the system prompt."""
        self.history = [{"role": "system", "content": self.system_prompt}]
        self._agent_log.info("Brain session memory cleared.")

    def set_system_prompt(self, prompt: str) -> None:
        """Replace the system prompt at index 0 of session memory."""
        self.system_prompt = prompt
        if self.history and self.history[0]["role"] == "system":
            self.history[0]["content"] = prompt
        else:
            self.history.insert(0, {"role": "system", "content": prompt})

    def is_ollama_running(self, timeout: float = 3.0) -> bool:
        """Return True if local Ollama HTTP server responds."""
        try:
            resp = self.http.get(f"{self.config.ollama_url}/api/tags", timeout=timeout)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def list_local_models(self, timeout: float = 5.0) -> list[str]:
        """Return names of models currently pulled in local Ollama."""
        try:
            resp = self.http.get(f"{self.config.ollama_url}/api/tags", timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        except requests.RequestException as exc:
            self._debug_log.debug("Failed to list local Ollama models: %s", exc)
            return []

    def is_model_available(self, model_name: str | None = None) -> bool:
        """Check whether the configured (or given) model is pulled locally."""
        target = model_name or self.config.ollama_model
        models = self.list_local_models()
        for m in models:
            if m == target or m.startswith(f"{target}:") or target.startswith(f"{m}:"):
                return True
            if ":" not in target and m == f"{target}:latest":
                return True
        return False

    def chat(
        self,
        user_message: str,
        *,
        role: str = "user",
        json_mode: bool = False,
        extra_system: str | None = None,
        remember: bool = True,
    ) -> str:
        """Send a message to local Ollama and return the assistant reply."""
        messages = list(self.history)
        if extra_system:
            messages.append({"role": "system", "content": extra_system})
        messages.append({"role": role, "content": user_message})

        payload: dict[str, Any] = {
            "model": self.config.ollama_model,
            "messages": messages,
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": self.config.ollama_temperature,
            },
        }
        if json_mode:
            payload["format"] = "json"

        timeout = self.config.timeout("model")
        self._debug_log.debug(
            "Ollama request (model=%s, timeout=%ss, json_mode=%s): %s",
            self.config.ollama_model,
            timeout,
            json_mode,
            json.dumps(messages[-2:], ensure_ascii=False),
        )

        try:
            resp = self.http.post(
                f"{self.config.ollama_url}/api/chat",
                json=payload,
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.Timeout as exc:
            msg = (
                f"Local model timed out after {timeout:.0f}s "
                f"(model={self.config.ollama_model}). Please try again."
            )
            self._agent_log.error(msg)
            self._debug_log.debug("Model timeout traceback:\n%s", traceback.format_exc())
            raise BrainError(msg) from exc
        except requests.ConnectionError as exc:
            msg = (
                f"Cannot connect to local Ollama at {self.config.ollama_url}. "
                "Start it with `ollama serve` or open the Ollama app."
            )
            self._agent_log.error(msg)
            self._debug_log.debug("Model connection error:\n%s", traceback.format_exc())
            raise BrainError(msg) from exc
        except (requests.RequestException, ValueError) as exc:
            msg = f"Local Ollama request failed: {exc}"
            self._agent_log.error(msg)
            self._debug_log.debug("Model request error:\n%s", traceback.format_exc())
            raise BrainError(msg) from exc

        reply = data.get("message", {}).get("content", "")
        if not isinstance(reply, str):
            reply = str(reply)
        reply = reply.strip()

        self._debug_log.debug("Ollama raw reply: %s", reply)

        if remember:
            self.history.append({"role": role, "content": user_message})
            self.history.append({"role": "assistant", "content": reply})

        return reply

    def vision_analyze(self, image_base64: str, prompt: str) -> str:
        """Analyze an image locally using Ollama's vision model (used in Phase 8)."""
        timeout = self.config.timeout("model")
        payload = {
            "model": self.config.ollama_vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_base64],
                }
            ],
            "stream": False,
            "options": {"temperature": 0.1},
        }
        self._debug_log.debug(
            "Ollama vision request (model=%s, prompt=%s)",
            self.config.ollama_vision_model,
            prompt,
        )
        try:
            resp = self.http.post(
                f"{self.config.ollama_url}/api/chat",
                json=payload,
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data.get("message", {}).get("content", "")).strip()
        except requests.Timeout as exc:
            msg = f"Local vision model timed out after {timeout:.0f}s."
            self._agent_log.error(msg)
            raise BrainError(msg) from exc
        except (requests.RequestException, ValueError) as exc:
            msg = f"Local vision model failed: {exc}"
            self._agent_log.error(msg)
            raise BrainError(msg) from exc


def run_terminal_chat(brain: Brain) -> None:
    """Simple Phase 1 terminal chat loop for local conversation testing."""
    name = brain.config.agent_name
    print(f"=== {name} Local Chat (model: {brain.config.ollama_model}) ===")
    print("Type 'exit' or 'quit' to stop, '/reset' to clear session memory.\n")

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
            brain.reset_memory()
            print(f"{name}> Session memory cleared.")
            continue

        print(f"{name} is thinking...", end="\r", flush=True)
        try:
            reply = brain.chat(user_input)
            print(" " * 40, end="\r", flush=True)
            print(f"{name}> {reply}\n")
        except KeyboardInterrupt:
            print(" " * 40, end="\r", flush=True)
            print("\n[Cancelled]\n")
        except BrainError as exc:
            print(" " * 40, end="\r", flush=True)
            print(f"[Error] {exc}\n")
