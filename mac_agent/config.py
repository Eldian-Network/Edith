"""Configuration loader and strict validator for Edith (mac_agent).

Safety invariant:
- Execution mode ('confirm' vs 'normal') is ONLY loaded from config.yaml (or
  explicitly toggled by the user in the menu bar UI), never via model tools.
- Startup refuses to proceed if required keys are missing or have invalid types,
  and prints the exact failing dotted key path.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_MODES = ("confirm", "normal")


class ConfigError(ValueError):
    """Raised when config.yaml is missing, malformed, or fails validation."""


def get_app_data_dir() -> Path:
    """Return the directory where Edith stores config.yaml, logs, and backups.

    Priority:
    1. EDITH_DATA_DIR environment variable (useful for tests & custom setups)
    2. ~/Library/Application Support/Edith when running inside a packaged .app bundle
    3. Project root (parent of mac_agent/) when running from source
    """
    env_dir = os.environ.get("EDITH_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    if getattr(sys, "frozen", False):
        app_support = Path.home() / "Library" / "Application Support" / "Edith"
        app_support.mkdir(parents=True, exist_ok=True)
        return app_support

    return Path(__file__).resolve().parent.parent


def get_default_config_path() -> Path:
    """Resolve the default config.yaml path."""
    data_dir = get_app_data_dir()
    candidate = data_dir / "config.yaml"
    if candidate.exists():
        return candidate
    cwd_candidate = Path.cwd() / "config.yaml"
    if cwd_candidate.exists():
        return cwd_candidate
    return candidate


def _require_section(data: dict[str, Any], key: str) -> dict[str, Any]:
    if key not in data:
        raise ConfigError(f"Missing required config section: '{key}'")
    val = data[key]
    if not isinstance(val, dict):
        raise ConfigError(
            f"Invalid config key '{key}': expected mapping/dict, got {type(val).__name__}"
        )
    return val


def _require_type(
    section: dict[str, Any],
    section_name: str,
    key: str,
    expected_type: type | tuple[type, ...],
    *,
    allow_empty: bool = True,
) -> Any:
    dotted = f"{section_name}.{key}"
    if key not in section:
        raise ConfigError(f"Missing required config key: '{dotted}'")
    val = section[key]
    # Note: in Python bool is a subclass of int; guard against bool where int expected
    if expected_type is int and isinstance(val, bool):
        raise ConfigError(f"Invalid config key '{dotted}': expected int, got bool")
    if isinstance(expected_type, tuple) and int in expected_type and bool not in expected_type and isinstance(val, bool):
        raise ConfigError(f"Invalid config key '{dotted}': expected number, got bool")
    if not isinstance(val, expected_type):
        exp_name = (
            " or ".join(t.__name__ for t in expected_type)
            if isinstance(expected_type, tuple)
            else expected_type.__name__
        )
        raise ConfigError(
            f"Invalid config key '{dotted}': expected {exp_name}, got {type(val).__name__}"
        )
    if not allow_empty and isinstance(val, str) and not val.strip():
        raise ConfigError(f"Invalid config key '{dotted}': must not be empty")
    return val


def _require_positive(val: int | float, dotted: str) -> None:
    if val <= 0:
        raise ConfigError(f"Invalid config key '{dotted}': must be > 0, got {val}")


def validate_config(raw: Any) -> dict[str, Any]:
    """Validate raw parsed YAML dict and raise ConfigError naming exact bad key."""
    if not isinstance(raw, dict):
        raise ConfigError("config.yaml root must be a YAML mapping (key: value)")

    # --- agent ---
    agent = _require_section(raw, "agent")
    _require_type(agent, "agent", "name", str, allow_empty=False)
    _require_type(agent, "agent", "wake_phrase", str, allow_empty=False)
    mode = _require_type(agent, "agent", "mode", str, allow_empty=False)
    if mode not in VALID_MODES:
        raise ConfigError(
            f"Invalid config key 'agent.mode': expected one of {VALID_MODES}, got {mode!r}"
        )
    _require_type(agent, "agent", "dry_run", bool)
    max_steps = _require_type(agent, "agent", "max_steps", int)
    _require_positive(max_steps, "agent.max_steps")
    if max_steps > 25:
        raise ConfigError(
            f"Invalid config key 'agent.max_steps': must be <= 25 for safety, got {max_steps}"
        )

    # --- ollama ---
    ollama = _require_section(raw, "ollama")
    base_url = _require_type(ollama, "ollama", "base_url", str, allow_empty=False)
    if not (base_url.startswith("http://127.0.0.1") or base_url.startswith("http://localhost")):
        raise ConfigError(
            f"Invalid config key 'ollama.base_url': privacy rule requires local Ollama URL "
            f"(http://127.0.0.1 or http://localhost), got {base_url!r}"
        )
    _require_type(ollama, "ollama", "model", str, allow_empty=False)
    if "vision_model" in ollama:
        _require_type(ollama, "ollama", "vision_model", str, allow_empty=False)
    temp = _require_type(ollama, "ollama", "temperature", (int, float))
    if not (0.0 <= float(temp) <= 2.0):
        raise ConfigError(
            f"Invalid config key 'ollama.temperature': must be between 0.0 and 2.0, got {temp}"
        )

    # --- logging ---
    logging_cfg = _require_section(raw, "logging")
    _require_type(logging_cfg, "logging", "dir", str, allow_empty=False)
    max_bytes = _require_type(logging_cfg, "logging", "max_bytes", int)
    _require_positive(max_bytes, "logging.max_bytes")
    backup_count = _require_type(logging_cfg, "logging", "backup_count", int)
    if backup_count < 1:
        raise ConfigError(
            f"Invalid config key 'logging.backup_count': must be >= 1, got {backup_count}"
        )

    # --- timeouts ---
    timeouts = _require_section(raw, "timeouts")
    for tkey in (
        "model_seconds",
        "shell_seconds",
        "ssh_seconds",
        "stt_seconds",
        "screen_control_seconds",
    ):
        tval = _require_type(timeouts, "timeouts", tkey, (int, float))
        _require_positive(tval, f"timeouts.{tkey}")

    # --- safety ---
    safety = _require_section(raw, "safety")
    _require_type(safety, "safety", "trash_backup_dir", str, allow_empty=False)
    _require_type(safety, "safety", "pid_dir", str, allow_empty=False)
    req_tid = _require_type(safety, "safety", "require_touch_id", bool)
    if req_tid is not True:
        raise ConfigError(
            "Invalid config key 'safety.require_touch_id': Touch ID for dangerous actions "
            "cannot be disabled (must be true)."
        )

    # --- optional sections validated when present ---
    if "bots" in raw:
        bots = _require_section(raw, "bots")
        for bname, bcfg in bots.items():
            if not isinstance(bcfg, dict):
                raise ConfigError(f"Invalid config key 'bots.{bname}': expected mapping")
            for req_field in ("folder", "entry_script", "process_name"):
                _require_type(bcfg, f"bots.{bname}", req_field, str, allow_empty=False)

    if "server" in raw:
        srv = _require_section(raw, "server")
        _require_type(srv, "server", "host", str)
        port = _require_type(srv, "server", "port", int)
        _require_positive(port, "server.port")
        _require_type(srv, "server", "user", str)
        _require_type(srv, "server", "key_path", str)
        _require_type(srv, "server", "allowed_services", list)
        if "deploy_commands" in srv:
            _require_type(srv, "server", "deploy_commands", dict)

    if "messaging" in raw:
        msg = _require_section(raw, "messaging")
        _require_type(msg, "messaging", "allowed_contacts", dict)
        _require_type(msg, "messaging", "auto_send", bool)
        _require_type(msg, "messaging", "trusted_contacts", list)

    if "phone" in raw:
        phone = _require_section(raw, "phone")
        _require_type(phone, "phone", "busy_mode", bool)
        _require_type(phone, "phone", "busy_reply_message", str, allow_empty=False)
        _require_type(phone, "phone", "allowed_contacts", dict)
        _require_type(phone, "phone", "allowed_shortcuts", list)

    return raw


@dataclass
class EdithConfig:
    """Validated runtime configuration wrapper."""

    raw: dict[str, Any]
    config_path: Path
    data_dir: Path
    debug: bool = False
    dry_run_override: bool | None = None

    @property
    def agent_name(self) -> str:
        return self.raw["agent"]["name"]

    @property
    def wake_phrase(self) -> str:
        return self.raw["agent"]["wake_phrase"]

    @property
    def mode(self) -> str:
        return self.raw["agent"]["mode"]

    @property
    def dry_run(self) -> bool:
        if self.dry_run_override is not None:
            return self.dry_run_override
        return bool(self.raw["agent"]["dry_run"])

    @property
    def max_steps(self) -> int:
        return int(self.raw["agent"]["max_steps"])

    @property
    def ollama_url(self) -> str:
        return self.raw["ollama"]["base_url"].rstrip("/")

    @property
    def ollama_model(self) -> str:
        return self.raw["ollama"]["model"]

    @property
    def ollama_vision_model(self) -> str:
        return self.raw["ollama"].get("vision_model", "llama3.2-vision")

    @property
    def ollama_temperature(self) -> float:
        return float(self.raw["ollama"]["temperature"])

    @property
    def log_dir(self) -> Path:
        raw_dir = self.raw["logging"]["dir"]
        p = Path(raw_dir).expanduser()
        return p if p.is_absolute() else (self.data_dir / p).resolve()

    @property
    def log_max_bytes(self) -> int:
        return int(self.raw["logging"]["max_bytes"])

    @property
    def log_backup_count(self) -> int:
        return int(self.raw["logging"]["backup_count"])

    @property
    def trash_backup_dir(self) -> Path:
        raw_dir = self.raw["safety"]["trash_backup_dir"]
        p = Path(raw_dir).expanduser()
        return p if p.is_absolute() else (self.data_dir / p).resolve()

    @property
    def pid_dir(self) -> Path:
        raw_dir = self.raw["safety"]["pid_dir"]
        p = Path(raw_dir).expanduser()
        return p if p.is_absolute() else (self.data_dir / p).resolve()

    def timeout(self, name: str) -> float:
        return float(self.raw["timeouts"][f"{name}_seconds"])

    def save(self) -> None:
        """Persist current validated config back to disk."""
        validate_config(self.raw)
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.raw, fh, sort_keys=False)


def load_config(
    config_path: str | Path | None = None,
    *,
    debug: bool = False,
    dry_run: bool | None = None,
) -> EdithConfig:
    """Load and validate config.yaml, raising ConfigError on any issue."""
    path = Path(config_path).expanduser().resolve() if config_path else get_default_config_path()
    if not path.exists():
        raise ConfigError(
            f"Configuration file not found: {path}. "
            "Create config.yaml or pass --config /path/to/config.yaml."
        )
    try:
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML in {path}: {exc}") from exc

    validated = validate_config(raw)
    data_dir = path.parent
    return EdithConfig(
        raw=validated,
        config_path=path,
        data_dir=data_dir,
        debug=debug,
        dry_run_override=dry_run,
    )
