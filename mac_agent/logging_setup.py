"""Three-tier rotating logging setup for Edith.

Creates three independent rotating log files:
1. agent.log  - quiet normal operational log (INFO+)
2. debug.log  - detailed debug & full tracebacks (DEBUG+)
3. audit.log  - security audit trail: ONLY tool calls, inputs, results,
                approvals, denials, and Touch ID outcomes (JSON lines)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from mac_agent.config import EdithConfig

AGENT_LOGGER_NAME = "edith.agent"
DEBUG_LOGGER_NAME = "edith.debug"
AUDIT_LOGGER_NAME = "edith.audit"


def _reset_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


def setup_logging(config: EdithConfig) -> dict[str, logging.Logger]:
    """Configure rotating handlers for agent.log, debug.log, and audit.log."""
    log_dir = config.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    max_bytes = config.log_max_bytes
    backup_count = config.log_backup_count

    standard_fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 1. agent.log (normal operational log)
    agent_logger = logging.getLogger(AGENT_LOGGER_NAME)
    _reset_logger(agent_logger)
    agent_logger.setLevel(logging.INFO)
    agent_logger.propagate = False
    agent_handler = RotatingFileHandler(
        log_dir / "agent.log",
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    agent_handler.setLevel(logging.INFO)
    agent_handler.setFormatter(standard_fmt)
    agent_logger.addHandler(agent_handler)

    # 2. debug.log (detailed diagnostics + tracebacks)
    debug_logger = logging.getLogger(DEBUG_LOGGER_NAME)
    _reset_logger(debug_logger)
    debug_logger.setLevel(logging.DEBUG)
    debug_logger.propagate = False
    debug_handler = RotatingFileHandler(
        log_dir / "debug.log",
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    debug_handler.setLevel(logging.DEBUG)
    debug_handler.setFormatter(standard_fmt)
    debug_logger.addHandler(debug_handler)

    if config.debug:
        console = logging.StreamHandler()
        console.setLevel(logging.DEBUG)
        console.setFormatter(logging.Formatter("[DEBUG] %(message)s"))
        debug_logger.addHandler(console)

    # 3. audit.log (tool calls, approvals, denials, Touch ID results ONLY)
    audit_logger = logging.getLogger(AUDIT_LOGGER_NAME)
    _reset_logger(audit_logger)
    audit_logger.setLevel(logging.INFO)
    audit_logger.propagate = False
    audit_handler = RotatingFileHandler(
        log_dir / "audit.log",
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    audit_handler.setLevel(logging.INFO)
    audit_handler.setFormatter(logging.Formatter("%(message)s"))
    audit_logger.addHandler(audit_handler)

    return {
        "agent": agent_logger,
        "debug": debug_logger,
        "audit": audit_logger,
    }


def get_agent_logger() -> logging.Logger:
    return logging.getLogger(AGENT_LOGGER_NAME)


def get_debug_logger() -> logging.Logger:
    return logging.getLogger(DEBUG_LOGGER_NAME)


def get_audit_logger() -> logging.Logger:
    return logging.getLogger(AUDIT_LOGGER_NAME)


def log_audit_event(
    *,
    event_type: str,
    tool_name: str,
    tool_input: dict[str, Any] | None = None,
    risk_level: str = "unknown",
    approval_required: bool = False,
    approved: bool | None = None,
    touch_id_result: str | None = None,
    result_summary: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Record a structured audit event to both audit.log and agent.log."""
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event_type,
        "tool": tool_name,
        "input": tool_input or {},
        "risk": risk_level,
        "approval_required": approval_required,
        "approved": approved,
        "touch_id": touch_id_result,
        "dry_run": dry_run,
        "result": result_summary[:500],
    }
    line = json.dumps(record, ensure_ascii=False, default=str)
    get_audit_logger().info(line)
    get_agent_logger().info(
        "TOOL %s | risk=%s | approval_req=%s | approved=%s | touch_id=%s | dry_run=%s | input=%s | result=%s",
        tool_name,
        risk_level,
        approval_required,
        approved,
        touch_id_result,
        dry_run,
        json.dumps(tool_input or {}, ensure_ascii=False, default=str)[:200],
        result_summary[:200],
    )
    return record


def generate_daily_summary(log_dir: Path, date_str: str | None = None) -> str:
    """Summarize all tool calls, approvals, denials, and Touch ID checks for a given day."""
    target_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    audit_path = log_dir / "audit.log"
    if not audit_path.exists():
        return f"Daily Summary ({target_date}): No tool calls recorded."

    total = 0
    approved_count = 0
    denied_count = 0
    touch_id_passed = 0
    touch_id_failed = 0
    by_tool: dict[str, int] = {}

    with audit_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                entry = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            ts = str(entry.get("timestamp", ""))
            if not ts.startswith(target_date):
                continue
            total += 1
            tname = str(entry.get("tool", "unknown"))
            by_tool[tname] = by_tool.get(tname, 0) + 1
            if entry.get("approved") is True:
                approved_count += 1
            elif entry.get("approved") is False:
                denied_count += 1
            tid = entry.get("touch_id")
            if tid == "passed":
                touch_id_passed += 1
            elif tid in ("failed", "denied", "timeout", "blocked"):
                touch_id_failed += 1

    tool_breakdown = ", ".join(f"{k}={v}" for k, v in sorted(by_tool.items())) or "none"
    summary = (
        f"Daily Summary ({target_date}): "
        f"total_events={total}, approved={approved_count}, denied={denied_count}, "
        f"touch_id_passed={touch_id_passed}, touch_id_failed={touch_id_failed}, "
        f"tools=[{tool_breakdown}]"
    )
    get_agent_logger().info(summary)
    return summary
