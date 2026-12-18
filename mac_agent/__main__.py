"""CLI entry point for Edith (`python -m mac_agent`)."""

from __future__ import annotations

import argparse
import sys

from mac_agent.brain import Brain, run_terminal_chat
from mac_agent.config import ConfigError, load_config
from mac_agent.doctor import print_doctor_report
from mac_agent.logging_setup import generate_daily_summary, setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mac_agent",
        description="Edith: Local Mac AI Agent (free, local, Touch ID protected).",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="chat",
        choices=["chat", "brain", "doctor", "summary", "voice", "menubar", "setup"],
        help="Command to run (default: chat).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print model prompts, tool calls, and results to the terminal.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what each tool would do without executing side effects.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        return print_doctor_report(args.config)

    try:
        config = load_config(
            args.config,
            debug=args.debug,
            dry_run=True if args.dry_run else None,
        )
    except ConfigError as exc:
        print(f"[CONFIG ERROR] Refusing to start Edith: {exc}", file=sys.stderr)
        return 2

    setup_logging(config)

    if args.command == "summary":
        print(generate_daily_summary(config.log_dir))
        return 0

    if args.command == "brain":
        brain = Brain(config)
        run_terminal_chat(brain)
        return 0

    if args.command == "chat":
        try:
            from mac_agent.agent import run_agent_cli  # type: ignore

            run_agent_cli(config)
            return 0
        except ImportError:
            # Phase 1 fallback before agent.py is built
            brain = Brain(config)
            run_terminal_chat(brain)
            return 0

    if args.command == "voice":
        try:
            from mac_agent.voice import run_voice_cli  # type: ignore

            run_voice_cli(config)
            return 0
        except ImportError as exc:
            print(f"[ERROR] Voice module not available yet: {exc}", file=sys.stderr)
            return 1

    if args.command == "menubar":
        try:
            from mac_agent.menubar import run_menubar_app  # type: ignore

            run_menubar_app(config)
            return 0
        except ImportError as exc:
            print(f"[ERROR] Menu bar module not available yet: {exc}", file=sys.stderr)
            return 1

    if args.command == "setup":
        try:
            from mac_agent.setup_wizard import run_first_launch_setup  # type: ignore

            run_first_launch_setup(config)
            return 0
        except ImportError as exc:
            print(f"[ERROR] Setup wizard not available yet: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
