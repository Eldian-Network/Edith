#!/usr/bin/env python3
"""Regression runner: executes all phase test suites in build order.

Stops immediately and exits non-zero if any earlier or current phase test fails.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BUILD_ORDER_TESTS = [
    "tests/test_phase1.py",
    "tests/test_phase2.py",
    "tests/test_phase4.py",
    "tests/test_phase3.py",
    "tests/test_phase5.py",
    "tests/test_phase6.py",
    "tests/test_phase8.py",
    "tests/test_phase7.py",
    "tests/test_phase9.py",
    "tests/test_phase10.py",
    "tests/test_phase11.py",
    "tests/test_workspace_tools.py",
    "tests/test_memory_notes.py",
    "tests/test_screen_control.py",
]


def main() -> int:
    root = Path(__file__).resolve().parent
    existing = [t for t in BUILD_ORDER_TESTS if (root / t).exists()]
    if not existing:
        print("No phase tests found.")
        return 1

    print(f"=== Running Edith Regression Suite ({len(existing)} phase test files) ===")
    cmd = [sys.executable, "-m", "pytest", "-v", *existing]
    result = subprocess.run(cmd, cwd=str(root))
    if result.returncode == 0:
        print("=== ALL REGRESSION TESTS PASSED ===")
    else:
        print("=== REGRESSION SUITE FAILED ===")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
