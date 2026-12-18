"""Diagnostic command: `python -m mac_agent doctor`.

Checks every prerequisite and prints a clear PASS or FAIL line for each:
1. Python version (>= 3.11)
2. Installed packages
3. Config file valid
4. Ollama running locally
5. Configured Ollama model pulled
6. Microphone access
7. Accessibility permission (macOS)
8. Screen Recording permission (macOS)
9. Touch ID availability (macOS LocalAuthentication)
10. SSH connectivity to configured server
"""

from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from mac_agent.brain import Brain
from mac_agent.config import ConfigError, EdithConfig, load_config


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    optional: bool = False

    def format_line(self) -> str:
        status = "PASS" if self.passed else ("WARN" if self.optional else "FAIL")
        return f"[{status}] {self.name}: {self.detail}"


def check_python_version() -> CheckResult:
    v = sys.version_info
    ok = (v.major, v.minor) >= (3, 11)
    return CheckResult(
        name="Python version",
        passed=ok,
        detail=f"{v.major}.{v.minor}.{v.micro} (requires >= 3.11)",
    )


def check_installed_packages() -> CheckResult:
    required = ["yaml", "requests", "pytest"]
    optional = ["LocalAuthentication", "rumps", "pynput", "faster_whisper", "openwakeword", "resemblyzer", "pedalboard"]
    missing_req = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    installed_opt = [pkg for pkg in optional if importlib.util.find_spec(pkg) is not None]
    if missing_req:
        return CheckResult(
            name="Installed packages",
            passed=False,
            detail=f"Missing required packages: {', '.join(missing_req)}",
        )
    return CheckResult(
        name="Installed packages",
        passed=True,
        detail=f"Core OK; optional present: {', '.join(installed_opt) or 'none yet'}",
    )


def check_config(config_path: str | Path | None = None) -> tuple[CheckResult, EdithConfig | None]:
    try:
        cfg = load_config(config_path)
        return (
            CheckResult(
                name="Config file valid",
                passed=True,
                detail=f"{cfg.config_path} (mode={cfg.mode}, model={cfg.ollama_model})",
            ),
            cfg,
        )
    except ConfigError as exc:
        return CheckResult(name="Config file valid", passed=False, detail=str(exc)), None


def check_ollama_running(cfg: EdithConfig | None) -> CheckResult:
    if cfg is None:
        return CheckResult(name="Ollama running", passed=False, detail="Skipped (config invalid)")
    brain = Brain(cfg)
    running = brain.is_ollama_running()
    if running:
        return CheckResult(
            name="Ollama running",
            passed=True,
            detail=f"Reachable at {cfg.ollama_url}",
        )
    return CheckResult(
        name="Ollama running",
        passed=False,
        detail=f"Not reachable at {cfg.ollama_url}. Run `ollama serve`.",
    )


def check_model_pulled(cfg: EdithConfig | None) -> CheckResult:
    if cfg is None:
        return CheckResult(name="Model pulled", passed=False, detail="Skipped (config invalid)")
    brain = Brain(cfg)
    if not brain.is_ollama_running():
        return CheckResult(name="Model pulled", passed=False, detail="Ollama is not running")
    if brain.is_model_available():
        return CheckResult(
            name="Model pulled",
            passed=True,
            detail=f"{cfg.ollama_model} is available locally",
        )
    return CheckResult(
        name="Model pulled",
        passed=False,
        detail=f"{cfg.ollama_model} not found. Run `ollama pull {cfg.ollama_model}`.",
    )


def check_microphone() -> CheckResult:
    if platform.system() != "Darwin":
        return CheckResult(name="Microphone access", passed=False, detail="macOS only", optional=True)
    try:
        import AVFoundation  # type: ignore

        status = AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(
            AVFoundation.AVMediaTypeAudio
        )
        # 3 = Authorized, 0 = NotDetermined, 1 = Restricted, 2 = Denied
        if status == 3:
            return CheckResult(name="Microphone access", passed=True, detail="Authorized")
        status_map = {0: "Not yet requested", 1: "Restricted", 2: "Denied"}
        return CheckResult(
            name="Microphone access",
            passed=False,
            detail=f"{status_map.get(status, f'status={status}')} (System Settings > Privacy & Security > Microphone)",
        )
    except ImportError:
        # Fallback: check if system_profiler sees an audio input device
        try:
            out = subprocess.check_output(
                ["system_profiler", "SPAudioDataType"],
                timeout=5,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            has_in = "Input Channels" in out or "Microphone" in out
            return CheckResult(
                name="Microphone access",
                passed=has_in,
                detail="Audio input hardware detected (install pyobjc-framework-AVFoundation for TCC check)"
                if has_in
                else "No audio input detected",
            )
        except Exception as exc:
            return CheckResult(name="Microphone access", passed=False, detail=str(exc))


def check_accessibility() -> CheckResult:
    if platform.system() != "Darwin":
        return CheckResult(name="Accessibility permission", passed=False, detail="macOS only", optional=True)
    try:
        import ApplicationServices  # type: ignore

        trusted = bool(ApplicationServices.AXIsProcessTrusted())
        return CheckResult(
            name="Accessibility permission",
            passed=trusted,
            detail="Granted"
            if trusted
            else "Not granted (System Settings > Privacy & Security > Accessibility)",
        )
    except ImportError:
        return CheckResult(
            name="Accessibility permission",
            passed=False,
            detail="pyobjc-framework-ApplicationServices not installed",
        )


def check_screen_recording() -> CheckResult:
    if platform.system() != "Darwin":
        return CheckResult(name="Screen Recording permission", passed=False, detail="macOS only", optional=True)
    try:
        import Quartz  # type: ignore

        if hasattr(Quartz, "CGPreflightScreenCaptureAccess"):
            granted = bool(Quartz.CGPreflightScreenCaptureAccess())
            return CheckResult(
                name="Screen Recording permission",
                passed=granted,
                detail="Granted"
                if granted
                else "Not granted (System Settings > Privacy & Security > Screen Recording)",
            )
        return CheckResult(
            name="Screen Recording permission",
            passed=False,
            detail="CGPreflightScreenCaptureAccess unavailable on this macOS version",
        )
    except ImportError:
        return CheckResult(
            name="Screen Recording permission",
            passed=False,
            detail="pyobjc-framework-Quartz not installed",
        )


def check_touch_id() -> CheckResult:
    if platform.system() != "Darwin":
        return CheckResult(name="Touch ID availability", passed=False, detail="macOS only")
    try:
        import LocalAuthentication  # type: ignore

        ctx = LocalAuthentication.LAContext.alloc().init()
        policy = LocalAuthentication.LAPolicyDeviceOwnerAuthentication
        can_eval, err = ctx.canEvaluatePolicy_error_(policy, None)
        if can_eval:
            bio_policy = LocalAuthentication.LAPolicyDeviceOwnerAuthenticationWithBiometrics
            bio_ok, _ = ctx.canEvaluatePolicy_error_(bio_policy, None)
            detail = (
                "Touch ID + device password available"
                if bio_ok
                else "Device password fallback available (Touch ID not enrolled/present)"
            )
            return CheckResult(name="Touch ID availability", passed=True, detail=detail)
        return CheckResult(
            name="Touch ID availability",
            passed=False,
            detail=f"LocalAuthentication unavailable: {err}",
        )
    except ImportError:
        return CheckResult(
            name="Touch ID availability",
            passed=False,
            detail="pyobjc-framework-LocalAuthentication not installed",
        )


def check_ssh(cfg: EdithConfig | None) -> CheckResult:
    if cfg is None:
        return CheckResult(name="SSH to server", passed=False, detail="Skipped (config invalid)")
    srv = cfg.raw.get("server", {})
    host = srv.get("host", "").strip()
    user = srv.get("user", "").strip()
    if not host or not user:
        return CheckResult(
            name="SSH to server",
            passed=False,
            detail="Not configured yet (set server.host and server.user in config.yaml)",
            optional=True,
        )
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        return CheckResult(name="SSH to server", passed=False, detail="`ssh` binary not found")
    key_path = str(Path(srv.get("key_path", "~/.ssh/id_ed25519")).expanduser())
    port = str(srv.get("port", 22))
    timeout = int(min(cfg.timeout("ssh"), 10))
    cmd = [
        ssh_bin,
        "-i",
        key_path,
        "-p",
        port,
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={timeout}",
        f"{user}@{host}",
        "echo ok",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 2)
        if proc.returncode == 0 and "ok" in proc.stdout:
            return CheckResult(name="SSH to server", passed=True, detail=f"Connected to {user}@{host}:{port}")
        err = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        return CheckResult(name="SSH to server", passed=False, detail=err)
    except subprocess.TimeoutExpired:
        return CheckResult(name="SSH to server", passed=False, detail=f"Timed out after {timeout}s")
    except Exception as exc:
        return CheckResult(name="SSH to server", passed=False, detail=str(exc))


def run_doctor(config_path: str | Path | None = None) -> list[CheckResult]:
    """Run all diagnostic checks and return their structured results."""
    cfg_check, cfg = check_config(config_path)
    results = [
        check_python_version(),
        check_installed_packages(),
        cfg_check,
        check_ollama_running(cfg),
        check_model_pulled(cfg),
        check_microphone(),
        check_accessibility(),
        check_screen_recording(),
        check_touch_id(),
        check_ssh(cfg),
    ]
    return results


def print_doctor_report(config_path: str | Path | None = None) -> int:
    """Print doctor report and return 0 if all non-optional checks pass else 1."""
    results = run_doctor(config_path)
    print("=== Edith System Doctor ===")
    for res in results:
        print(res.format_line())
    failed = [r for r in results if not r.passed and not r.optional]
    print(f"\nSummary: {len(results) - len(failed)}/{len(results)} passed ({len(failed)} failed).")
    return 0 if not failed else 1
