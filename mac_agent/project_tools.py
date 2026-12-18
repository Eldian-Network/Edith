"""Phase 3: Telegram Bot Process Manager and Key-Based SSH Server Tools.

Safety invariants:
- Bot names and server service/deploy names MUST come from fixed allowlists in
  config.yaml (never free-form user/model text).
- Bot stop/restart ONLY ever stop processes whose PID was written by Edith into
  her own PID directory, never arbitrary system PIDs.
- bot_stop, bot_restart, server_restart_service, and server_deploy are ALL marked
  'dangerous' so they always pass the Phase 4 Touch ID SafetyGate.
- All SSH calls use key-based BatchMode=yes login with strict timeouts.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from mac_agent.config import EdithConfig
from mac_agent.logging_setup import get_agent_logger
from mac_agent.safety import SafetyGate
from mac_agent.tools import ToolRegistry, ToolSpec


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _pid_matches_bot(pid: int, expected_marker: str, *, owned_pids: set[int] | None = None) -> bool:
    """Verify the running process command line actually belongs to this bot."""
    try:
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=5,
        )
        cmdline = proc.stdout.strip()
        if proc.returncode == 0 and cmdline:
            return expected_marker in cmdline or "python" in cmdline.lower()
        # In restricted sandboxes, `ps` may be denied even for our own child PIDs.
        if owned_pids and pid in owned_pids and _pid_is_alive(pid):
            return True
        return False
    except Exception:
        if owned_pids and pid in owned_pids and _pid_is_alive(pid):
            return True
        return False


class BotProcessManager:
    """PID-file tracked process manager for local Python/Pyrogram Telegram bots."""

    def __init__(self, config: EdithConfig, safety_gate: SafetyGate | None = None) -> None:
        self.config = config
        self.safety_gate = safety_gate
        self.pid_dir = config.pid_dir
        self.pid_dir.mkdir(parents=True, exist_ok=True)
        self._log = get_agent_logger()
        self._spawned_pids: set[int] = set()

    def allowed_bots(self) -> dict[str, dict[str, Any]]:
        return dict(self.config.raw.get("bots", {}))

    def _require_allowed_bot(self, bot_name: str) -> dict[str, Any]:
        bots = self.allowed_bots()
        if bot_name not in bots:
            allowed = ", ".join(sorted(bots.keys())) or "(none configured in config.yaml)"
            raise ValueError(
                f"Bot '{bot_name}' is not in config.yaml allowed bots list. Allowed: {allowed}"
            )
        return bots[bot_name]

    def _pid_file(self, bot_name: str) -> Path:
        return self.pid_dir / f"{bot_name}.pid"

    def _read_pid(self, bot_name: str) -> int | None:
        pf = self._pid_file(bot_name)
        if not pf.exists():
            return None
        try:
            raw = pf.read_text(encoding="utf-8").strip()
            return int(raw) if raw.isdigit() else None
        except OSError:
            return None

    def _write_pid(self, bot_name: str, pid: int) -> None:
        if self.safety_gate is not None:
            self.safety_gate.record_started_pid(bot_name, pid)
        else:
            self._pid_file(bot_name).write_text(str(pid), encoding="utf-8")

    def _clear_pid(self, bot_name: str) -> None:
        if self.safety_gate is not None:
            self.safety_gate.clear_tracked_pid(bot_name)
        else:
            pf = self._pid_file(bot_name)
            if pf.exists():
                pf.unlink()

    def status(self, bot_name: str = "all") -> str:
        bots = self.allowed_bots()
        if not bots:
            return "No Telegram bots configured in config.yaml under 'bots'."
        targets = sorted(bots.keys()) if bot_name == "all" else [bot_name]
        lines = []
        for name in targets:
            cfg = self._require_allowed_bot(name)
            pid = self._read_pid(name)
            if pid is not None and _pid_is_alive(pid) and _pid_matches_bot(pid, cfg["entry_script"], owned_pids=self._spawned_pids):
                lines.append(f"- {name}: RUNNING (pid={pid}, process={cfg['process_name']})")
            else:
                if pid is not None:
                    self._clear_pid(name)
                lines.append(f"- {name}: STOPPED (process={cfg['process_name']})")
        return "\n".join(lines)

    def start(self, bot_name: str) -> str:
        cfg = self._require_allowed_bot(bot_name)
        existing_pid = self._read_pid(bot_name)
        if existing_pid is not None and _pid_is_alive(existing_pid):
            return f"Bot '{bot_name}' is already running (pid={existing_pid})."

        folder = Path(cfg["folder"]).expanduser().resolve()
        script = folder / cfg["entry_script"]
        if not script.exists():
            raise FileNotFoundError(f"Bot script not found: {script}")

        python_bin = str(Path(cfg.get("python_bin", sys.executable)).expanduser())
        log_path = Path(cfg.get("log_file", str(folder / f"{bot_name}.log"))).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)

        log_fh = log_path.open("a", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                [python_bin, str(script)],
                cwd=str(folder),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_fh.close()

        self._spawned_pids.add(proc.pid)
        self._write_pid(bot_name, proc.pid)
        self._log.info("Started bot '%s' with pid=%d", bot_name, proc.pid)
        return f"Started bot '{bot_name}' (pid={proc.pid}, log={log_path})."

    def stop(self, bot_name: str) -> str:
        cfg = self._require_allowed_bot(bot_name)
        pid = self._read_pid(bot_name)
        if pid is None:
            return (
                f"Refused/No-op: bot '{bot_name}' has no tracked PID file. "
                "Edith only stops bot processes that she started herself."
            )
        if not _pid_is_alive(pid):
            self._clear_pid(bot_name)
            return f"Bot '{bot_name}' (stale pid={pid}) was already stopped; cleaned up PID file."

        if not _pid_matches_bot(pid, cfg["entry_script"], owned_pids=self._spawned_pids):
            self._clear_pid(bot_name)
            return (
                f"Refused to stop pid={pid}: process command no longer matches '{bot_name}'. "
                "Cleared stale PID file."
            )

        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and _pid_is_alive(pid):
            time.sleep(0.1)

        if _pid_is_alive(pid):
            os.kill(pid, signal.SIGKILL)

        self._clear_pid(bot_name)
        self._log.info("Stopped bot '%s' (pid=%d).", bot_name, pid)
        return f"Stopped bot '{bot_name}' (pid={pid})."

    def restart(self, bot_name: str) -> str:
        self._require_allowed_bot(bot_name)
        stop_msg = self.stop(bot_name)
        start_msg = self.start(bot_name)
        return f"{stop_msg}\n{start_msg}"

    def logs(self, bot_name: str, lines: int = 50) -> str:
        cfg = self._require_allowed_bot(bot_name)
        folder = Path(cfg["folder"]).expanduser().resolve()
        log_path = Path(cfg.get("log_file", str(folder / f"{bot_name}.log"))).expanduser()
        if not log_path.exists():
            return f"No log file yet for bot '{bot_name}' at {log_path}."
        clamped = max(1, min(int(lines), 500))
        all_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = all_lines[-clamped:]
        return "\n".join(tail) if tail else "(log file is empty)"


SSHRunner = Callable[[list[str], float], subprocess.CompletedProcess[str]]


def _default_ssh_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


class ServerSSHManager:
    """Key-based SSH controller with strict config allowlists for services and deploys."""

    def __init__(self, config: EdithConfig, *, runner: SSHRunner | None = None) -> None:
        self.config = config
        self._runner = runner or _default_ssh_runner

    def _server_cfg(self) -> dict[str, Any]:
        srv = self.config.raw.get("server", {})
        if not srv.get("host") or not srv.get("user"):
            raise ValueError(
                "SSH server is not configured. Set server.host and server.user in config.yaml."
            )
        return srv

    def _exec_remote(self, remote_cmd: str) -> str:
        srv = self._server_cfg()
        timeout = self.config.timeout("ssh")
        key_path = str(Path(srv.get("key_path", "~/.ssh/id_ed25519")).expanduser())
        port = str(srv.get("port", 22))
        connect_timeout = max(3, int(min(timeout, 15)))

        cmd = [
            "ssh",
            "-i",
            key_path,
            "-p",
            port,
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={connect_timeout}",
            f"{srv['user']}@{srv['host']}",
            remote_cmd,
        ]
        proc = self._runner(cmd, timeout)
        out = proc.stdout.strip()
        err = proc.stderr.strip()
        if proc.returncode != 0:
            raise RuntimeError(err or out or f"SSH exited with code {proc.returncode}")
        return out or "(no output)"

    def allowed_services(self) -> list[str]:
        return list(self.config.raw.get("server", {}).get("allowed_services", []))

    def deploy_commands(self) -> dict[str, str]:
        return dict(self.config.raw.get("server", {}).get("deploy_commands", {}))

    def _require_allowed_service(self, service_name: str) -> str:
        allowed = self.allowed_services()
        if service_name not in allowed:
            allowed_str = ", ".join(allowed) or "(none configured)"
            raise ValueError(
                f"Service '{service_name}' is not in server.allowed_services. Allowed: {allowed_str}"
            )
        return service_name

    def status(self) -> str:
        services = self.allowed_services()
        checks = ["uptime", "df -h / | tail -n 1"]
        for svc in services:
            q = shlex.quote(svc)
            checks.append(f"echo \"SERVICE {svc}: $(systemctl is-active {q} 2>/dev/null || echo unknown)\"")
        return self._exec_remote(" && ".join(checks))

    def logs(self, service_name: str, lines: int = 50) -> str:
        svc = self._require_allowed_service(service_name)
        clamped = max(1, min(int(lines), 500))
        q = shlex.quote(svc)
        return self._exec_remote(f"journalctl -u {q} -n {clamped} --no-pager")

    def restart_service(self, service_name: str) -> str:
        svc = self._require_allowed_service(service_name)
        q = shlex.quote(svc)
        out = self._exec_remote(f"systemctl restart {q} && systemctl is-active {q}")
        return f"Restarted service '{svc}': {out}"

    def deploy(self, target_name: str) -> str:
        deploys = self.deploy_commands()
        if target_name not in deploys:
            allowed_str = ", ".join(sorted(deploys.keys())) or "(none configured)"
            raise ValueError(
                f"Deploy target '{target_name}' is not in server.deploy_commands. Allowed: {allowed_str}"
            )
        cmd = deploys[target_name]
        out = self._exec_remote(cmd)
        return f"Deploy '{target_name}' completed:\n{out}"


def register_project_tools(
    registry: ToolRegistry,
    config: EdithConfig,
    *,
    safety_gate: SafetyGate | None = None,
    brain: Any | None = None,
    ssh_runner: SSHRunner | None = None,
) -> tuple[BotProcessManager, ServerSSHManager]:
    """Register all Phase 3 bot and SSH server tools into the registry."""
    bots = BotProcessManager(config, safety_gate=safety_gate)
    server = ServerSSHManager(config, runner=ssh_runner)

    bot_names = sorted(bots.allowed_bots().keys())
    bot_enum_param: dict[str, Any] = {
        "type": "string",
        "description": f"Configured bot name. Allowed: {bot_names or ['(configure in config.yaml)']}",
    }
    if bot_names:
        bot_enum_param["enum"] = bot_names

    bot_status_param: dict[str, Any] = {
        "type": "string",
        "description": "Bot name from config.yaml, or 'all' for every configured bot.",
    }
    if bot_names:
        bot_status_param["enum"] = ["all", *bot_names]

    registry.register(
        ToolSpec(
            name="bot_status",
            description="Check status (running/stopped and PID) of configured Telegram Pyrogram bots.",
            parameters={"bot_name": bot_status_param},
            required=[],
            func=bots.status,
            risk_level="safe",
            preview_fn=lambda a: f"Check status of Telegram bot(s): {a.get('bot_name', 'all')}",
        )
    )
    registry.register(
        ToolSpec(
            name="bot_start",
            description="Start a configured Telegram Pyrogram bot and track its PID.",
            parameters={"bot_name": bot_enum_param},
            required=["bot_name"],
            func=bots.start,
            risk_level="safe",
            preview_fn=lambda a: f"Start Telegram bot '{a.get('bot_name')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="bot_stop",
            description="Stop a running Telegram bot started by Edith (requires Touch ID).",
            parameters={"bot_name": bot_enum_param},
            required=["bot_name"],
            func=bots.stop,
            risk_level="dangerous",
            preview_fn=lambda a: f"Stop Telegram bot '{a.get('bot_name')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="bot_restart",
            description="Restart a configured Telegram bot (requires Touch ID).",
            parameters={"bot_name": bot_enum_param},
            required=["bot_name"],
            func=bots.restart,
            risk_level="dangerous",
            preview_fn=lambda a: f"Restart Telegram bot '{a.get('bot_name')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="bot_logs",
            description="Read recent log lines for a configured Telegram bot.",
            parameters={
                "bot_name": bot_enum_param,
                "lines": {"type": "integer", "description": "Number of recent lines (default 50)."},
            },
            required=["bot_name"],
            func=bots.logs,
            risk_level="safe",
            preview_fn=lambda a: f"Read last {a.get('lines', 50)} log lines of bot '{a.get('bot_name')}'",
        )
    )

    services = server.allowed_services()
    service_param: dict[str, Any] = {
        "type": "string",
        "description": f"Allowed server service name. Allowed: {services or ['(configure in config.yaml)']}",
    }
    if services:
        service_param["enum"] = services

    deploy_targets = sorted(server.deploy_commands().keys())
    deploy_param: dict[str, Any] = {
        "type": "string",
        "description": f"Allowed server deploy target. Allowed: {deploy_targets or ['(configure in config.yaml)']}",
    }
    if deploy_targets:
        deploy_param["enum"] = deploy_targets

    registry.register(
        ToolSpec(
            name="server_status",
            description="Check SSH server uptime, disk usage, and allowed service states.",
            parameters={},
            required=[],
            func=server.status,
            risk_level="safe",
            preview_fn=lambda _: "Check SSH server uptime, disk, and service status",
        )
    )
    registry.register(
        ToolSpec(
            name="server_logs",
            description="Read recent systemd journal logs for an allowed server service via SSH.",
            parameters={
                "service_name": service_param,
                "lines": {"type": "integer", "description": "Number of recent lines (default 50)."},
            },
            required=["service_name"],
            func=server.logs,
            risk_level="safe",
            preview_fn=lambda a: f"Read server logs for service '{a.get('service_name')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="server_restart_service",
            description="Restart an allowed server service via SSH (requires Touch ID).",
            parameters={"service_name": service_param},
            required=["service_name"],
            func=server.restart_service,
            risk_level="dangerous",
            preview_fn=lambda a: f"Restart remote server service '{a.get('service_name')}' via SSH",
        )
    )
    registry.register(
        ToolSpec(
            name="server_deploy",
            description="Run a configured deploy command on the server via SSH (requires Touch ID).",
            parameters={"target_name": deploy_param},
            required=["target_name"],
            func=server.deploy,
            risk_level="dangerous",
            preview_fn=lambda a: f"Deploy target '{a.get('target_name')}' on remote server via SSH",
        )
    )

    return bots, server
