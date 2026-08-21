#!/usr/bin/env python3
"""Inject a minute counter as user turns while a cmux agent is working."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Install a cmux-scoped timer that submits `time has passed: k` "
            "once per contiguous working minute."
        )
    )
    subparsers = parser.add_subparsers(dest="action", required=True)
    start = subparsers.add_parser("start")
    start.add_argument("--workspace-id", default=os.environ.get("CMUX_WORKSPACE_ID"))
    start.add_argument("--surface-id", default=os.environ.get("CMUX_SURFACE_ID"))
    start.add_argument("--owner-pid", type=int, default=_environment_pid("CMUX_CODEX_PID"))
    start.add_argument("--interval-seconds", type=float, default=60.0)
    start.add_argument("--idle-grace-seconds", type=float, default=5.0)
    start.add_argument("--cmux-bin", default=_environment_cmux())

    for action in ("stop", "status"):
        command = subparsers.add_parser(action)
        command.add_argument("--surface-id", default=os.environ.get("CMUX_SURFACE_ID"))

    run = subparsers.add_parser("run", help=argparse.SUPPRESS)
    run.add_argument("--workspace-id", required=True)
    run.add_argument("--surface-id", required=True)
    run.add_argument("--owner-pid", type=int, required=True)
    run.add_argument("--interval-seconds", type=float, required=True)
    run.add_argument("--idle-grace-seconds", type=float, required=True)
    run.add_argument("--cmux-bin", required=True)
    return parser


def _environment_pid(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _environment_cmux() -> str:
    return os.environ.get("CMUX_BUNDLED_CLI_PATH") or shutil.which("cmux") or "cmux"


def _uuid(value: str | None, label: str) -> str:
    if value is None:
        raise SystemExit(f"{label} is required; run this inside the target cmux agent surface")
    try:
        return str(uuid.UUID(value)).upper()
    except ValueError as error:
        raise SystemExit(f"{label} must be a UUID, not a short cmux ref: {value}") from error


def _state_dir() -> Path:
    configured = os.environ.get("XDG_STATE_HOME")
    root = Path(configured).expanduser() if configured else Path.home() / ".local" / "state"
    return root / "cmux-contiguous-work-timers"


def _paths(surface_id: str) -> tuple[Path, Path]:
    root = _state_dir()
    key = surface_id.lower()
    return root / f"{key}.json", root / f"{key}.log"


def _read_state(path: Path) -> dict[str, object] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def _write_state(path: Path, state: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(state, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _running_state(state: dict[str, object] | None) -> bool:
    return bool(state and isinstance(state.get("pid"), int) and _pid_alive(int(state["pid"])))


def _start(args: argparse.Namespace) -> int:
    workspace_id = _uuid(args.workspace_id, "workspace id")
    surface_id = _uuid(args.surface_id, "surface id")
    if args.owner_pid is None or args.owner_pid <= 0 or not _pid_alive(args.owner_pid):
        raise SystemExit("owner pid is missing or not alive")
    if args.interval_seconds <= 0 or args.idle_grace_seconds < 0:
        raise SystemExit("interval must be positive and idle grace must be nonnegative")
    cmux_bin = str(Path(args.cmux_bin).expanduser())
    if not Path(cmux_bin).is_file() and shutil.which(cmux_bin) is None:
        raise SystemExit(f"cmux executable not found: {cmux_bin}")

    state_path, log_path = _paths(surface_id)
    existing = _read_state(state_path)
    if _running_state(existing):
        print(json.dumps(existing, sort_keys=True))
        return 0

    state_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "run",
        "--workspace-id",
        workspace_id,
        "--surface-id",
        surface_id,
        "--owner-pid",
        str(args.owner_pid),
        "--interval-seconds",
        str(args.interval_seconds),
        "--idle-grace-seconds",
        str(args.idle_grace_seconds),
        "--cmux-bin",
        cmux_bin,
    ]
    with log_path.open("ab", buffering=0) as log_file:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
            close_fds=True,
        )
    state = {
        "pid": process.pid,
        "owner_pid": args.owner_pid,
        "workspace_id": workspace_id,
        "surface_id": surface_id,
        "interval_seconds": args.interval_seconds,
        "idle_grace_seconds": args.idle_grace_seconds,
        "counter": 0,
        "active": False,
        "started_at_unix": time.time(),
        "log_path": str(log_path),
    }
    _write_state(state_path, state)
    time.sleep(0.1)
    if process.poll() is not None:
        raise SystemExit(f"timer exited during startup; inspect {log_path}")
    print(json.dumps(state, sort_keys=True))
    return 0


def _workspace_working(cmux_bin: str, workspace_id: str) -> bool:
    completed = subprocess.run(
        [cmux_bin, "workspace", "status", "--workspace", workspace_id, "--json"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=5,
        check=False,
    )
    if completed.returncode != 0:
        return False
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return False
    signals = payload.get("signals") if isinstance(payload, dict) else None
    return bool(isinstance(signals, dict) and signals.get("any_agent_running") is True)


def _submit(cmux_bin: str, workspace_id: str, surface_id: str, counter: int) -> bool:
    params = json.dumps(
        {
            "workspace_id": workspace_id,
            "surface_id": surface_id,
            "text": f"time has passed: {counter}\n",
        },
        separators=(",", ":"),
    )
    completed = subprocess.run(
        [cmux_bin, "rpc", "surface.send_text", params],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=5,
        check=False,
    )
    return completed.returncode == 0


def _run(args: argparse.Namespace) -> int:
    workspace_id = _uuid(args.workspace_id, "workspace id")
    surface_id = _uuid(args.surface_id, "surface id")
    state_path, log_path = _paths(surface_id)
    stopping = False

    def stop(_signal: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    active_since: float | None = None
    idle_since: float | None = None
    next_deadline: float | None = None
    counter = 0
    try:
        while not stopping and _pid_alive(args.owner_pid):
            now = time.monotonic()
            working = _workspace_working(args.cmux_bin, workspace_id)
            if working:
                idle_since = None
                if active_since is None:
                    active_since = now
                    next_deadline = now + args.interval_seconds
            elif active_since is not None:
                idle_since = idle_since or now
                if now - idle_since >= args.idle_grace_seconds:
                    active_since = None
                    next_deadline = None
                    counter = 0

            if active_since is not None and next_deadline is not None and now >= next_deadline:
                candidate = counter + 1
                if _submit(args.cmux_bin, workspace_id, surface_id, candidate):
                    counter = candidate
                    next_deadline += args.interval_seconds

            _write_state(
                state_path,
                {
                    "pid": os.getpid(),
                    "owner_pid": args.owner_pid,
                    "workspace_id": workspace_id,
                    "surface_id": surface_id,
                    "interval_seconds": args.interval_seconds,
                    "idle_grace_seconds": args.idle_grace_seconds,
                    "counter": counter,
                    "active": active_since is not None,
                    "started_at_unix": time.time() - (now - active_since) if active_since is not None else None,
                    "next_fire_in_seconds": max(0.0, next_deadline - now) if next_deadline is not None else None,
                    "log_path": str(log_path),
                },
            )
            time.sleep(min(1.0, args.interval_seconds))
    finally:
        current = _read_state(state_path)
        if current and current.get("pid") == os.getpid():
            state_path.unlink(missing_ok=True)
    return 0


def _stop(surface_id_value: str | None) -> int:
    surface_id = _uuid(surface_id_value, "surface id")
    state_path, _ = _paths(surface_id)
    state = _read_state(state_path)
    if not _running_state(state):
        state_path.unlink(missing_ok=True)
        print(json.dumps({"running": False, "surface_id": surface_id}, sort_keys=True))
        return 0
    pid = int(state["pid"])
    os.kill(pid, signal.SIGTERM)
    for _ in range(50):
        if not _pid_alive(pid):
            break
        time.sleep(0.1)
    print(json.dumps({"running": _pid_alive(pid), "pid": pid, "surface_id": surface_id}, sort_keys=True))
    return 0


def _status(surface_id_value: str | None) -> int:
    surface_id = _uuid(surface_id_value, "surface id")
    state_path, log_path = _paths(surface_id)
    state = _read_state(state_path) or {}
    state["running"] = _running_state(state)
    state["state_path"] = str(state_path)
    state["log_path"] = str(log_path)
    print(json.dumps(state, sort_keys=True))
    return 0


def main() -> int:
    args = _parser().parse_args()
    if args.action == "start":
        return _start(args)
    if args.action == "run":
        return _run(args)
    if args.action == "stop":
        return _stop(args.surface_id)
    return _status(args.surface_id)


if __name__ == "__main__":
    raise SystemExit(main())
