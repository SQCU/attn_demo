"""Transport-independent remote execution addressed by machine identity.

A training island is a MACHINE, not an address.  The same machine is
reachable through several transports (LAN address, tailnet address, a
hostname alias) and which one works changes while a run is in flight.  A
session therefore resolves a logical island to whichever transport answers
right now, and only trusts that transport once the machine identity it
reports matches the identity the deployment expects.

Execution is detached from the connection that starts it.  Remote work runs
under its own session leader, writes its own log, and records its own exit
status in a job directory on the machine.  Losing, changing, or deliberately
closing the control connection therefore cannot disturb training or
evaluation; reconnecting by any transport re-attaches to the same job.

Artifact retention is a separate, best-effort plane.  A slow or absent data
connection delays evidence collection and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
import shlex
import subprocess
from typing import Any, Optional, Sequence


_IDENTITY_PATH = "/etc/machine-id"
_JOB_ROOT = ".remote_jobs"
_PROBE_TIMEOUT_SECONDS = 6
_SSH_BASE = (
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    f"ConnectTimeout={_PROBE_TIMEOUT_SECONDS}",
)


class IslandUnreachable(RuntimeError):
    """No candidate transport answered as the expected machine."""


@dataclass(frozen=True, slots=True)
class RemoteJob:
    """A detached unit of remote work, addressable across reconnections."""

    island: str
    name: str
    remote_root: str

    @property
    def directory(self) -> str:
        return f"{_JOB_ROOT}/{self.name}"

    @property
    def log_path(self) -> str:
        return f"{self.directory}/log"


def _ssh(transport: str, script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        (*_SSH_BASE, transport, script),
        capture_output=True,
        text=True,
    )


def machine_identity(transport: str) -> Optional[str]:
    """Report who answered, or None when the transport did not answer."""

    completed = _ssh(transport, f"cat {_IDENTITY_PATH}")
    if completed.returncode != 0:
        return None
    identity = completed.stdout.strip()
    return identity or None


def resolve_transport(
    transports: Sequence[str],
    *,
    expected_identity: Optional[str],
    island: str,
) -> str:
    """Return the first transport that answers as the expected machine.

    An address that answers as the WRONG machine is skipped rather than
    used, so a recycled or reassigned address can never silently receive
    another island's work.
    """

    mismatched: list[tuple[str, str]] = []
    for transport in transports:
        identity = machine_identity(transport)
        if identity is None:
            continue
        if expected_identity is None or identity == expected_identity:
            return transport
        mismatched.append((transport, identity))
    raise IslandUnreachable(
        f"island {island}: no transport answered as {expected_identity}; "
        f"reachable but mismatched: {mismatched or 'none'}"
    )


def _launch_script(job: RemoteJob, command: Sequence[str]) -> str:
    """Build a script that survives the connection which starts it."""

    directory = shlex.quote(job.directory)
    invocation = shlex.join(command)
    inner = shlex.quote(
        f"{invocation}; echo $? > {job.directory}/exit"
    )
    return (
        f"cd {shlex.quote(job.remote_root)} && "
        f"mkdir -p {directory} && "
        f"rm -f {directory}/exit && "
        "{ "
        f"setsid nohup sh -c {inner} > {directory}/log 2>&1 < /dev/null & "
        f"echo $! > {directory}/pid; "
        "}"
    )


def start_detached(
    transport: str,
    job: RemoteJob,
    command: Sequence[str],
) -> None:
    """Start remote work that outlives this control connection."""

    completed = _ssh(transport, _launch_script(job, command))
    if completed.returncode != 0:
        raise RuntimeError(
            f"island {job.island}: could not start {job.name}: "
            f"{completed.stderr.strip()}"
        )


def job_state(transport: str, job: RemoteJob) -> dict[str, Any]:
    """Observe a detached job without disturbing it.

    Returns ``running`` while the session leader is alive, ``exited`` with a
    return code once it has finished, and ``unknown`` when the control
    connection could not observe the machine at all — which is a statement
    about the connection, never about the job.
    """

    directory = shlex.quote(f"{job.remote_root}/{job.directory}")
    completed = _ssh(
        transport,
        f"pid=$(cat {directory}/pid 2>/dev/null); "
        f"code=$(cat {directory}/exit 2>/dev/null); "
        f'if [ -n "$code" ]; then echo "exited $code"; '
        f'elif [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "running $pid"; '
        f'else echo "absent"; fi',
    )
    if completed.returncode != 0:
        return {"state": "unknown", "detail": completed.stderr.strip()}
    parts = completed.stdout.split()
    if not parts:
        return {"state": "unknown", "detail": "empty status"}
    if parts[0] == "exited":
        return {"state": "exited", "returncode": int(parts[1])}
    if parts[0] == "running":
        return {"state": "running", "pid": int(parts[1])}
    return {"state": "absent"}


def attach_or_start(
    transport: str,
    job: RemoteJob,
    command: Sequence[str],
) -> str:
    """Re-attach to work already in flight, or start it once.

    This is what makes a reconnection by a different transport, or after an
    interruption, continue the same run instead of duplicating it.
    """

    state = job_state(transport, job)
    if state["state"] == "running":
        return "attached"
    if state["state"] == "exited":
        return "completed"
    start_detached(transport, job, command)
    return "started"


__all__ = [
    "IslandUnreachable",
    "RemoteJob",
    "attach_or_start",
    "job_state",
    "machine_identity",
    "resolve_transport",
    "start_detached",
]
