"""Remote execution whose terminal state requires controller-side receipt.

A node may be reinitialized without warning immediately after a workload is
reported complete. Consequently the remote producer is not allowed to report
completion first. It publishes an artifact manifest and remains alive in
``awaiting_retention`` until the controller has verified the same repository-
relative artifacts on the MacBook and acknowledges that manifest digest.

Machine identity and transport remain separate: a logical island may be
reached through several addresses, but an address is used only when it answers
with the expected machine identity.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import NamedTuple, Sequence, TypeAlias


_IDENTITY_PATH = "/etc/machine-id"
_JOB_ROOT = "runs/remote_experiments"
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


class RemoteJob(NamedTuple):
    """One immutable remote workload and its literal retained output roots."""

    island: str
    name: str
    remote_root: str
    retained_roots: tuple[str, ...]
    invocation_sha256: str
    source_revision: str
    lease_timeout_seconds: float

    @property
    def directory(self) -> str:
        return f"{_JOB_ROOT}/{self.name}"

    @property
    def log_path(self) -> str:
        return f"{self.directory}/workload.log"

    @property
    def manifest_path(self) -> str:
        return f"{self.directory}/artifact_manifest.json"


class RemoteRepositoryState(NamedTuple):
    revision: str
    status: str


def local_repository_state(repository: str | Path) -> RemoteRepositoryState:
    """Read the exact committed revision and nonignored worktree state once."""

    root = Path(repository)
    revision = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ("git", "status", "--porcelain", "--untracked-files=normal"),
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return RemoteRepositoryState(revision, status)


class RunningJob(NamedTuple):
    pid: int


class AwaitingRetentionJob(NamedTuple):
    manifest_sha256: str


class ExitedJob(NamedTuple):
    returncode: int


class LostJob(NamedTuple):
    pass


class AbsentJob(NamedTuple):
    pass


class UnknownJob(NamedTuple):
    detail: str


RemoteJobState: TypeAlias = (
    RunningJob
    | AwaitingRetentionJob
    | ExitedJob
    | LostJob
    | AbsentJob
    | UnknownJob
)


def _ssh(transport: str, script: str) -> subprocess.CompletedProcess[str]:
    command = (*_SSH_BASE, transport, script)
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=12,
        )
    except subprocess.TimeoutExpired as error:
        match error.stdout:
            case bytes() as stdout:
                stdout_text = stdout.decode()
            case str() as stdout:
                stdout_text = stdout
            case _:
                stdout_text = ""
        match error.stderr:
            case bytes() as stderr:
                stderr_text = stderr.decode()
            case str() as stderr:
                stderr_text = stderr
            case _:
                stderr_text = "remote command timed out"
        return subprocess.CompletedProcess(
            command,
            124,
            stdout_text,
            stderr_text,
        )


def machine_identity(transport: str) -> str | None:
    """Report who answered, or None when the transport did not answer."""

    completed = _ssh(transport, f"cat {_IDENTITY_PATH}")
    match completed.returncode:
        case 0:
            identity = completed.stdout.strip()
            return identity or None
        case _:
            return None


def resolve_transport(
    transports: Sequence[str],
    *,
    expected_identity: str | None,
    island: str,
) -> str:
    """Return the first address that answers as the expected machine."""

    mismatched: list[tuple[str, str]] = []
    for transport in transports:
        match machine_identity(transport):
            case None:
                pass
            case identity:
                match expected_identity:
                    case None:
                        return transport
                    case expected:
                        match identity == expected:
                            case True:
                                return transport
                            case False:
                                mismatched.append((transport, identity))
    raise IslandUnreachable(
        f"island {island}: no transport answered as {expected_identity}; "
        f"reachable but mismatched: {mismatched or 'none'}"
    )


def _producer_launch_command(
    job: RemoteJob,
    command: Sequence[str],
) -> tuple[str, ...]:
    retained_arguments = tuple(
        argument
        for root in job.retained_roots
        for argument in ("--retained-root", root)
    )
    return (
        "uv",
        "run",
        "--frozen",
        "python",
        "tools/remote_experiment.py",
        "produce",
        "--job-directory",
        job.directory,
        "--invocation-sha256",
        job.invocation_sha256,
        "--source-revision",
        job.source_revision,
        "--lease-timeout-seconds",
        str(job.lease_timeout_seconds),
        *retained_arguments,
        "--",
        *command,
    )


def _launch_script(
    job: RemoteJob,
    command: Sequence[str],
) -> str:
    """Start the receipt-blocked producer under its own session leader."""

    directory = shlex.quote(job.directory)
    log_path = shlex.quote(job.log_path)
    launch_claim = shlex.quote(f"{job.directory}/launch.claim")
    retained_directories = " ".join(
        shlex.quote(root) for root in job.retained_roots
    )
    producer = shlex.join(_producer_launch_command(job, command))
    stale_state = shlex.join(
        (
            f"{job.directory}/exit",
            f"{job.directory}/producer_exit",
            f"{job.directory}/awaiting_retention",
            f"{job.directory}/retention_ack",
            f"{job.directory}/retention_lease",
            f"{job.directory}/retention_contract.json",
            f"{job.directory}/artifact_manifest.json",
            f"{job.directory}/pid",
        )
    )
    return (
        f"cd {shlex.quote(job.remote_root)} && "
        f"mkdir -p {directory} {retained_directories} && "
        f"mkdir {launch_claim} && "
        f"rm -f {stale_state} && "
        "{ "
        f"setsid nohup {producer} > {log_path} 2>&1 < /dev/null & "
        f"echo $! > {directory}/pid; "
        "}"
    )


def start_detached(
    transport: str,
    job: RemoteJob,
    command: Sequence[str],
) -> None:
    """Start work that cannot terminate before its retention acknowledgement."""

    completed = _ssh(
        transport,
        _launch_script(job, command),
    )
    match completed.returncode:
        case 0:
            pass
        case _:
            raise RuntimeError(
                f"island {job.island}: could not start {job.name}: "
                f"{completed.stderr.strip()}"
            )


def job_state(transport: str, job: RemoteJob) -> RemoteJobState:
    """Observe running, awaiting-retention, exited, lost, or absent work."""

    directory = shlex.quote(f"{job.remote_root}/{job.directory}")
    completed = _ssh(
        transport,
        f"code=$(cat {directory}/exit 2>/dev/null); "
        f"digest=$(cat {directory}/awaiting_retention 2>/dev/null); "
        f"pid=$(cat {directory}/pid 2>/dev/null); "
        f"claim=$(test -d {directory}/launch.claim && echo claimed); "
        f'alive=$(test -n "$pid" && kill -0 "$pid" 2>/dev/null && echo alive); '
        f'case "$code" in ?*) echo "exited $code" ;; *) '
        f'case "$digest:$alive" in ?*:alive) '
        f'echo "awaiting_retention $digest" ;; ?*:*) echo "lost" ;; *) '
        f'case "$pid:$alive:$claim" in ?*:alive:*) '
        f'echo "running $pid" ;; ?*:*:*|*:*:claimed) echo "lost" ;; *) '
        f'echo "absent" ;; esac ;; esac ;; esac',
    )
    match completed.returncode:
        case 0:
            pass
        case _:
            return UnknownJob(completed.stderr.strip())
    match completed.stdout.split():
        case ("exited", returncode):
            return ExitedJob(int(returncode))
        case ("awaiting_retention", digest):
            return AwaitingRetentionJob(digest)
        case ("running", pid):
            return RunningJob(int(pid))
        case ("lost",):
            return LostJob()
        case ("absent",):
            return AbsentJob()
        case response:
            return UnknownJob(" ".join(response))


def acknowledge_retention(
    transport: str,
    job: RemoteJob,
    manifest_sha256: str,
) -> None:
    """Acknowledge only the manifest digest verified by the controller."""

    directory = shlex.quote(f"{job.remote_root}/{job.directory}")
    digest = shlex.quote(manifest_sha256)
    completed = _ssh(
        transport,
        f"printf '%s\\n' {digest} > {directory}/.retention_ack.pending && "
        f"mv {directory}/.retention_ack.pending "
        f"{directory}/retention_ack",
    )
    match completed.returncode:
        case 0:
            pass
        case _:
            raise RuntimeError(
                f"island {job.island}: retention acknowledgement failed: "
                f"{completed.stderr.strip()}"
            )


def renew_retention_lease(
    transport: str,
    job: RemoteJob,
) -> None:
    """Permit remote accelerator work only after a successful Mac receipt pass."""

    directory = shlex.quote(f"{job.remote_root}/{job.directory}")
    digest = shlex.quote(job.invocation_sha256)
    completed = _ssh(
        transport,
        f"printf '%s\\n' {digest} > {directory}/.retention_lease.pending && "
        f"mv {directory}/.retention_lease.pending "
        f"{directory}/retention_lease",
    )
    match completed.returncode:
        case 0:
            pass
        case _:
            raise RuntimeError(
                f"island {job.island}: retention lease renewal failed: "
                f"{completed.stderr.strip()}"
            )


def remote_repository_state(
    transport: str,
    remote_root: str,
) -> RemoteRepositoryState:
    """Return the committed revision and literal non-ignored worktree status."""

    root = shlex.quote(remote_root)
    completed = _ssh(
        transport,
        f"cd {root} && git rev-parse HEAD && "
        "git status --porcelain --untracked-files=normal",
    )
    match completed.returncode:
        case 0:
            pass
        case _:
            raise RuntimeError(
                "could not inspect remote repository state: "
                f"{completed.stderr.strip()}"
            )
    match completed.stdout.splitlines():
        case (revision, *status_lines):
            return RemoteRepositoryState(
                revision,
                "\n".join(status_lines),
            )
        case response:
            raise RuntimeError(
                f"remote repository state was malformed: {response!r}"
            )


def remote_retained_files(
    transport: str,
    remote_root: str,
    retained_roots: Sequence[str],
) -> tuple[str, ...]:
    """Return ordinary files already occupying declared output roots."""

    scans = " ".join(
        f"find {shlex.quote(root)} -type f ! -path '*/.*' -print "
        "2>/dev/null || :;"
        for root in retained_roots
    )
    completed = _ssh(
        transport,
        f"cd {shlex.quote(remote_root)} && {{ {scans} }}",
    )
    match completed.returncode:
        case 0:
            return tuple(completed.stdout.splitlines())
        case _:
            raise RuntimeError(
                "could not inspect remote retained roots: "
                f"{completed.stderr.strip()}"
            )


__all__ = [
    "AbsentJob",
    "AwaitingRetentionJob",
    "ExitedJob",
    "LostJob",
    "RemoteJob",
    "RemoteRepositoryState",
    "RunningJob",
    "UnknownJob",
    "acknowledge_retention",
    "job_state",
    "local_repository_state",
    "resolve_transport",
    "remote_repository_state",
    "remote_retained_files",
    "renew_retention_lease",
    "start_detached",
]
