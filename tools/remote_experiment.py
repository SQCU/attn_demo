"""Detached remote execution and task-basis experiment artifact receipt.

The producer publishes its artifact manifest and terminal return code without
depending on controller or transport liveness. The controller mirrors and
verifies repository-relative artifacts while the workload runs and after it
exits.

Machine identity and transport remain separate: a logical island may be
reached through several addresses, but an address is used only when it answers
with the expected machine identity.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import NamedTuple, TYPE_CHECKING, TypeAlias


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    from codec.experiment import LoadedConfiguration
    from codec.experiment import TaskBasisCheckpointPolicy


_IDENTITY_PATH = "/etc/machine-id"
_JOB_ROOT = "runs/remote_experiments"
_PROBE_TIMEOUT_SECONDS = 6
PROJECT_PYTHON = ".venv/bin/python"
MANIFEST_SCHEMA = "attn-demo.remote-artifact-manifest/v1"
RECEIPT_SCHEMA = "attn-demo.local-artifact-receipt/v1"
_WORKLOAD_TOOL = "tools/run_sit_task_basis_training.py"


class IslandUnreachable(RuntimeError):
    """No candidate transport answered as the expected machine."""


class RemoteStateTransportError(RuntimeError):
    """A remote job-state observation failed in transport."""


class ArtifactTransportError(RuntimeError):
    """A remote artifact copy failed and may be retried."""


class RemoteJob(NamedTuple):
    """One immutable remote workload and its literal retained output roots."""

    island: str
    name: str
    remote_root: str
    retained_roots: tuple[str, ...]
    invocation_sha256: str
    source_revision: str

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


class RunningJob(NamedTuple):
    pid: int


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
    | ExitedJob
    | LostJob
    | AbsentJob
    | UnknownJob
)


class ExperimentPaths(NamedTuple):
    name: str
    configuration: LoadedConfiguration
    training_policy: TaskBasisCheckpointPolicy
    checkpoint_directory: Path
    telemetry: Path
    presentation_directory: Path
    retained_roots: tuple[Path, ...]


class ArtifactDigest(NamedTuple):
    path: str
    size: int
    sha256: str


def ssh_command(
    transport: str,
    *,
    connect_timeout: int = _PROBE_TIMEOUT_SECONDS,
    server_alive_interval: int | None = None,
    server_alive_count_max: int | None = None,
    control_path_none: bool = True,
) -> tuple[str, ...]:
    """Build the shared non-interactive SSH command prefix."""

    options = ["ssh", "-o", "BatchMode=yes"]
    if control_path_none:
        options.extend(("-o", "ControlPath=none"))
    options.extend(("-o", f"ConnectTimeout={connect_timeout}"))
    if server_alive_interval is not None:
        options.extend(("-o", f"ServerAliveInterval={server_alive_interval}"))
    if server_alive_count_max is not None:
        options.extend(("-o", f"ServerAliveCountMax={server_alive_count_max}"))
    options.append(transport)
    return tuple(options)


def ssh_rsh_option(
    *,
    connect_timeout: int = _PROBE_TIMEOUT_SECONDS,
    control_path_none: bool = True,
) -> str:
    """Format the shared rsync ``--rsh`` option using ``ssh_command``."""

    prefix = ssh_command(
        "",
        connect_timeout=connect_timeout,
        control_path_none=control_path_none,
    )[:-1]
    return f"--rsh={shlex.join(prefix)}"


def run_checked(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run one subprocess command and raise with captured output on failure."""

    completed = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=capture,
    )
    if completed.returncode != 0:
        detail = (
            f"\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
            if capture
            else ""
        )
        raise RuntimeError(
            f"Command failed (rc={completed.returncode}): {' '.join(command)}{detail}"
        )
    return completed


def local_repository_state(repository: str | Path) -> RemoteRepositoryState:
    """Read the exact committed revision and nonignored worktree state once."""

    root = Path(repository)
    revision = run_checked(
        ("git", "rev-parse", "HEAD"),
        cwd=root,
        capture=True,
    ).stdout.strip()
    status = run_checked(
        ("git", "status", "--porcelain", "--untracked-files=normal"),
        cwd=root,
        capture=True,
    ).stdout.strip()
    return RemoteRepositoryState(revision, status)


def verify_clean_git_worktree(
    repository: str | Path,
    *,
    context: str = "remote execution",
) -> str:
    """Verify the git worktree has no uncommitted changes and return HEAD."""

    state = local_repository_state(repository)
    if state.status:
        raise RuntimeError(
            f"Refusing {context} with dirty git worktree "
            "(AGENTS.md: COMMIT EVERYTHING before executing repository source).\n"
            f"Dirty entries:\n{state.status}"
        )
    return state.revision


def _ssh(transport: str, script: str) -> subprocess.CompletedProcess[str]:
    command = (*ssh_command(transport), script)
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
        PROJECT_PYTHON,
        "tools/remote_experiment.py",
        "produce",
        "--job-directory",
        job.directory,
        "--invocation-sha256",
        job.invocation_sha256,
        "--source-revision",
        job.source_revision,
        *retained_arguments,
        "--",
        *command,
    )


def _launch_script(
    job: RemoteJob,
    command: Sequence[str],
) -> str:
    """Start the producer under its own session leader."""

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
    """Start work whose lifetime is independent of its controller."""

    completed = _ssh(transport, _launch_script(job, command))
    match completed.returncode:
        case 0:
            pass
        case _:
            raise RuntimeError(
                f"island {job.island}: could not start {job.name}: "
                f"{completed.stderr.strip()}"
            )


def job_state(transport: str, job: RemoteJob) -> RemoteJobState:
    """Observe running, exited, lost, or absent work."""

    directory = shlex.quote(f"{job.remote_root}/{job.directory}")
    completed = _ssh(
        transport,
        f"code=$(cat {directory}/exit 2>/dev/null); "
        f"pid=$(cat {directory}/pid 2>/dev/null); "
        f"claim=$(test -d {directory}/launch.claim && echo claimed); "
        f'alive=$(test -n "$pid" && kill -0 "$pid" 2>/dev/null && echo alive); '
        f'case "$code" in ?*) echo "exited $code" ;; *) '
        f'case "$pid:$alive:$claim" in ?*:alive:*) '
        f'echo "running $pid" ;; ?*:*:*|*:*:claimed) echo "lost" ;; *) '
        f'echo "absent" ;; esac ;; esac',
    )
    match completed.returncode:
        case 0:
            pass
        case _:
            raise RemoteStateTransportError(
                f"island {job.island}: job-state observation failed: "
                f"{completed.stderr.strip()}"
            )
    match completed.stdout.split():
        case ("exited", returncode):
            return ExitedJob(int(returncode))
        case ("running", pid):
            return RunningJob(int(pid))
        case ("lost",):
            return LostJob()
        case ("absent",):
            return AbsentJob()
        case response:
            return UnknownJob(" ".join(response))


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


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rel_path(reference: str | Path) -> Path:
    from codec.experiment import repository_reference

    path = Path(reference)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"artifact path must be nonempty and repository-relative: {path}")
    return Path(repository_reference(ROOT / path))


def _experiment_paths(loaded: LoadedConfiguration) -> ExperimentPaths:
    from codec.experiment import task_basis_checkpoint_policy

    cfg = loaded.values
    name = cfg["name"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"experiment name is not a path-safe identity: {name!r}")
    run_root = Path("runs") / name
    checkpoint = _rel_path(cfg["checkpoint"]["directory"])
    telemetry = _rel_path(cfg["telemetry"]["path"])
    presentation = _rel_path(cfg["presentation"]["output_directory"])
    if not checkpoint.is_relative_to(run_root) or not telemetry.is_relative_to(run_root):
        raise ValueError(f"run outputs must live under {run_root}: {checkpoint}, {telemetry}")
    if presentation.parts[:2] != ("figures", "training_evidence") or len(presentation.parts) <= 2:
        raise ValueError(f"presentation path must be a subdirectory of figures/training_evidence: {presentation}")
    roots: list[Path] = []
    for candidate in sorted((checkpoint, telemetry.parent, presentation), key=lambda p: len(p.parts)):
        if not any(candidate.is_relative_to(r) for r in roots):
            roots.append(candidate)
    return ExperimentPaths(name, loaded, task_basis_checkpoint_policy(cfg), checkpoint, telemetry, presentation, tuple(roots))


def _artifact_paths(root: Path) -> tuple[Path, ...]:
    if not root.exists():
        return ()
    return tuple(sorted(
        p for p in root.rglob("*")
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(ROOT).parts)
    ))


def _artifact_digest(path: Path) -> ArtifactDigest:
    from src.artifact_publication import file_sha256

    return ArtifactDigest(path.relative_to(ROOT).as_posix(), path.stat().st_size, file_sha256(path))


def _invocation_sha256(paths: ExperimentPaths, source_revision: str, command: tuple[str, ...]) -> str:
    from codec.experiment import repository_reference
    from src.artifact_publication import canonical_json_dumps
    from src.data.immutable_artifact_identity import canonical_json_sha256

    return canonical_json_sha256({
        "source_revision": source_revision,
        "configuration_reference": repository_reference(paths.configuration.path),
        "configuration": canonical_json_dumps(paths.configuration.values),
        "command": list(command),
        "retained_roots": [r.as_posix() for r in paths.retained_roots],
    })


def _controller_command(paths: ExperimentPaths, cuda_visible_device: str, profile_cuda: bool) -> tuple[str, ...]:
    from codec.experiment import repository_reference

    profiler = (
        ("nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
         f"--output={paths.checkpoint_directory.as_posix()}/cuda_profile")
        if profile_cuda else ()
    )
    return (
        "env",
        f"CUDA_VISIBLE_DEVICES={cuda_visible_device}",
        *profiler,
        PROJECT_PYTHON,
        _WORKLOAD_TOOL,
        repository_reference(paths.configuration.path),
    )


def _make_job(paths: ExperimentPaths, args: argparse.Namespace, revision: str, invocation_sha256: str) -> RemoteJob:
    return RemoteJob(
        args.island,
        f"{paths.name}-{invocation_sha256[:16]}",
        args.remote_project_directory,
        tuple(r.as_posix() for r in paths.retained_roots),
        invocation_sha256,
        revision,
    )


def _pub_path(paths: ExperimentPaths, name: str) -> Path:
    return ROOT / paths.presentation_directory / "remote_execution" / name


def _write_event(paths: ExperimentPaths, job: RemoteJob, name: str, schema: str, **fields: object) -> None:
    from codec.experiment import repository_reference
    from src.artifact_publication import write_json_atomic

    write_json_atomic(_pub_path(paths, name), {
        "schema": schema,
        "time": _now_iso(),
        "island": job.island,
        "run_name": job.name,
        "invocation_sha256": job.invocation_sha256,
        "configuration": repository_reference(paths.configuration.path),
        **fields,
    }, indent=2)


def _sync_experiment(transport: str, job: RemoteJob, retained_roots: tuple[Path, ...]) -> None:
    sources = [f"{transport}:{job.remote_root.rstrip('/')}/./{r.as_posix()}/" for r in (*retained_roots, Path(job.directory))]
    completed = subprocess.run((
        "rsync", "--archive", "--relative", "--delay-updates", "--partial-dir=.rsync-partial",
        "--timeout=10", ssh_rsh_option(connect_timeout=_PROBE_TIMEOUT_SECONDS, control_path_none=True),
        "--exclude=.*", *sources, f"{ROOT}/",
    ), capture_output=True, text=True)
    if completed.returncode != 0:
        raise ArtifactTransportError(f"rsync failed: {completed.stderr.strip()}")


def _publish_live_overview(
    paths: ExperimentPaths,
    previous_sig: tuple[int, int] | None,
    invocation_sha256: str,
) -> tuple[int, int] | None:
    telemetry_path = ROOT / paths.telemetry
    if not telemetry_path.exists():
        return previous_sig
    st = telemetry_path.stat()
    sig = (st.st_size, st.st_mtime_ns)
    if sig == previous_sig or "\n" not in telemetry_path.read_text():
        return previous_sig
    from codec.experiment import task_basis_telemetry_record_format
    from codec.evaluation import write_task_basis_training_overview

    write_task_basis_training_overview(
        telemetry_path,
        ROOT / paths.presentation_directory,
        paths.configuration.values["presentation"],
        invocation_sha256=invocation_sha256,
        telemetry_record_format=task_basis_telemetry_record_format(paths.training_policy),
    )
    return sig


def _produce(args: argparse.Namespace) -> int:
    from src.artifact_publication import write_json_atomic, write_text_atomic

    job_dir = _rel_path(args.job_directory)
    roots = tuple(_rel_path(r) for r in args.retained_root)
    job_path = ROOT / job_dir
    job_path.mkdir(parents=True, exist_ok=True)
    command = tuple(args.command[1:] if args.command and args.command[0] == "--" else args.command)
    if not command:
        raise ValueError("remote producer requires a workload command")
    repo = local_repository_state(ROOT)
    if repo.status or repo.revision != args.source_revision:
        print(f"remote workload refused: revision={repo.revision} expected={args.source_revision}\n{repo.status}", flush=True)
        returncode = 125 if repo.status else 126
    else:
        returncode = subprocess.run(command, cwd=ROOT).returncode
    write_text_atomic(job_path / "producer_exit", f"{returncode}\n")
    artifacts = [
        _artifact_digest(p)
        for p in (*(p for r in roots for p in _artifact_paths(ROOT / r)),
                  job_path / "workload.log", job_path / "producer_exit")
        if p.is_file()
    ]
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "generated_at": _now_iso(),
        "job_directory": job_dir.as_posix(),
        "source_revision": repo.revision,
        "source_worktree_status": repo.status,
        "machine_identity": Path(_IDENTITY_PATH).read_text().strip(),
        "invocation_sha256": args.invocation_sha256,
        "command": list(command),
        "producer_returncode": returncode,
        "retained_roots": [r.as_posix() for r in roots],
        "artifacts": [a._asdict() for a in artifacts],
    }
    write_json_atomic(job_path / "artifact_manifest.json", manifest, indent=2)
    write_text_atomic(job_path / "exit", f"{returncode}\n")
    return returncode


def _finalize(
    transport: str,
    paths: ExperimentPaths,
    job: RemoteJob,
    telemetry_sig: tuple[int, int] | None,
) -> int:
    from codec.experiment import repository_reference
    from codec.evaluation import task_basis_evidence_references
    from src.artifact_publication import file_sha256, write_json_atomic
    from src.literal_json import literal_json_loads

    receipt_path = _pub_path(paths, "retention_receipt.json")
    if receipt_path.is_file():
        return int(literal_json_loads(receipt_path.read_text())["producer_returncode"])
    _sync_experiment(transport, job, paths.retained_roots)
    manifest_path = ROOT / Path(job.manifest_path)
    manifest = literal_json_loads(manifest_path.read_text())
    manifest_sha = file_sha256(manifest_path)
    rc = int(manifest["producer_returncode"])
    for item in manifest["artifacts"]:
        local = ROOT / _rel_path(item["path"])
        if not local.is_file() or local.stat().st_size != item["size"] or file_sha256(local) != item["sha256"]:
            raise ValueError(f"artifact receipt mismatch for {item['path']}")
    if rc == 0:
        required = task_basis_evidence_references(
            paths.presentation_directory / "evaluation_series.json",
            paths.presentation_directory, paths.checkpoint_directory, paths.telemetry, ROOT,
        )
        missing = [p for p in required if not (ROOT / p).is_file()]
        if missing:
            raise FileNotFoundError(f"successful producer lacks required local evidence: {missing!r}")
    else:
        _publish_live_overview(paths, telemetry_sig, job.invocation_sha256)
    controller_artifacts = [
        _artifact_digest(p)._asdict()
        for p in (ROOT / paths.presentation_directory / "training_overview.png",
                  ROOT / paths.presentation_directory / "training_telemetry_relation.json")
        if p.is_file()
    ]
    write_json_atomic(receipt_path, {
        "schema": RECEIPT_SCHEMA,
        "status": "evidence_complete" if rc == 0 else "failed_evidence_retained",
        "received_at": _now_iso(),
        "island": job.island,
        "run_name": job.name,
        "machine_identity": manifest["machine_identity"],
        "invocation_sha256": manifest["invocation_sha256"],
        "source_revision": manifest["source_revision"],
        "configuration": repository_reference(paths.configuration.path),
        "manifest_sha256": manifest_sha,
        "producer_returncode": rc,
        "artifact_count": len(manifest["artifacts"]),
        "controller_artifacts": controller_artifacts,
        "retained_mappings": [{"remote": r.as_posix(), "local": r.as_posix()} for r in (*paths.retained_roots, Path(job.directory))],
    }, indent=2)
    return rc


def _retain_lost(transport: str, job: RemoteJob, paths: ExperimentPaths, telemetry_sig: tuple[int, int] | None, state: str) -> None:
    from src.artifact_publication import write_json_atomic
    from src.literal_json import literal_json_loads

    sync_error = None
    try:
        _sync_experiment(transport, job, paths.retained_roots)
    except ArtifactTransportError as exc:
        sync_error = str(exc)[:300]
    _publish_live_overview(paths, telemetry_sig, job.invocation_sha256)
    rel_path = ROOT / paths.presentation_directory / "training_telemetry_relation.json"
    if rel_path.is_file():
        write_json_atomic(
            rel_path,
            literal_json_loads(rel_path.read_text()) | {"status": "lost_without_receipt", "terminal_time": _now_iso()},
            indent=2,
        )
    _write_event(paths, job, "lost_without_receipt.json", "attn-demo.lost-without-receipt/v1", state=state, sync_error=sync_error)


def _admit_renderer() -> None:
    try:
        import codec.evaluation  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RuntimeError("run the Mac receipt controller with `uv run --extra viz python`") from exc


def _run_controller(args: argparse.Namespace, paths: ExperimentPaths) -> int:
    _admit_renderer()
    local_revision = verify_clean_git_worktree(ROOT, context="remote execution")
    interval = max(float(args.interval_seconds), 0.1)
    transport = resolve_transport(args.transport, expected_identity=args.expected_machine_id, island=args.island)
    remote_repo = remote_repository_state(transport, args.remote_project_directory)
    if remote_repo.revision != local_revision or remote_repo.status:
        raise RuntimeError(f"remote source must match clean committed revision {local_revision}: {remote_repo!r}")
    command = _controller_command(paths, args.cuda_visible_device, args.profile_cuda)
    job = _make_job(paths, args, local_revision, _invocation_sha256(paths, local_revision, command))

    match job_state(transport, job):
        case AbsentJob():
            preexisting = tuple(p for r in paths.retained_roots for p in _artifact_paths(ROOT / r))
            if preexisting:
                raise RuntimeError(f"local output mapping is not empty: {preexisting!r}")
            remote_existing = remote_retained_files(transport, job.remote_root, job.retained_roots)
            if remote_existing:
                raise RuntimeError(f"remote output mapping is not empty: {remote_existing!r}")
            start_detached(transport, job, command)
        case RunningJob():
            pass
        case ExitedJob():
            return _finalize(transport, paths, job, None)
        case LostJob():
            _retain_lost(transport, job, paths, None, "lost_before_attach")
            raise RuntimeError(f"remote run {job.name} was lost without a Mac receipt")
        case UnknownJob(detail):
            raise RuntimeError(f"remote state is not observable: {detail}")

    telemetry_sig = None
    while True:
        try:
            transport = resolve_transport(args.transport, expected_identity=args.expected_machine_id, island=args.island)
            state = job_state(transport, job)
        except (IslandUnreachable, RemoteStateTransportError) as exc:
            _write_event(
                paths,
                job,
                "controller_state.json",
                "attn-demo.remote-controller-state/v1",
                state="transport_retry",
                detail=f"{type(exc).__name__}: {exc}"[:300],
            )
            time.sleep(min(interval, 1.0))
            continue
        match state:
            case RunningJob():
                try:
                    _sync_experiment(transport, job, paths.retained_roots)
                    telemetry_sig = _publish_live_overview(paths, telemetry_sig, job.invocation_sha256)
                except ArtifactTransportError as exc:
                    _write_event(
                        paths,
                        job,
                        "controller_state.json",
                        "attn-demo.remote-controller-state/v1",
                        state="artifact_retry",
                        detail=str(exc)[:300],
                    )
                time.sleep(min(interval, 1.0))
            case ExitedJob():
                try:
                    return _finalize(transport, paths, job, telemetry_sig)
                except ArtifactTransportError as exc:
                    _write_event(
                        paths,
                        job,
                        "controller_state.json",
                        "attn-demo.remote-controller-state/v1",
                        state="terminal_artifact_retry",
                        detail=str(exc)[:300],
                    )
                    time.sleep(min(interval, 1.0))
            case LostJob() | AbsentJob():
                _retain_lost(transport, job, paths, telemetry_sig, type(state).__name__.lower())
                raise RuntimeError(f"remote run {job.name} ended without a Mac receipt ({state!r})")
            case UnknownJob(detail):
                raise RuntimeError(f"remote state protocol is malformed: {detail}")


def _recover_controller(args: argparse.Namespace, paths: ExperimentPaths) -> int:
    _admit_renderer()
    command = _controller_command(paths, args.cuda_visible_device, args.profile_cuda)
    expected = _invocation_sha256(paths, args.source_revision, command)
    if args.invocation_sha256 != expected:
        raise ValueError(f"invocation digest mismatch: {args.invocation_sha256!r} != {expected!r}")
    transport = resolve_transport(args.transport, expected_identity=args.expected_machine_id, island=args.island)
    job = _make_job(paths, args, args.source_revision, args.invocation_sha256)
    state = job_state(transport, job)
    if not isinstance(state, ExitedJob):
        raise RuntimeError(f"receipt recovery requires an exited producer, got {state!r}")
    return _finalize(transport, paths, job, None)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="operation", required=True)
    for op in ("run", "recover"):
        p = subs.add_parser(op)
        p.add_argument("configuration", type=Path)
        p.add_argument("--island", required=True)
        p.add_argument("--transport", action="append", required=True)
        p.add_argument("--expected-machine-id", required=True)
        p.add_argument("--remote-project-directory", required=True)
        p.add_argument("--cuda-visible-device", default="0")
        p.add_argument("--profile-cuda", action="store_true")
        p.add_argument("--interval-seconds", type=float, default=1.0)
        if op == "recover":
            p.add_argument("--source-revision", required=True)
            p.add_argument("--invocation-sha256", required=True)
    prod = subs.add_parser("produce")
    prod.add_argument("--job-directory", required=True)
    prod.add_argument("--invocation-sha256", required=True)
    prod.add_argument("--source-revision", required=True)
    prod.add_argument("--retained-root", action="append", required=True)
    prod.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main() -> None:
    from codec.experiment import load_configuration

    args = _parser().parse_args()
    match args.operation:
        case "run":
            raise SystemExit(_run_controller(args, _experiment_paths(load_configuration(args.configuration))))
        case "recover":
            raise SystemExit(_recover_controller(args, _experiment_paths(load_configuration(args.configuration))))
        case "produce":
            raise SystemExit(_produce(args))


__all__ = [
    "AbsentJob",
    "ArtifactDigest",
    "ArtifactTransportError",
    "ExitedJob",
    "ExperimentPaths",
    "IslandUnreachable",
    "LostJob",
    "MANIFEST_SCHEMA",
    "PROJECT_PYTHON",
    "RECEIPT_SCHEMA",
    "RemoteJob",
    "RemoteJobState",
    "RemoteRepositoryState",
    "RemoteStateTransportError",
    "RunningJob",
    "UnknownJob",
    "job_state",
    "local_repository_state",
    "machine_identity",
    "remote_repository_state",
    "remote_retained_files",
    "resolve_transport",
    "run_checked",
    "ssh_command",
    "ssh_rsh_option",
    "start_detached",
    "verify_clean_git_worktree",
]


if __name__ == "__main__":
    main()
