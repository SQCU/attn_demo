"""Run a task-basis experiment whose figures are durably received on the Mac.

The controller continuously mirrors the configured repository-relative run
and presentation roots. The remote producer cannot exit after training and
evaluation until the controller verifies every manifested artifact, publishes
a local receipt beside the figures, and acknowledges the manifest digest.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import LoadedConfiguration, load_configuration
from codec.repository_paths import repository_reference
from codec.task_basis_formats import (
    TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
)
from src.artifact_publication import (
    file_sha256,
    write_json_atomic,
    write_text_atomic,
)
from codec.task_basis_evidence_receipt import task_basis_evidence_references
from src.literal_json import literal_json_loads
from tools.direct_style import attempt
from tools.retention_context import (
    RetentionContract,
    retention_contract_from_mapping,
    retention_contract_mapping,
)
from tools.remote_session import (
    AbsentJob,
    AwaitingRetentionJob,
    ExitedJob,
    LostJob,
    RemoteJob,
    RunningJob,
    UnknownJob,
    acknowledge_retention,
    job_state,
    local_repository_state,
    remote_repository_state,
    remote_retained_files,
    renew_retention_lease,
    resolve_transport,
    start_detached,
)


MANIFEST_SCHEMA = "attn-demo.remote-artifact-manifest/v1"
RECEIPT_SCHEMA = "attn-demo.local-artifact-receipt/v1"
RETENTION_LEASE_TIMEOUT_SECONDS = 30.0
RETENTION_LEASE_EXPIRED = 123


class RemoteWorkload(Enum):
    TASK_BASIS_EXPERIMENT = "tools/run_sit_task_basis_experiment.py"
    TASK_BASIS_AUTOEMBEDDING = (
        "tools/run_sit_task_basis_autoembedding_experiment.py"
    )


class ExperimentPaths(NamedTuple):
    name: str
    configuration: LoadedConfiguration
    workload_tool: RemoteWorkload
    checkpoint_directory: Path
    telemetry: Path
    presentation_directory: Path
    retained_roots: tuple[Path, ...]


class ArtifactDigest(NamedTuple):
    path: str
    size: int
    sha256: str


class RemoteArtifactManifest(NamedTuple):
    generated_at: str
    job_directory: str
    source_revision: str
    source_worktree_status: str
    machine_identity: str
    invocation_sha256: str
    command: tuple[str, ...]
    producer_returncode: int
    retained_roots: tuple[str, ...]
    artifacts: tuple[ArtifactDigest, ...]


class RetainedMapping(NamedTuple):
    remote: str
    local: str


class LocalArtifactReceipt(NamedTuple):
    status: str
    received_at: str
    island: str
    run_name: str
    machine_identity: str
    invocation_sha256: str
    source_revision: str
    configuration: str
    manifest_sha256: str
    producer_returncode: int
    artifact_count: int
    controller_artifacts: tuple[ArtifactDigest, ...]
    retained_mappings: tuple[RetainedMapping, ...]


def _artifact_digest(path: Path) -> ArtifactDigest:
    """Bind one repository artifact to its exact retained bytes."""

    return ArtifactDigest(
        path.relative_to(ROOT).as_posix(),
        path.stat().st_size,
        file_sha256(path),
    )


def _artifact_digest_from_mapping(value: object) -> ArtifactDigest:
    match value:
        case {
            "path": str() as path,
            "size": int() as size,
            "sha256": str() as sha256,
            **remaining,
        } if not remaining and type(size) is int:
            return ArtifactDigest(path, size, sha256)
        case malformed:
            raise TypeError(f"unsupported artifact digest: {malformed!r}")


def _artifact_digest_mapping(artifact: ArtifactDigest) -> dict[str, object]:
    return dict(zip(ArtifactDigest._fields, artifact, strict=True))


def _manifest_from_mapping(value: object) -> RemoteArtifactManifest:
    """Parse the sole exact remote artifact-manifest schema."""

    match value:
        case {
            "schema": MANIFEST_SCHEMA,
            "generated_at": str() as generated_at,
            "job_directory": str() as job_directory,
            "source_revision": str() as source_revision,
            "source_worktree_status": str() as source_worktree_status,
            "machine_identity": str() as machine_identity,
            "invocation_sha256": str() as invocation_sha256,
            "command": list() as command,
            "producer_returncode": int() as producer_returncode,
            "retained_roots": list() as retained_roots,
            "artifacts": list() as artifacts,
            **remaining,
        } if (
            not remaining
            and type(producer_returncode) is int
            and all(type(part) is str for part in command)
            and all(type(root) is str for root in retained_roots)
        ):
            return RemoteArtifactManifest(
                generated_at,
                job_directory,
                source_revision,
                source_worktree_status,
                machine_identity,
                invocation_sha256,
                tuple(command),
                producer_returncode,
                tuple(retained_roots),
                tuple(_artifact_digest_from_mapping(item) for item in artifacts),
            )
        case malformed:
            raise TypeError(f"unsupported remote artifact manifest: {malformed!r}")


def _manifest_product_mapping(
    manifest: RemoteArtifactManifest,
) -> dict[str, object]:
    return {
        "schema": MANIFEST_SCHEMA,
        "generated_at": manifest.generated_at,
        "job_directory": manifest.job_directory,
        "source_revision": manifest.source_revision,
        "source_worktree_status": manifest.source_worktree_status,
        "machine_identity": manifest.machine_identity,
        "invocation_sha256": manifest.invocation_sha256,
        "command": list(manifest.command),
        "producer_returncode": manifest.producer_returncode,
        "retained_roots": list(manifest.retained_roots),
        "artifacts": [
            _artifact_digest_mapping(artifact) for artifact in manifest.artifacts
        ],
    }


def _retained_mapping_from_mapping(value: object) -> RetainedMapping:
    match value:
        case {
            "remote": str() as remote,
            "local": str() as local,
            **remaining,
        } if not remaining:
            return RetainedMapping(remote, local)
        case malformed:
            raise TypeError(f"unsupported retained mapping: {malformed!r}")


def _receipt_from_mapping(value: object) -> LocalArtifactReceipt:
    """Parse the sole exact Mac-side terminal receipt schema."""

    match value:
        case {
            "schema": RECEIPT_SCHEMA,
            "status": str() as status,
            "received_at": str() as received_at,
            "island": str() as island,
            "run_name": str() as run_name,
            "machine_identity": str() as machine_identity,
            "invocation_sha256": str() as invocation_sha256,
            "source_revision": str() as source_revision,
            "configuration": str() as configuration,
            "manifest_sha256": str() as manifest_sha256,
            "producer_returncode": int() as producer_returncode,
            "artifact_count": int() as artifact_count,
            "controller_artifacts": list() as controller_artifacts,
            "retained_mappings": list() as retained_mappings,
            **remaining,
        } if (
            not remaining
            and type(producer_returncode) is int
            and type(artifact_count) is int
        ):
            return LocalArtifactReceipt(
                status,
                received_at,
                island,
                run_name,
                machine_identity,
                invocation_sha256,
                source_revision,
                configuration,
                manifest_sha256,
                producer_returncode,
                artifact_count,
                tuple(
                    _artifact_digest_from_mapping(artifact)
                    for artifact in controller_artifacts
                ),
                tuple(
                    _retained_mapping_from_mapping(mapping)
                    for mapping in retained_mappings
                ),
            )
        case malformed:
            raise TypeError(f"unsupported local retention receipt: {malformed!r}")


def _receipt_mapping(receipt: LocalArtifactReceipt) -> dict[str, object]:
    return {
        "schema": RECEIPT_SCHEMA,
        "status": receipt.status,
        "received_at": receipt.received_at,
        "island": receipt.island,
        "run_name": receipt.run_name,
        "machine_identity": receipt.machine_identity,
        "invocation_sha256": receipt.invocation_sha256,
        "source_revision": receipt.source_revision,
        "configuration": receipt.configuration,
        "manifest_sha256": receipt.manifest_sha256,
        "producer_returncode": receipt.producer_returncode,
        "artifact_count": receipt.artifact_count,
        "controller_artifacts": [
            _artifact_digest_mapping(artifact)
            for artifact in receipt.controller_artifacts
        ],
        "retained_mappings": [
            dict(zip(RetainedMapping._fields, mapping, strict=True))
            for mapping in receipt.retained_mappings
        ],
    }


def _repository_relative_path(reference: str | Path) -> Path:
    path = Path(reference)
    match (path.is_absolute(), ".." in path.parts, path.parts):
        case (False, False, (_first, *_remaining)):
            return path
        case _:
            raise ValueError(
                f"artifact path must be nonempty and repository-relative: {path}"
            )


def _require_prefix(path: Path, prefix: tuple[str, ...]) -> Path:
    match path.parts[: len(prefix)] == prefix:
        case True:
            return path
        case False:
            raise ValueError(
                f"artifact path {path} is outside required mapping {prefix}"
            )


def _require_run_mapping(path: Path, experiment_name: str) -> Path:
    run_root = Path("runs") / experiment_name
    match path.is_relative_to(run_root):
        case True:
            return path
        case False:
            raise ValueError(
                f"run artifact {path} is outside experiment root {run_root}"
            )


def _minimal_roots(candidates: Sequence[Path]) -> tuple[Path, ...]:
    roots: list[Path] = []
    for candidate in sorted(candidates, key=_path_rank):
        match any(candidate.is_relative_to(root) for root in roots):
            case True:
                pass
            case False:
                roots.append(candidate)
    return tuple(roots)


def _path_rank(path: Path) -> int:
    return len(path.parts)


def _experiment_paths(
    loaded_configuration: LoadedConfiguration,
) -> ExperimentPaths:
    configuration = loaded_configuration.values
    match configuration:
        case {
            "name": str() as name,
            "workload_tool": str() as workload_tool,
            "checkpoint": {"directory": str() as checkpoint},
            "telemetry": {"path": str() as telemetry},
            "presentation": {
                "output_directory": str() as presentation,
            },
        }:
            pass
        case malformed:
            raise TypeError(
                "experiment lacks literal output mappings or a declared "
                f"workload_tool: {malformed!r}"
            )
    workload_path = _require_prefix(
        _repository_relative_path(workload_tool),
        ("tools",),
    )
    match workload_path.as_posix():
        case "tools/run_sit_task_basis_experiment.py":
            workload = RemoteWorkload.TASK_BASIS_EXPERIMENT
        case "tools/run_sit_task_basis_autoembedding_experiment.py":
            workload = RemoteWorkload.TASK_BASIS_AUTOEMBEDDING
        case unsupported:
            raise ValueError(
                "remote execution admits only the task-basis experiment and "
                f"production autoembedding workloads, not {unsupported!r}"
            )
    match (ROOT / workload_path).is_file():
        case True:
            pass
        case False:
            raise FileNotFoundError(
                f"declared workload tool does not exist: {workload_tool!r}"
            )
    match re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        case None:
            raise ValueError(f"experiment name is not a path-safe identity: {name!r}")
        case _:
            pass
    checkpoint_path = _require_run_mapping(
        _require_prefix(
            _repository_relative_path(checkpoint),
            ("runs",),
        ),
        name,
    )
    telemetry_path = _require_run_mapping(
        _require_prefix(
            _repository_relative_path(telemetry),
            ("runs",),
        ),
        name,
    )
    presentation_path = _require_prefix(
        _repository_relative_path(presentation),
        ("figures", "training_evidence"),
    )
    match len(presentation_path.parts) > 2:
        case True:
            pass
        case False:
            raise ValueError(
                "presentation mapping may not be the shared "
                "figures/training_evidence root"
            )
    retained_roots = _minimal_roots(
        (
            checkpoint_path,
            telemetry_path.parent,
            presentation_path,
        )
    )
    return ExperimentPaths(
        name,
        loaded_configuration,
        workload,
        checkpoint_path,
        telemetry_path,
        presentation_path,
        retained_roots,
    )


def _invocation_sha256(
    paths: ExperimentPaths,
    source_revision: str,
    command: tuple[str, ...],
) -> str:
    payload = json.dumps(
        {
            "source_revision": source_revision,
            "configuration_reference": repository_reference(
                paths.configuration.path
            ),
            "configuration": json.dumps(
                paths.configuration.values,
                sort_keys=True,
                separators=(",", ":"),
            ),
            "command": list(command),
            "retained_roots": [
                root.as_posix() for root in paths.retained_roots
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _artifact_paths(root: Path) -> tuple[Path, ...]:
    retained = []
    for path in root.rglob("*"):
        relative = path.relative_to(ROOT)
        match (
            path.is_file(),
            any(part.startswith(".") for part in relative.parts),
        ):
            case (True, False):
                retained.append(path)
            case _:
                pass
    return tuple(sorted(retained))


def _artifact_digests(roots: Sequence[Path]) -> tuple[ArtifactDigest, ...]:
    return tuple(
        _artifact_digest(path)
        for root in roots
        for path in _artifact_paths(ROOT / root)
    )


def _remote_artifact_manifest(
    job_directory: Path,
    roots: tuple[Path, ...],
    command: tuple[str, ...],
    returncode: int,
    invocation_sha256: str,
) -> RemoteArtifactManifest:
    repository = local_repository_state(ROOT)
    machine_identity = Path("/etc/machine-id").read_text().strip()
    job_artifacts = (
        ROOT / job_directory / "workload.log",
        ROOT / job_directory / "producer_exit",
        ROOT / job_directory / "retention_contract.json",
    )
    artifacts = (
        *_artifact_digests(roots),
        *(
            _artifact_digest(path)
            for path in job_artifacts
        ),
    )
    return RemoteArtifactManifest(
        datetime.now(timezone.utc).isoformat(),
        job_directory.as_posix(),
        repository.revision,
        repository.status,
        machine_identity,
        invocation_sha256,
        command,
        returncode,
        tuple(root.as_posix() for root in roots),
        artifacts,
    )


def _lease_is_current(
    lease_path: Path,
    invocation_sha256: str,
    timeout_seconds: float,
) -> bool:
    match lease_path.is_file():
        case False:
            return False
        case True:
            pass
    match lease_path.read_text().strip() == invocation_sha256:
        case False:
            return False
        case True:
            return time.time() - lease_path.stat().st_mtime <= timeout_seconds


def _wait_for_initial_lease(
    lease_path: Path,
    invocation_sha256: str,
    timeout_seconds: float,
) -> None:
    while not _lease_is_current(
        lease_path,
        invocation_sha256,
        timeout_seconds,
    ):
        time.sleep(0.25)


def _terminate_workload(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def _run_while_receipted(
    command: tuple[str, ...],
    environment: Mapping[str, str],
    lease_path: Path,
    invocation_sha256: str,
    timeout_seconds: float,
) -> int:
    _wait_for_initial_lease(
        lease_path,
        invocation_sha256,
        timeout_seconds,
    )
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=environment,
        start_new_session=True,
    )
    while True:
        match process.poll():
            case int() as returncode:
                return returncode
            case None:
                match _lease_is_current(
                    lease_path,
                    invocation_sha256,
                    timeout_seconds,
                ):
                    case True:
                        time.sleep(0.25)
                    case False:
                        print(
                            "retention lease expired; stopping unreceipted "
                            "accelerator work",
                            flush=True,
                        )
                        _terminate_workload(process)
                        return RETENTION_LEASE_EXPIRED


def _workload_command(arguments: Sequence[str]) -> tuple[str, ...]:
    match tuple(arguments):
        case ("--", *command):
            return tuple(command)
        case command:
            return tuple(command)


def _retention_contract(
    arguments: argparse.Namespace,
    job_directory: Path,
    lease_timeout_seconds: float,
) -> RetentionContract:
    return RetentionContract(
        arguments.invocation_sha256,
        job_directory,
        arguments.source_revision,
        lease_timeout_seconds,
    )


def _produce(arguments: argparse.Namespace) -> int:
    job_directory = _repository_relative_path(arguments.job_directory)
    roots = tuple(
        _repository_relative_path(reference)
        for reference in arguments.retained_root
    )
    job_path = ROOT / job_directory
    job_path.mkdir(parents=True, exist_ok=True)
    lease_timeout_seconds = float(arguments.lease_timeout_seconds)
    match lease_timeout_seconds > 0.0:
        case True:
            pass
        case False:
            raise ValueError("retention lease timeout must be positive")
    command = _workload_command(arguments.command)
    match command:
        case ():
            raise ValueError("remote producer requires a workload command")
        case _:
            pass
    preexisting = tuple(
        path
        for root in roots
        for path in _artifact_paths(ROOT / root)
    )
    repository = local_repository_state(ROOT)
    write_json_atomic(
        job_path / "retention_contract.json",
        retention_contract_mapping(
            _retention_contract(
                arguments,
                job_directory,
                lease_timeout_seconds,
            )
        ),
        indent=2,
    )
    match (
        repository.revision == arguments.source_revision,
        repository.status,
        preexisting,
    ):
        case (True, "", ()):
            environment = dict(os.environ)
            environment["ATTN_DEMO_RETENTION_INVOCATION"] = (
                arguments.invocation_sha256
            )
            environment["ATTN_DEMO_RETENTION_JOB_DIRECTORY"] = (
                job_directory.as_posix()
            )
            returncode = _run_while_receipted(
                command,
                environment,
                job_path / "retention_lease",
                arguments.invocation_sha256,
                lease_timeout_seconds,
            )
        case (False, _, ()):
            print(
                "remote workload refused because its source revision is not "
                f"{arguments.source_revision}",
                flush=True,
            )
            returncode = 126
        case (True, status, ()):
            print(
                "remote workload refused because source is uncommitted:\n"
                f"{status}",
                flush=True,
            )
            returncode = 125
        case (_, _, retained):
            print(
                "remote workload refused because its output mapping is not "
                f"empty: {retained!r}",
                flush=True,
            )
            returncode = 124
    write_text_atomic(job_path / "producer_exit", f"{returncode}\n")
    manifest = _remote_artifact_manifest(
        job_directory,
        roots,
        command,
        returncode,
        arguments.invocation_sha256,
    )
    manifest_payload = (
        json.dumps(_manifest_product_mapping(manifest), indent=2, sort_keys=True)
        + "\n"
    )
    manifest_path = job_path / "artifact_manifest.json"
    write_text_atomic(manifest_path, manifest_payload)
    manifest_sha256 = hashlib.sha256(manifest_payload.encode()).hexdigest()
    write_text_atomic(
        job_path / "awaiting_retention",
        f"{manifest_sha256}\n",
    )
    acknowledgement = job_path / "retention_ack"
    while True:
        match acknowledgement.exists():
            case True:
                match acknowledgement.read_text().strip() == manifest_sha256:
                    case True:
                        break
                    case False:
                        time.sleep(0.25)
            case False:
                time.sleep(0.25)
    write_text_atomic(job_path / "exit", f"{returncode}\n")
    return returncode


def _sync_experiment(
    transport: str,
    job: RemoteJob,
    retained_roots: tuple[Path, ...],
) -> None:
    relative_roots = (
        *retained_roots,
        Path(job.directory),
    )
    sources = tuple(
        f"{transport}:{job.remote_root.rstrip('/')}/./{root.as_posix()}/"
        for root in relative_roots
    )
    completed = subprocess.run(
        (
            "rsync",
            "--archive",
            "--relative",
            "--delay-updates",
            "--partial-dir=.rsync-partial",
            "--timeout=10",
            "--rsh=ssh -o BatchMode=yes -o ConnectTimeout=6",
            "--exclude=.*",
            *sources,
            f"{ROOT}/",
        ),
        capture_output=True,
        text=True,
    )
    match completed.returncode:
        case 0:
            pass
        case _:
            raise RuntimeError(
                "artifact receipt failed for the experiment mapping: "
                f"{completed.stderr.strip()}"
            )


def _telemetry_signature(path: Path) -> tuple[int, int] | None:
    match path.exists():
        case True:
            statistics = path.stat()
            return statistics.st_size, statistics.st_mtime_ns
        case False:
            return None


def _admit_controller_renderer() -> None:
    try:
        import codec.task_basis_training_trajectory
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "the Mac receipt controller requires the repository viz "
            "environment; run it with `uv run --extra viz python`"
        ) from error


def _publish_live_overview(
    paths: ExperimentPaths,
    previous_signature: tuple[int, int] | None,
    invocation_sha256: str,
) -> tuple[int, int] | None:
    match paths.workload_tool:
        case RemoteWorkload.TASK_BASIS_EXPERIMENT:
            telemetry_record_format = TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT
        case RemoteWorkload.TASK_BASIS_AUTOEMBEDDING:
            telemetry_record_format = (
                TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT
            )
    telemetry_path = ROOT / paths.telemetry
    signature = _telemetry_signature(telemetry_path)
    match (signature, signature == previous_signature):
        case (None, _):
            return previous_signature
        case (_, True):
            return previous_signature
        case (_, False):
            pass
    match "\n" in telemetry_path.read_text():
        case False:
            return previous_signature
        case True:
            from codec.task_basis_training_trajectory import (
                write_task_basis_training_overview,
            )

            write_task_basis_training_overview(
                telemetry_path,
                ROOT / paths.presentation_directory,
                paths.configuration.values["presentation"],
                invocation_sha256=invocation_sha256,
                telemetry_record_format=telemetry_record_format,
            )
            return signature


def _controller_command(
    paths: ExperimentPaths,
    cuda_visible_device: str,
) -> tuple[str, ...]:
    return (
        "env",
        f"CUDA_VISIBLE_DEVICES={cuda_visible_device}",
        "uv",
        "run",
        "--frozen",
        "--extra",
        "viz",
        "python",
        paths.workload_tool.value,
        repository_reference(paths.configuration.path),
    )


def _controller_local_preexisting(
    paths: ExperimentPaths,
) -> tuple[Path, ...]:
    return tuple(
        path
        for root in paths.retained_roots
        for path in _artifact_paths(ROOT / root)
    )


def _controller_publication_path(paths: ExperimentPaths, name: str) -> Path:
    return ROOT / paths.presentation_directory / "remote_execution" / name


def _controller_event_mapping(
    paths: ExperimentPaths,
    job: RemoteJob,
    schema: str,
    **fields: object,
) -> dict[str, object]:
    """Compose common controller identity once for state and loss receipts."""

    return {
        "schema": schema,
        "time": datetime.now(timezone.utc).isoformat(),
        "island": job.island,
        "run_name": job.name,
        "invocation_sha256": job.invocation_sha256,
        "configuration": repository_reference(paths.configuration.path),
        **fields,
    }


def _manifest_path(job: RemoteJob) -> Path:
    return ROOT / Path(job.manifest_path)


def _verify_manifest_binding(
    paths: ExperimentPaths,
    job: RemoteJob,
    command: tuple[str, ...],
    expected_machine_identity: str,
    manifest: RemoteArtifactManifest,
) -> None:
    declared_roots = tuple(
        _repository_relative_path(root) for root in manifest.retained_roots
    )
    expected_roots = paths.retained_roots
    match (
        manifest.job_directory == job.directory,
        manifest.machine_identity == expected_machine_identity,
        manifest.invocation_sha256 == job.invocation_sha256,
        manifest.command == command,
        declared_roots == expected_roots,
    ):
        case (True, True, True, True, True):
            pass
        case binding:
            raise ValueError(f"manifest does not bind this invocation: {binding!r}")
    artifacts = manifest.artifacts
    artifact_paths = tuple(artifact.path for artifact in artifacts)
    match len(set(artifact_paths)) == len(artifact_paths):
        case True:
            pass
        case False:
            raise ValueError("artifact manifest contains duplicate paths")
    job_artifacts = (
        job.log_path,
        f"{job.directory}/producer_exit",
        f"{job.directory}/retention_contract.json",
    )
    match all(path in artifact_paths for path in job_artifacts):
        case True:
            pass
        case False:
            raise FileNotFoundError(
                "manifest omits workload log, producer return code, or "
                "retention contract"
            )
    contract = retention_contract_from_mapping(
        literal_json_loads(
            (ROOT / job.directory / "retention_contract.json").read_text()
        )
    )
    match (
        contract.invocation_sha256 == job.invocation_sha256,
        contract.job_directory.as_posix() == job.directory,
        contract.source_revision == job.source_revision,
        contract.lease_timeout_seconds == job.lease_timeout_seconds,
    ):
        case (True, True, True, True):
            pass
        case binding:
            raise ValueError(
                f"retention contract does not bind this job: {binding!r}"
            )
    outside = []
    for artifact in artifacts:
        path = _repository_relative_path(artifact.path)
        match (
            any(path.is_relative_to(root) for root in expected_roots),
            path.as_posix() in job_artifacts,
        ):
            case (True, _):
                pass
            case (False, True):
                pass
            case (False, False):
                outside.append(path)
    match tuple(outside):
        case ():
            pass
        case _:
            raise ValueError(f"manifest contains out-of-scope artifacts: {outside!r}")


def _verified_controller_manifest(
    paths: ExperimentPaths,
    job: RemoteJob,
    command: tuple[str, ...],
    expected_machine_identity: str,
    expected_manifest_sha256: str | None,
) -> tuple[RemoteArtifactManifest, str]:
    manifest, manifest_sha256 = _verify_manifest(
        _manifest_path(job),
        expected_manifest_sha256,
        job.source_revision,
    )
    _verify_manifest_binding(
        paths,
        job,
        command,
        expected_machine_identity,
        manifest,
    )
    return manifest, manifest_sha256


def _verify_manifest(
    manifest_path: Path,
    expected_sha256: str | None,
    expected_source_revision: str,
) -> tuple[RemoteArtifactManifest, str]:
    payload = manifest_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    match expected_sha256:
        case None:
            pass
        case expected:
            match digest == expected:
                case True:
                    pass
                case False:
                    raise ValueError(
                        f"manifest digest {digest} does not match {expected}"
                    )
    manifest = _manifest_from_mapping(literal_json_loads(payload))
    match (
        manifest.source_revision == expected_source_revision,
        manifest.source_worktree_status,
    ):
        case (True, ""):
            pass
        case source_state:
            raise ValueError(
                "artifact source is not the controller's clean committed "
                f"revision: {source_state!r}"
            )
    for artifact in manifest.artifacts:
        path = ROOT / _repository_relative_path(artifact.path)
        match path.is_file():
            case True:
                pass
            case False:
                raise FileNotFoundError(
                    f"manifested artifact was not received: {artifact.path}"
                )
        match (path.stat().st_size, file_sha256(path)):
            case (artifact.size, artifact.sha256):
                pass
            case received:
                raise ValueError(
                    f"artifact receipt mismatch for {artifact.path}: {received!r}"
                )
    producer_exit = manifest_path.parent / "producer_exit"
    match int(producer_exit.read_text().strip()) == manifest.producer_returncode:
        case True:
            pass
        case False:
            raise ValueError(
                "producer_exit does not equal the manifested return code"
            )
    return manifest, digest


def _require_success_evidence(
    paths: ExperimentPaths,
    manifest: RemoteArtifactManifest,
) -> None:
    match manifest.producer_returncode:
        case 0:
            manifested = {
                artifact.path for artifact in manifest.artifacts
            }
            required = task_basis_evidence_references(
                paths.presentation_directory / "evaluation_series.json",
                paths.presentation_directory,
                paths.checkpoint_directory,
                paths.telemetry,
                ROOT,
            )
            missing_parts = []
            for path in required:
                match (
                    path.as_posix() in manifested,
                    (ROOT / path).is_file(),
                ):
                    case (True, True):
                        pass
                    case _:
                        missing_parts.append(path)
            missing = tuple(missing_parts)
            match missing:
                case ():
                    pass
                case _:
                    raise FileNotFoundError(
                        f"successful producer lacks required local evidence: {missing!r}"
                    )
        case _:
            pass
    telemetry_path = ROOT / paths.telemetry
    match telemetry_path.is_file():
        case True:
            telemetry_is_nonempty = telemetry_path.stat().st_size > 0
        case False:
            telemetry_is_nonempty = False
    overview_exists = (
        ROOT / paths.presentation_directory / "training_overview.png"
    ).is_file()
    match (telemetry_is_nonempty, overview_exists):
        case (True, True):
            pass
        case (True, False):
            raise FileNotFoundError(
                "received training telemetry has no Mac-local training figure"
            )
        case (False, _):
            pass


def _controller_artifact_digests(
    paths: ExperimentPaths,
) -> tuple[ArtifactDigest, ...]:
    candidates = (
        ROOT / paths.presentation_directory / "training_overview.png",
        ROOT
        / paths.presentation_directory
        / "training_telemetry_relation.json",
    )
    retained = []
    for candidate in candidates:
        match candidate.is_file():
            case True:
                retained.append(
                    _artifact_digest(candidate)
                )
            case False:
                pass
    return tuple(retained)


def _controller_evidence(
    paths: ExperimentPaths,
    manifest: RemoteArtifactManifest,
) -> tuple[ArtifactDigest, ...]:
    _require_success_evidence(paths, manifest)
    return _controller_artifact_digests(paths)


def _verify_controller_artifacts(
    artifacts: tuple[ArtifactDigest, ...],
) -> tuple[ArtifactDigest, ...]:
    verified = []
    for expected in artifacts:
        reference, size, sha256 = expected
        path = ROOT / _repository_relative_path(reference)
        match path.is_file():
            case True:
                received = (path.stat().st_size, file_sha256(path))
            case False:
                raise FileNotFoundError(
                    f"controller artifact was not retained: {reference}"
                )
        match received == (size, sha256):
            case True:
                verified.append(expected)
            case False:
                raise ValueError(
                    f"controller artifact receipt mismatch for {reference}: "
                    f"{received!r}"
                )
    return tuple(verified)


def _write_local_receipt(
    paths: ExperimentPaths,
    job: RemoteJob,
    manifest: RemoteArtifactManifest,
    manifest_sha256: str,
    evidence: tuple[ArtifactDigest, ...],
) -> Path:
    match manifest.producer_returncode:
        case 0:
            status = "evidence_complete"
        case _:
            status = "failed_evidence_retained"
    receipt = _controller_publication_path(paths, "retention_receipt.json")
    retained_mappings = tuple(
        RetainedMapping(root.as_posix(), root.as_posix())
        for root in (
            *paths.retained_roots,
            Path(job.directory),
        )
    )
    write_json_atomic(
        receipt,
        _receipt_mapping(
            LocalArtifactReceipt(
                status,
                datetime.now(timezone.utc).isoformat(),
                job.island,
                job.name,
                manifest.machine_identity,
                manifest.invocation_sha256,
                manifest.source_revision,
                repository_reference(paths.configuration.path),
                manifest_sha256,
                manifest.producer_returncode,
                len(manifest.artifacts),
                evidence,
                retained_mappings,
            )
        ),
        indent=2,
    )
    return receipt


def _write_controller_state(
    paths: ExperimentPaths,
    job: RemoteJob,
    state: str,
    detail: str,
) -> Path:
    path = _controller_publication_path(paths, "controller_state.json")
    write_json_atomic(
        path,
        _controller_event_mapping(
            paths,
            job,
            "attn-demo.remote-controller-state/v1",
            state=state,
            detail=detail,
        ),
        indent=2,
    )
    return path


def _mark_lost_relation(paths: ExperimentPaths) -> None:
    telemetry_relation = (
        ROOT
        / paths.presentation_directory
        / "training_telemetry_relation.json"
    )
    match telemetry_relation.is_file():
        case True:
            relation = literal_json_loads(telemetry_relation.read_text())
            write_json_atomic(
                telemetry_relation,
                relation
                | {
                    "status": "lost_without_receipt",
                    "terminal_time": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
        case False:
            pass


def _retain_lost_state(
    transport: str,
    job: RemoteJob,
    paths: ExperimentPaths,
    telemetry_signature: tuple[int, int] | None,
    state: str,
) -> None:
    _, sync_error = attempt(
        _sync_experiment,
        transport,
        job,
        paths.retained_roots,
    )
    _, render_error = attempt(
        _publish_live_overview,
        paths,
        telemetry_signature,
        job.invocation_sha256,
    )
    _mark_lost_relation(paths)
    write_json_atomic(
        _controller_publication_path(paths, "lost_without_receipt.json"),
        _controller_event_mapping(
            paths,
            job,
            "attn-demo.lost-without-receipt/v1",
            state=state,
            sync_error=sync_error,
            render_error=render_error,
        ),
        indent=2,
    )


def _retain_final(
    job: RemoteJob,
    paths: ExperimentPaths,
    expected_manifest_sha256: str | None,
    telemetry_signature: tuple[int, int] | None,
    command: tuple[str, ...],
    expected_machine_identity: str,
) -> tuple[RemoteArtifactManifest, str]:
    manifest, manifest_sha256 = _verified_controller_manifest(
        paths,
        job,
        command,
        expected_machine_identity,
        expected_manifest_sha256,
    )
    match manifest.producer_returncode:
        case 0:
            pass
        case _:
            _publish_live_overview(
                paths,
                telemetry_signature,
                job.invocation_sha256,
            )
    evidence = _controller_evidence(paths, manifest)
    _write_local_receipt(
        paths,
        job,
        manifest,
        manifest_sha256,
        evidence,
    )
    return manifest, manifest_sha256


def _verify_receipt_evidence(
    receipt: LocalArtifactReceipt,
    expected_artifacts: tuple[ArtifactDigest, ...],
) -> None:
    verified = _verify_controller_artifacts(receipt.controller_artifacts)
    match verified == expected_artifacts:
        case True:
            pass
        case False:
            raise ValueError(
                "local receipt omits or adds controller-generated figures"
            )


def _local_receipt_returncode(
    paths: ExperimentPaths,
    job: RemoteJob,
    command: tuple[str, ...],
    expected_machine_identity: str,
) -> int:
    receipt_path = _controller_publication_path(paths, "retention_receipt.json")
    match receipt_path.is_file():
        case True:
            receipt = _receipt_from_mapping(
                literal_json_loads(receipt_path.read_text())
            )
        case False:
            raise FileNotFoundError(
                "remote job exited but this Mac has no retention receipt"
            )
    match receipt.producer_returncode:
        case 0:
            expected_status = "evidence_complete"
        case _:
            expected_status = "failed_evidence_retained"
    match (
        receipt.status == expected_status,
        receipt.run_name == job.name,
        receipt.island == job.island,
        receipt.machine_identity == expected_machine_identity,
        receipt.invocation_sha256 == job.invocation_sha256,
        receipt.source_revision == job.source_revision,
        receipt.configuration
        == repository_reference(paths.configuration.path),
    ):
        case (True, True, True, True, True, True, True):
            pass
        case binding:
            raise ValueError(
                f"local receipt does not bind this experiment: {binding!r}"
            )
    manifest, verified_manifest_sha256 = _verified_controller_manifest(
        paths,
        job,
        command,
        expected_machine_identity,
        receipt.manifest_sha256,
    )
    match (
        manifest.producer_returncode == receipt.producer_returncode,
        verified_manifest_sha256 == receipt.manifest_sha256,
        receipt.artifact_count == len(manifest.artifacts),
    ):
        case (True, True, True):
            evidence = _controller_evidence(paths, manifest)
            _verify_receipt_evidence(receipt, evidence)
            return receipt.producer_returncode
        case binding:
            raise ValueError(
                f"local receipt does not bind its manifest: {binding!r}"
            )


def _run_controller(
    arguments: argparse.Namespace,
    paths: ExperimentPaths,
) -> int:
    _admit_controller_renderer()
    local_repository = local_repository_state(ROOT)
    match local_repository.status:
        case "":
            pass
        case status:
            raise RuntimeError(
                "remote execution requires a committed local worktree:\n"
                f"{status}"
            )
    interval = float(arguments.interval_seconds)
    match interval > 0.0:
        case True:
            pass
        case False:
            raise ValueError("artifact interval must be positive")
    transport = resolve_transport(
        arguments.transport,
        expected_identity=arguments.expected_machine_id,
        island=arguments.island,
    )
    remote_repository = remote_repository_state(
        transport,
        arguments.remote_project_directory,
    )
    match (
        remote_repository.revision == local_repository.revision,
        remote_repository.status,
    ):
        case (True, ""):
            pass
        case state:
            raise RuntimeError(
                "remote source must be the same committed worktree as the "
                f"controller: {state!r}"
            )
    command = _controller_command(
        paths,
        arguments.cuda_visible_device,
    )
    invocation_sha256 = _invocation_sha256(
        paths,
        local_repository.revision,
        command,
    )
    retained_roots = paths.retained_roots
    job = RemoteJob(
        arguments.island,
        f"{paths.name}-{invocation_sha256[:16]}",
        arguments.remote_project_directory,
        tuple(root.as_posix() for root in retained_roots),
        invocation_sha256,
        local_repository.revision,
        RETENTION_LEASE_TIMEOUT_SECONDS,
    )
    initial_state = job_state(transport, job)
    match initial_state:
        case AbsentJob():
            local_preexisting = _controller_local_preexisting(paths)
            match local_preexisting:
                case ():
                    pass
                case retained:
                    raise RuntimeError(
                        "new experiment output mapping is not empty; use a "
                        f"new configuration identity: {retained!r}"
                    )
            remote_preexisting = remote_retained_files(
                transport,
                job.remote_root,
                job.retained_roots,
            )
            match remote_preexisting:
                case ():
                    pass
                case retained:
                    raise RuntimeError(
                        "remote experiment output mapping is not empty; use a "
                        f"new configuration identity: {retained!r}"
                    )
            start_detached(
                transport,
                job,
                command,
            )
        case RunningJob():
            pass
        case AwaitingRetentionJob():
            pass
        case ExitedJob():
            return _local_receipt_returncode(
                paths,
                job,
                command,
                arguments.expected_machine_id,
            )
        case LostJob():
            _retain_lost_state(
                transport,
                job,
                paths,
                None,
                "lost_before_attach",
            )
            raise RuntimeError(
                f"remote run {job.name} was lost without a Mac receipt"
            )
        case UnknownJob(detail):
            raise RuntimeError(f"remote state is not observable: {detail}")
    telemetry_signature = None
    while True:
        transport_result, transport_error = attempt(
            resolve_transport,
            arguments.transport,
            expected_identity=arguments.expected_machine_id,
            island=arguments.island,
        )
        match transport_error:
            case str() as detail:
                _write_controller_state(
                    paths,
                    job,
                    "transport_retry",
                    detail,
                )
                time.sleep(min(interval, 1.0))
                continue
            case None:
                transport = str(transport_result)
        state_result, state_error = attempt(job_state, transport, job)
        match state_error:
            case str() as detail:
                _write_controller_state(
                    paths,
                    job,
                    "state_retry",
                    detail,
                )
                time.sleep(min(interval, 1.0))
                continue
            case None:
                state = state_result
        match state:
            case RunningJob():
                _, sync_error = attempt(
                    _sync_experiment,
                    transport,
                    job,
                    retained_roots,
                )
                match sync_error:
                    case str() as detail:
                        _write_controller_state(
                            paths,
                            job,
                            "artifact_retry",
                            detail,
                        )
                        time.sleep(min(interval, 1.0))
                        continue
                    case None:
                        pass
                rendered_signature, render_error = attempt(
                    _publish_live_overview,
                    paths,
                    telemetry_signature,
                    job.invocation_sha256,
                )
                match render_error:
                    case None:
                        telemetry_signature = rendered_signature
                    case str() as detail:
                        _write_controller_state(
                            paths,
                            job,
                            "figure_retry",
                            detail,
                        )
                        time.sleep(min(interval, 1.0))
                        continue
                _, lease_error = attempt(
                    renew_retention_lease,
                    transport,
                    job,
                )
                match lease_error:
                    case None:
                        pass
                    case str() as detail:
                        _write_controller_state(
                            paths,
                            job,
                            "lease_retry",
                            detail,
                        )
                time.sleep(min(interval, 1.0))
            case AwaitingRetentionJob(expected_manifest_sha256):
                _, sync_error = attempt(
                    _sync_experiment,
                    transport,
                    job,
                    retained_roots,
                )
                match sync_error:
                    case str() as detail:
                        _write_controller_state(
                            paths,
                            job,
                            "terminal_artifact_retry",
                            detail,
                        )
                        time.sleep(min(interval, 1.0))
                        continue
                    case None:
                        pass
                try:
                    manifest, manifest_sha256 = _retain_final(
                        job,
                        paths,
                        expected_manifest_sha256,
                        telemetry_signature,
                        command,
                        arguments.expected_machine_id,
                    )
                except Exception as error:
                    _write_controller_state(
                        paths,
                        job,
                        "invalid_retained_evidence",
                        f"{type(error).__name__}: {error}",
                    )
                    raise
                _, acknowledgement_error = attempt(
                    acknowledge_retention,
                    transport,
                    job,
                    manifest_sha256,
                )
                match acknowledgement_error:
                    case str() as detail:
                        _write_controller_state(
                            paths,
                            job,
                            "acknowledgement_retry",
                            detail,
                        )
                        time.sleep(min(interval, 1.0))
                        continue
                    case None:
                        return manifest.producer_returncode
            case ExitedJob():
                return _local_receipt_returncode(
                    paths,
                    job,
                    command,
                    arguments.expected_machine_id,
                )
            case LostJob():
                _retain_lost_state(
                    transport,
                    job,
                    paths,
                    telemetry_signature,
                    "lost_without_receipt",
                )
                raise RuntimeError(
                    f"remote run {job.name} was lost without a Mac receipt"
                )
            case AbsentJob():
                _retain_lost_state(
                    transport,
                    job,
                    paths,
                    telemetry_signature,
                    "absent_after_launch",
                )
                raise RuntimeError(
                    f"remote run {job.name} disappeared before receipt"
                )
            case UnknownJob(detail):
                _write_controller_state(
                    paths,
                    job,
                    "state_retry",
                    detail,
                )
                time.sleep(min(interval, 1.0))


def _recover_controller(
    arguments: argparse.Namespace,
    paths: ExperimentPaths,
) -> int:
    """Retain one completed producer after controller-side receipt repair.

    Recovery never launches or resumes workload execution.  The caller names
    the original source revision and invocation digest; the current committed
    controller recomputes that digest from the unchanged configuration and
    command before attaching to the producer's awaiting-retention state.
    """

    _admit_controller_renderer()
    local_repository = local_repository_state(ROOT)
    match local_repository.status:
        case "":
            pass
        case status:
            raise RuntimeError(
                "remote receipt recovery requires a committed local "
                f"worktree:\n{status}"
            )
    source_revision = str(arguments.source_revision)
    invocation_sha256 = str(arguments.invocation_sha256)
    command = _controller_command(
        paths,
        arguments.cuda_visible_device,
    )
    expected_invocation_sha256 = _invocation_sha256(
        paths,
        source_revision,
        command,
    )
    match invocation_sha256 == expected_invocation_sha256:
        case True:
            pass
        case False:
            raise ValueError(
                "receipt recovery invocation does not match the declared "
                "source revision, configuration, and command: "
                f"{invocation_sha256!r} != "
                f"{expected_invocation_sha256!r}"
            )
    transport = resolve_transport(
        arguments.transport,
        expected_identity=arguments.expected_machine_id,
        island=arguments.island,
    )
    job = RemoteJob(
        arguments.island,
        f"{paths.name}-{invocation_sha256[:16]}",
        arguments.remote_project_directory,
        tuple(root.as_posix() for root in paths.retained_roots),
        invocation_sha256,
        source_revision,
        RETENTION_LEASE_TIMEOUT_SECONDS,
    )
    match job_state(transport, job):
        case AwaitingRetentionJob(expected_manifest_sha256):
            _sync_experiment(
                transport,
                job,
                paths.retained_roots,
            )
            manifest, manifest_sha256 = _retain_final(
                job,
                paths,
                expected_manifest_sha256,
                None,
                command,
                arguments.expected_machine_id,
            )
            acknowledge_retention(
                transport,
                job,
                manifest_sha256,
            )
            return manifest.producer_returncode
        case ExitedJob():
            return _local_receipt_returncode(
                paths,
                job,
                command,
                arguments.expected_machine_id,
            )
        case state:
            raise RuntimeError(
                "receipt recovery requires a completed producer awaiting "
                f"retention or an already retained job, received {state!r}"
            )


def _add_controller_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("configuration", type=Path)
    command.add_argument("--island", required=True)
    command.add_argument("--transport", action="append", required=True)
    command.add_argument("--expected-machine-id", required=True)
    command.add_argument("--remote-project-directory", required=True)
    command.add_argument("--cuda-visible-device", default="0")
    command.add_argument("--interval-seconds", type=float, default=1.0)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="operation", required=True)
    _add_controller_arguments(commands.add_parser("run"))
    recover = commands.add_parser("recover")
    _add_controller_arguments(recover)
    recover.add_argument("--source-revision", required=True)
    recover.add_argument("--invocation-sha256", required=True)
    produce = commands.add_parser("produce")
    produce.add_argument("--job-directory", required=True)
    produce.add_argument("--invocation-sha256", required=True)
    produce.add_argument("--source-revision", required=True)
    produce.add_argument("--lease-timeout-seconds", type=float, required=True)
    produce.add_argument("--retained-root", action="append", required=True)
    produce.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    match arguments.operation:
        case "run":
            raise SystemExit(
                _run_controller(
                    arguments,
                    _experiment_paths(
                        load_configuration(arguments.configuration)
                    ),
                )
            )
        case "recover":
            raise SystemExit(
                _recover_controller(
                    arguments,
                    _experiment_paths(
                        load_configuration(arguments.configuration)
                    ),
                )
            )
        case "produce":
            raise SystemExit(_produce(arguments))


match __name__:
    case "__main__":
        main()
    case _:
        pass
