"""Run a task-basis experiment whose figures are durably received on the Mac.

The controller continuously mirrors the configured repository-relative run
and presentation roots.  The remote producer publishes its terminal manifest
and exits independently; controller receipt and verification never govern the
accelerator workload's lifetime.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import LoadedConfiguration, load_configuration
from codec.repository_paths import repository_reference
from src.artifact_publication import (
    file_sha256,
    write_json_atomic,
    write_text_atomic,
)
from codec.task_basis_evidence_receipt import task_basis_evidence_references
from codec.task_basis_checkpoint_state import (
    TaskBasisCheckpointPolicy,
    task_basis_checkpoint_policy,
    task_basis_telemetry_record_format,
)
from src.data.immutable_artifact_identity import canonical_json_sha256
from src.literal_json import literal_json_loads
from tools.remote_session import (
    AbsentJob,
    ExitedJob,
    IslandUnreachable,
    LostJob,
    PROJECT_PYTHON,
    RemoteJob,
    RemoteRepositoryState,
    RemoteStateTransportError,
    RunningJob,
    UnknownJob,
    job_state,
    local_repository_state,
    remote_repository_state,
    remote_retained_files,
    resolve_transport,
    ssh_rsh_option,
    start_detached,
)


MANIFEST_SCHEMA = "attn-demo.remote-artifact-manifest/v1"
RECEIPT_SCHEMA = "attn-demo.local-artifact-receipt/v1"
_WORKLOAD_TOOL = "tools/run_sit_task_basis_training.py"


class ArtifactTransportError(RuntimeError):
    """A remote artifact copy failed and may be retried."""


def _retry_detail(
    error: (
        IslandUnreachable
        | ArtifactTransportError
        | RemoteStateTransportError
    ),
) -> str:
    return f"{type(error).__name__}: {error}"[:300]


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


def _require_exact_mapping(
    value: object,
    fields: tuple[str, ...],
    *,
    scope: str,
    schema: str | None = None,
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"unsupported {scope}: {value!r}")
    expected = set(fields) | ({"schema"} if schema is not None else set())
    if set(value) != expected:
        raise TypeError(f"unsupported {scope}: {value!r}")
    if schema is not None and value["schema"] != schema:
        raise TypeError(f"unsupported {scope}: {value!r}")
    return value


def _require_exact_str(value: object, scope: str) -> str:
    if type(value) is not str:
        raise TypeError(f"unsupported {scope}: {value!r}")
    return value


def _require_exact_int(value: object, scope: str) -> int:
    if type(value) is not int:
        raise TypeError(f"unsupported {scope}: {value!r}")
    return value


def _require_str_tuple(value: object, scope: str) -> tuple[str, ...]:
    if type(value) is not list or not all(type(item) is str for item in value):
        raise TypeError(f"unsupported {scope}: {value!r}")
    return tuple(value)


def _to_json_product(value: object) -> object:
    if hasattr(value, "_asdict"):
        return {k: _to_json_product(v) for k, v in value._asdict().items()}
    if isinstance(value, tuple):
        return [_to_json_product(item) for item in value]
    return value


def _schema_mapping(product: NamedTuple, schema: str) -> dict[str, object]:
    return {"schema": schema, **_to_json_product(product)}


def _artifact_digest_from_mapping(value: object) -> ArtifactDigest:
    mapping = _require_exact_mapping(value, ArtifactDigest._fields, scope="artifact digest")
    return ArtifactDigest(
        _require_exact_str(mapping["path"], "artifact digest path"),
        _require_exact_int(mapping["size"], "artifact digest size"),
        _require_exact_str(mapping["sha256"], "artifact digest sha256"),
    )


def _manifest_from_mapping(value: object) -> RemoteArtifactManifest:
    """Parse the sole exact remote artifact-manifest schema."""

    mapping = _require_exact_mapping(
        value,
        RemoteArtifactManifest._fields,
        scope="remote artifact manifest",
        schema=MANIFEST_SCHEMA,
    )
    if type(mapping["artifacts"]) is not list:
        raise TypeError(f"unsupported remote artifact manifest: {value!r}")
    return RemoteArtifactManifest(
        generated_at=_require_exact_str(mapping["generated_at"], "manifest generated_at"),
        job_directory=_require_exact_str(mapping["job_directory"], "manifest job_directory"),
        source_revision=_require_exact_str(mapping["source_revision"], "manifest source_revision"),
        source_worktree_status=_require_exact_str(mapping["source_worktree_status"], "manifest source_worktree_status"),
        machine_identity=_require_exact_str(mapping["machine_identity"], "manifest machine_identity"),
        invocation_sha256=_require_exact_str(mapping["invocation_sha256"], "manifest invocation_sha256"),
        command=_require_str_tuple(mapping["command"], "manifest command"),
        producer_returncode=_require_exact_int(mapping["producer_returncode"], "manifest producer_returncode"),
        retained_roots=_require_str_tuple(mapping["retained_roots"], "manifest retained_roots"),
        artifacts=tuple(_artifact_digest_from_mapping(item) for item in mapping["artifacts"]),
    )


def _manifest_product_mapping(
    manifest: RemoteArtifactManifest,
) -> dict[str, object]:
    return _schema_mapping(manifest, MANIFEST_SCHEMA)


def _retained_mapping_from_mapping(value: object) -> RetainedMapping:
    mapping = _require_exact_mapping(value, RetainedMapping._fields, scope="retained mapping")
    return RetainedMapping(
        _require_exact_str(mapping["remote"], "retained mapping remote"),
        _require_exact_str(mapping["local"], "retained mapping local"),
    )


def _receipt_from_mapping(value: object) -> LocalArtifactReceipt:
    """Parse the sole exact Mac-side terminal receipt schema."""

    mapping = _require_exact_mapping(
        value,
        LocalArtifactReceipt._fields,
        scope="local retention receipt",
        schema=RECEIPT_SCHEMA,
    )
    if (
        type(mapping["controller_artifacts"]) is not list
        or type(mapping["retained_mappings"]) is not list
    ):
        raise TypeError(f"unsupported local retention receipt: {value!r}")
    return LocalArtifactReceipt(
        status=_require_exact_str(mapping["status"], "receipt status"),
        received_at=_require_exact_str(mapping["received_at"], "receipt received_at"),
        island=_require_exact_str(mapping["island"], "receipt island"),
        run_name=_require_exact_str(mapping["run_name"], "receipt run_name"),
        machine_identity=_require_exact_str(mapping["machine_identity"], "receipt machine_identity"),
        invocation_sha256=_require_exact_str(mapping["invocation_sha256"], "receipt invocation_sha256"),
        source_revision=_require_exact_str(mapping["source_revision"], "receipt source_revision"),
        configuration=_require_exact_str(mapping["configuration"], "receipt configuration"),
        manifest_sha256=_require_exact_str(mapping["manifest_sha256"], "receipt manifest_sha256"),
        producer_returncode=_require_exact_int(mapping["producer_returncode"], "receipt producer_returncode"),
        artifact_count=_require_exact_int(mapping["artifact_count"], "receipt artifact_count"),
        controller_artifacts=tuple(
            _artifact_digest_from_mapping(artifact)
            for artifact in mapping["controller_artifacts"]
        ),
        retained_mappings=tuple(
            _retained_mapping_from_mapping(item)
            for item in mapping["retained_mappings"]
        ),
    )


def _receipt_mapping(receipt: LocalArtifactReceipt) -> dict[str, object]:
    return _schema_mapping(receipt, RECEIPT_SCHEMA)


def _repository_relative_path(reference: str | Path) -> Path:
    path = Path(reference)
    match (path.is_absolute(), ".." in path.parts, path.parts):
        case (False, False, (_first, *_remaining)):
            return Path(repository_reference(ROOT / path))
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
            "checkpoint": {"directory": str() as checkpoint},
            "telemetry": {"path": str() as telemetry},
            "presentation": {
                "output_directory": str() as presentation,
            },
        }:
            pass
        case malformed:
            raise TypeError(
                "experiment lacks literal output mappings: "
                f"{malformed!r}"
            )
    training_policy = task_basis_checkpoint_policy(configuration)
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
        training_policy,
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
    return canonical_json_sha256(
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
        }
    )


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
    source_repository: RemoteRepositoryState,
) -> RemoteArtifactManifest:
    machine_identity = Path("/etc/machine-id").read_text().strip()
    job_artifacts = (
        ROOT / job_directory / "workload.log",
        ROOT / job_directory / "producer_exit",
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
        source_repository.revision,
        source_repository.status,
        machine_identity,
        invocation_sha256,
        command,
        returncode,
        tuple(root.as_posix() for root in roots),
        artifacts,
    )


def _workload_command(arguments: Sequence[str]) -> tuple[str, ...]:
    match tuple(arguments):
        case ("--", *command):
            return tuple(command)
        case command:
            return tuple(command)


def _produce(arguments: argparse.Namespace) -> int:
    job_directory = _repository_relative_path(arguments.job_directory)
    roots = tuple(
        _repository_relative_path(reference)
        for reference in arguments.retained_root
    )
    job_path = ROOT / job_directory
    job_path.mkdir(parents=True, exist_ok=True)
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
    match (
        repository.revision == arguments.source_revision,
        repository.status,
        preexisting,
    ):
        case (True, "", ()):
            returncode = subprocess.run(
                command,
                cwd=ROOT,
            ).returncode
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
        repository,
    )
    manifest_payload = (
        json.dumps(_manifest_product_mapping(manifest), indent=2, sort_keys=True)
        + "\n"
    )
    manifest_path = job_path / "artifact_manifest.json"
    write_text_atomic(manifest_path, manifest_payload)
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
            ssh_rsh_option(connect_timeout=6, control_path_none=True),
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
            raise ArtifactTransportError(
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
                telemetry_record_format=task_basis_telemetry_record_format(
                    paths.training_policy
                ),
            )
            return signature


def _controller_command(
    paths: ExperimentPaths,
    cuda_visible_device: str,
    profile_cuda: bool,
) -> tuple[str, ...]:
    profiler = (
        (
            "nsys", "profile", "--trace=cuda,nvtx", "--sample=none",
            "--cpuctxsw=none",
            f"--output={paths.checkpoint_directory.as_posix()}/cuda_profile",
        )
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
    )
    match all(path in artifact_paths for path in job_artifacts):
        case True:
            pass
        case False:
            raise FileNotFoundError(
                "manifest omits workload log or producer return code"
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
    digest = file_sha256(manifest_path)
    payload = manifest_path.read_bytes()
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
    sync_error = None
    try:
        _sync_experiment(transport, job, paths.retained_roots)
    except ArtifactTransportError as error:
        sync_error = _retry_detail(error)
    _publish_live_overview(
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


def _receive_exited_returncode(
    transport: str,
    paths: ExperimentPaths,
    job: RemoteJob,
    command: tuple[str, ...],
    expected_machine_identity: str,
    telemetry_signature: tuple[int, int] | None,
) -> int:
    """Verify an existing receipt or independently receive an exited producer."""

    receipt_path = _controller_publication_path(paths, "retention_receipt.json")
    match receipt_path.is_file():
        case True:
            return _local_receipt_returncode(
                paths,
                job,
                command,
                expected_machine_identity,
            )
        case False:
            _sync_experiment(transport, job, paths.retained_roots)
            manifest, _ = _retain_final(
                job,
                paths,
                None,
                telemetry_signature,
                command,
                expected_machine_identity,
            )
            return manifest.producer_returncode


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
        arguments.profile_cuda,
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
        case ExitedJob():
            return _receive_exited_returncode(
                transport,
                paths,
                job,
                command,
                arguments.expected_machine_id,
                None,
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
        try:
            transport = resolve_transport(
                arguments.transport,
                expected_identity=arguments.expected_machine_id,
                island=arguments.island,
            )
        except IslandUnreachable as error:
            _write_controller_state(
                paths,
                job,
                "transport_retry",
                _retry_detail(error),
            )
            time.sleep(min(interval, 1.0))
            continue
        try:
            state = job_state(transport, job)
        except RemoteStateTransportError as error:
            _write_controller_state(
                paths,
                job,
                "state_transport_retry",
                _retry_detail(error),
            )
            time.sleep(min(interval, 1.0))
            continue
        match state:
            case RunningJob():
                try:
                    _sync_experiment(
                        transport,
                        job,
                        retained_roots,
                    )
                except ArtifactTransportError as error:
                    _write_controller_state(
                        paths,
                        job,
                        "artifact_retry",
                        _retry_detail(error),
                    )
                    time.sleep(min(interval, 1.0))
                    continue
                telemetry_signature = _publish_live_overview(
                    paths,
                    telemetry_signature,
                    job.invocation_sha256,
                )
                time.sleep(min(interval, 1.0))
            case ExitedJob():
                try:
                    return _receive_exited_returncode(
                        transport,
                        paths,
                        job,
                        command,
                        arguments.expected_machine_id,
                        telemetry_signature,
                    )
                except ArtifactTransportError as error:
                    _write_controller_state(
                        paths,
                        job,
                        "terminal_artifact_retry",
                        _retry_detail(error),
                    )
                    time.sleep(min(interval, 1.0))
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
                raise RuntimeError(
                    f"remote state protocol is malformed: {detail}"
                )


def _recover_controller(
    arguments: argparse.Namespace,
    paths: ExperimentPaths,
) -> int:
    """Receive one exited producer after controller-side receipt repair.

    Recovery never launches or resumes workload execution.  The caller names
    the original source revision and invocation digest; the current committed
    controller recomputes that digest from the unchanged configuration and
    command before receiving its published manifest.
    """

    _admit_controller_renderer()
    source_revision = str(arguments.source_revision)
    invocation_sha256 = str(arguments.invocation_sha256)
    command = _controller_command(
        paths,
        arguments.cuda_visible_device,
        arguments.profile_cuda,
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
    )
    match job_state(transport, job):
        case ExitedJob():
            return _receive_exited_returncode(
                transport,
                paths,
                job,
                command,
                arguments.expected_machine_id,
                None,
            )
        case state:
            raise RuntimeError(
                "receipt recovery requires an exited producer, received "
                f"{state!r}"
            )


def _add_controller_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("configuration", type=Path)
    command.add_argument("--island", required=True)
    command.add_argument("--transport", action="append", required=True)
    command.add_argument("--expected-machine-id", required=True)
    command.add_argument("--remote-project-directory", required=True)
    command.add_argument("--cuda-visible-device", default="0")
    command.add_argument("--profile-cuda", action="store_true")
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
