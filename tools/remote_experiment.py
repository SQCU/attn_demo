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
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from typing import NamedTuple, TypeAlias


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import load_configuration
from codec.production_autoembedding_binding import (
    CHECKPOINT_NAMES as PRODUCTION_AUTOEMBEDDING_CHECKPOINT_NAMES,
    ProductionAutoembeddingCheckpointBinding,
    ProductionAutoembeddingEvidenceReference,
)
from codec.task_basis_evidence_receipt import task_basis_evidence_references
from codec.task_basis_training_contract import (
    task_basis_training_contract,
    task_basis_training_contract_sha256,
)
from tools.direct_style import attempt, write_json_atomic, write_text_atomic
from tools.remote_session import (
    AbsentJob,
    AwaitingRetentionJob,
    ExitedJob,
    LostJob,
    ReadOnlyInputArtifact,
    ReadOnlyInputStaging,
    RemoteJob,
    RemoteRepositoryState,
    RunningJob,
    UnknownJob,
    acknowledge_retention,
    job_state,
    remote_repository_state,
    remote_retained_entries,
    remote_retained_files,
    read_only_input_mapping,
    renew_retention_lease,
    resolve_transport,
    start_detached,
    stage_read_only_input_artifacts,
    verify_read_only_input_artifacts,
)


MANIFEST_SCHEMA = "attn-demo.remote-artifact-manifest/v1"
RECEIPT_SCHEMA = "attn-demo.local-artifact-receipt/v1"
RETENTION_CONTRACT_SCHEMA = "attn-demo.retention-contract/v1"
RETENTION_LEASE_TIMEOUT_SECONDS = 30.0
RETENTION_LEASE_EXPIRED = 123
PRODUCTION_AUTOEMBEDDING_RECEIPT_SCHEMA = (
    "attn-demo.production-autoembedding-local-receipt/v1"
)
COEFFICIENT_POPULATION_RECEIPT_SCHEMA = (
    "attn-demo.coefficient-resolution-band-population-local-receipt/v1"
)
COEFFICIENT_POPULATION_FORMAT = (
    "coefficient_resolution_band_population_v3_root_mean_square"
)
COEFFICIENT_POPULATION_RECEIPT_FILENAME = (
    "coefficient_resolution_band_population.json"
)
COEFFICIENT_POPULATION_FIGURE_FILENAME = (
    "coefficient_resolution_band_population.svg"
)


class ExperimentPaths(NamedTuple):
    name: str
    configuration: Path
    configuration_reference: Path
    checkpoint_directory: Path
    telemetry: Path
    presentation_directory: Path
    retained_roots: tuple[Path, ...]
    configuration_payload: str
    presentation: Mapping[str, object]


class ProductionAutoembeddingPaths(NamedTuple):
    name: str
    configuration_reference: Path
    checkpoint_directory: Path
    presentation_directory: Path
    output_directory: Path
    configuration_payload: str
    member_names: tuple[str, ...]
    training_contract_sha256: str
    autoembedding_contract: Mapping[str, object]
    autoembedding_contract_sha256: str


class ProductionAutoembeddingInputs(NamedTuple):
    stagings: tuple[ReadOnlyInputStaging, ...]
    artifacts: tuple[ReadOnlyInputArtifact, ...]
    evidence_bindings: tuple[ProductionAutoembeddingCheckpointBinding, ...]


class CoefficientPopulationPaths(NamedTuple):
    name: str
    configuration_reference: Path
    presentation_directory: Path
    configuration_payload: str


class TrainingControllerCase(NamedTuple):
    paths: ExperimentPaths


class ProductionAutoembeddingControllerCase(NamedTuple):
    paths: ProductionAutoembeddingPaths
    inputs: ProductionAutoembeddingInputs


class CoefficientPopulationControllerCase(NamedTuple):
    paths: CoefficientPopulationPaths


ControllerCase: TypeAlias = (
    TrainingControllerCase
    | ProductionAutoembeddingControllerCase
    | CoefficientPopulationControllerCase
)


class ArtifactDigest(NamedTuple):
    path: str
    size: int
    sha256: str


class TrainingEvidenceClosure(NamedTuple):
    controller_artifacts: tuple[ArtifactDigest, ...]


class ProductionAutoembeddingEvidenceClosure(NamedTuple):
    evidence_artifacts: tuple[ProductionAutoembeddingEvidenceReference, ...]


class CoefficientPopulationEvidenceClosure(NamedTuple):
    evidence_artifacts: tuple[ArtifactDigest, ...]


EvidenceClosure: TypeAlias = (
    TrainingEvidenceClosure
    | ProductionAutoembeddingEvidenceClosure
    | CoefficientPopulationEvidenceClosure
)


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            block = source.read(1024 * 1024)
            match block:
                case b"":
                    return digest.hexdigest()
                case _:
                    digest.update(block)


def _repository_state() -> RemoteRepositoryState:
    revision = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ("git", "status", "--porcelain", "--untracked-files=normal"),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return RemoteRepositoryState(revision, status)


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


def _experiment_paths(configuration_path: Path) -> ExperimentPaths:
    configuration_path = configuration_path.expanduser().resolve()
    configuration_reference = configuration_path.relative_to(ROOT)
    configuration = load_configuration(configuration_path)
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
                f"experiment lacks literal output mappings: {malformed!r}"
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
    configuration_payload = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
    )
    return ExperimentPaths(
        name,
        configuration_path,
        configuration_reference,
        checkpoint_path,
        telemetry_path,
        presentation_path,
        retained_roots,
        configuration_payload,
        json.loads(configuration_payload)["presentation"],
    )


def _production_autoembedding_paths(
    training: ExperimentPaths,
) -> ProductionAutoembeddingPaths:
    from codec.production_autoembedding_contract import (
        production_autoembedding_contract,
        production_autoembedding_contract_sha256,
    )

    configuration = load_configuration(training.configuration)
    match configuration:
        case {
            "task_basis_source_members": Mapping() as members,
            "production_autoembedding": {
                "runtime_deployment": str() as deployment_reference,
            },
        }:
            pass
        case malformed:
            raise TypeError(
                "original training configuration lacks the production-"
                f"autoembedding contract: {malformed!r}"
            )
    member_names = []
    for member_name in members:
        match member_name:
            case str() as retained_name:
                member_names.append(retained_name)
            case malformed:
                raise TypeError(
                    "task-basis source member name is not text: "
                    f"{malformed!r}"
                )
    match tuple(member_names):
        case (_first, _second, _third, _fourth):
            pass
        case malformed:
            raise ValueError(
                "production autoembedding requires exactly four configured "
                f"members: {malformed!r}"
            )
    contract = task_basis_training_contract(configuration)
    deployment = load_configuration(ROOT / deployment_reference)
    autoembedding_contract = production_autoembedding_contract(
        configuration,
        deployment_reference,
        deployment,
    )
    output_directory = (
        training.presentation_directory / "production_autoembedding"
    )
    return ProductionAutoembeddingPaths(
        name=training.name,
        configuration_reference=training.configuration_reference,
        checkpoint_directory=training.checkpoint_directory,
        presentation_directory=training.presentation_directory,
        output_directory=output_directory,
        configuration_payload=training.configuration_payload,
        member_names=tuple(member_names),
        training_contract_sha256=task_basis_training_contract_sha256(
            contract
        ),
        autoembedding_contract=autoembedding_contract,
        autoembedding_contract_sha256=(
            production_autoembedding_contract_sha256(autoembedding_contract)
        ),
    )


def _coefficient_population_paths(
    configuration_path: Path,
    output_directory: str | Path,
) -> CoefficientPopulationPaths:
    configuration_path = configuration_path.expanduser().resolve()
    configuration_reference = configuration_path.relative_to(ROOT)
    configuration = load_configuration(configuration_path)
    match configuration:
        case {"name": str() as name}:
            pass
        case malformed:
            raise TypeError(
                "coefficient-population configuration lacks a literal name: "
                f"{malformed!r}"
            )
    match re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        case None:
            raise ValueError(
                "coefficient-population configuration name is not a "
                f"path-safe identity: {name!r}"
            )
        case _:
            pass
    presentation_directory = _require_prefix(
        _repository_relative_path(output_directory),
        ("figures", "data_evidence"),
    )
    match len(presentation_directory.parts) > 2:
        case True:
            pass
        case False:
            raise ValueError(
                "coefficient-population output may not be the shared "
                "figures/data_evidence root"
            )
    configuration_payload = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
    )
    return CoefficientPopulationPaths(
        name,
        configuration_reference,
        presentation_directory,
        configuration_payload,
    )


def _production_autoembedding_inputs(
    paths: ProductionAutoembeddingPaths,
) -> ProductionAutoembeddingInputs:
    local_inputs = []
    for checkpoint_name in PRODUCTION_AUTOEMBEDDING_CHECKPOINT_NAMES:
        reference = paths.checkpoint_directory / f"{checkpoint_name}.pt"
        checkpoint_path = ROOT / reference
        match (checkpoint_path.is_file(), checkpoint_path.is_symlink()):
            case (True, False):
                size = checkpoint_path.stat().st_size
            case state:
                raise FileNotFoundError(
                    "production-autoembedding checkpoint is not one ordinary "
                    f"Mac file: {reference} {state!r}"
                )
        match size > 0:
            case True:
                local_inputs.append(
                    (
                        checkpoint_name,
                        reference,
                        size,
                        _sha256_path(checkpoint_path),
                    )
                )
            case False:
                raise ValueError(
                    f"production-autoembedding checkpoint is empty: {reference}"
                )
    match (
        len({reference for _, reference, _, _ in local_inputs}) == 3,
        len({sha256 for _, _, _, sha256 in local_inputs}) == 3,
    ):
        case (True, True):
            pass
        case uniqueness:
            raise ValueError(
                "production-autoembedding checkpoints must have distinct Mac "
                f"paths and byte digests: {uniqueness!r}"
            )
    identity_payload = json.dumps(
        {
            "training_configuration": (
                paths.configuration_reference.as_posix()
            ),
            "training_contract_sha256": paths.training_contract_sha256,
            "production_autoembedding_contract": (
                paths.autoembedding_contract
            ),
            "production_autoembedding_contract_sha256": (
                paths.autoembedding_contract_sha256
            ),
            "checkpoints": [
                (checkpoint, reference.as_posix(), size, sha256)
                for checkpoint, reference, size, sha256 in local_inputs
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    identity = hashlib.sha256(identity_payload.encode()).hexdigest()
    remote_input_root = (
        Path("runs")
        / "remote_experiment_inputs"
        / f"{paths.name}-production-autoembedding-{identity[:16]}"
    )
    artifacts = tuple(
        ReadOnlyInputArtifact(
            checkpoint,
            (remote_input_root / f"{checkpoint}.pt.input").as_posix(),
            size,
            sha256,
        )
        for checkpoint, _reference, size, sha256 in local_inputs
    )
    stagings = tuple(
        ReadOnlyInputStaging(reference.as_posix(), artifact)
        for (_checkpoint, reference, _size, _sha256), artifact in zip(
            local_inputs,
            artifacts,
            strict=True,
        )
    )
    evidence_bindings = tuple(
        ProductionAutoembeddingCheckpointBinding(
            artifact.label,
            Path(artifact.path),
            artifact.size,
            artifact.sha256,
        )
        for artifact in artifacts
    )
    return ProductionAutoembeddingInputs(
        stagings,
        artifacts,
        evidence_bindings,
    )


def _invocation_sha256(
    paths: ExperimentPaths,
    source_revision: str,
    command: tuple[str, ...],
) -> str:
    payload = json.dumps(
        {
            "source_revision": source_revision,
            "configuration_reference": paths.configuration_reference.as_posix(),
            "configuration": paths.configuration_payload,
            "command": list(command),
            "retained_roots": [
                root.as_posix() for root in paths.retained_roots
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _production_autoembedding_invocation_sha256(
    paths: ProductionAutoembeddingPaths,
    source_revision: str,
    command: tuple[str, ...],
    inputs: ProductionAutoembeddingInputs,
) -> str:
    payload = json.dumps(
        {
            "source_revision": source_revision,
            "configuration_reference": (
                paths.configuration_reference.as_posix()
            ),
            "configuration": paths.configuration_payload,
            "training_contract_sha256": paths.training_contract_sha256,
            "production_autoembedding_contract": (
                paths.autoembedding_contract
            ),
            "production_autoembedding_contract_sha256": (
                paths.autoembedding_contract_sha256
            ),
            "command": list(command),
            "retained_roots": [paths.output_directory.as_posix()],
            "input_artifacts": [
                read_only_input_mapping(artifact)
                for artifact in inputs.artifacts
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _coefficient_population_invocation_sha256(
    paths: CoefficientPopulationPaths,
    source_revision: str,
    command: tuple[str, ...],
) -> str:
    payload = json.dumps(
        {
            "source_revision": source_revision,
            "configuration_reference": (
                paths.configuration_reference.as_posix()
            ),
            "configuration": paths.configuration_payload,
            "command": list(command),
            "retained_roots": [
                paths.presentation_directory.as_posix()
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


def _retained_entries(root: Path) -> tuple[Path, ...]:
    match (root.exists(), root.is_symlink(), root.is_dir()):
        case (False, False, False):
            return ()
        case (True, False, True):
            return tuple(sorted(root.rglob("*")))
        case _:
            return (root,)


def _artifact_digests(roots: Sequence[Path]) -> tuple[ArtifactDigest, ...]:
    return tuple(
        ArtifactDigest(
            path.relative_to(ROOT).as_posix(),
            path.stat().st_size,
            _sha256_path(path),
        )
        for root in roots
        for path in _artifact_paths(ROOT / root)
    )


def _manifest_mapping(
    job_directory: Path,
    roots: tuple[Path, ...],
    command: tuple[str, ...],
    returncode: int,
    invocation_sha256: str,
    input_artifacts: tuple[ReadOnlyInputArtifact, ...] = (),
) -> dict[str, object]:
    repository = _repository_state()
    machine_identity = Path("/etc/machine-id").read_text().strip()
    job_artifacts = (
        ROOT / job_directory / "workload.log",
        ROOT / job_directory / "producer_exit",
        ROOT / job_directory / "retention_contract.json",
    )
    artifacts = (
        *_artifact_digests(roots),
        *(
            ArtifactDigest(
                path.relative_to(ROOT).as_posix(),
                path.stat().st_size,
                _sha256_path(path),
            )
            for path in job_artifacts
        ),
    )
    mapping = {
        "schema": MANIFEST_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "job_directory": job_directory.as_posix(),
        "source_revision": repository.revision,
        "source_worktree_status": repository.status,
        "machine_identity": machine_identity,
        "invocation_sha256": invocation_sha256,
        "command": list(command),
        "producer_returncode": returncode,
        "retained_roots": [root.as_posix() for root in roots],
        "artifacts": [
            {
                "path": artifact.path,
                "size": artifact.size,
                "sha256": artifact.sha256,
            }
            for artifact in artifacts
        ],
    }
    match input_artifacts:
        case ():
            return mapping
        case retained_inputs:
            return mapping | {
                "input_artifacts": [
                    read_only_input_mapping(artifact)
                    for artifact in retained_inputs
                ]
            }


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


def _producer_command(arguments: Sequence[str]) -> tuple[str, ...]:
    match tuple(arguments):
        case ("--", *command):
            return tuple(command)
        case command:
            return tuple(command)


def _input_artifact(argument: str) -> ReadOnlyInputArtifact:
    values = json.loads(argument)
    match values:
        case {
            "label": str() as label,
            "path": str() as reference,
            "size": int() as size,
            "sha256": str() as sha256,
        }:
            pass
        case malformed:
            raise TypeError(
                f"read-only input descriptor is malformed: {malformed!r}"
            )
    match (
        set(values) == {"label", "path", "size", "sha256"},
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label) is not None,
        size > 0,
        re.fullmatch(r"[0-9a-f]{64}", sha256) is not None,
    ):
        case (True, True, True, True):
            path = _require_prefix(
                _repository_relative_path(reference),
                ("runs", "remote_experiment_inputs"),
            )
            return ReadOnlyInputArtifact(
                label,
                path.as_posix(),
                size,
                sha256,
            )
        case malformed:
            raise ValueError(
                f"read-only input descriptor is not finite: {malformed!r}"
            )


def _input_artifacts(
    arguments: Sequence[str],
) -> tuple[ReadOnlyInputArtifact, ...]:
    retained = tuple(_input_artifact(argument) for argument in arguments)
    match (
        len({artifact.label for artifact in retained}) == len(retained),
        len({artifact.path for artifact in retained}) == len(retained),
    ):
        case (True, True):
            return retained
        case uniqueness:
            raise ValueError(
                "read-only input labels and paths must be unique: "
                f"{uniqueness!r}"
            )


def _input_artifact_problems(
    job_directory: Path,
    roots: Sequence[Path],
    artifacts: Sequence[ReadOnlyInputArtifact],
) -> tuple[tuple[str, object], ...]:
    problems = []
    for artifact in artifacts:
        reference = _repository_relative_path(artifact.path)
        match (
            reference.is_relative_to(job_directory),
            any(reference.is_relative_to(root) for root in roots),
        ):
            case (False, False):
                pass
            case overlap:
                problems.append((artifact.label, ("output_overlap", overlap)))
                continue
        path = ROOT / reference
        match (path.is_file(), path.is_symlink()):
            case (True, False):
                received = (
                    path.stat().st_mode & 0o777,
                    path.stat().st_size,
                    _sha256_path(path),
                )
                match received == (0o444, artifact.size, artifact.sha256):
                    case True:
                        pass
                    case False:
                        problems.append((artifact.label, received))
            case state:
                problems.append((artifact.label, state))
    return tuple(problems)


def _retention_contract_mapping(
    arguments: argparse.Namespace,
    job_directory: Path,
    lease_timeout_seconds: float,
    input_artifacts: tuple[ReadOnlyInputArtifact, ...],
) -> dict[str, object]:
    mapping = {
        "schema": RETENTION_CONTRACT_SCHEMA,
        "invocation_sha256": arguments.invocation_sha256,
        "job_directory": job_directory.as_posix(),
        "source_revision": arguments.source_revision,
        "lease_timeout_seconds": lease_timeout_seconds,
    }
    match input_artifacts:
        case ():
            return mapping
        case retained_inputs:
            return mapping | {
                "input_artifacts": [
                    read_only_input_mapping(artifact)
                    for artifact in retained_inputs
                ]
            }


def _produce(arguments: argparse.Namespace) -> int:
    job_directory = _repository_relative_path(arguments.job_directory)
    roots = tuple(
        _repository_relative_path(reference)
        for reference in arguments.retained_root
    )
    input_artifacts = _input_artifacts(arguments.input_artifact)
    job_path = ROOT / job_directory
    job_path.mkdir(parents=True, exist_ok=True)
    lease_timeout_seconds = float(arguments.lease_timeout_seconds)
    match lease_timeout_seconds > 0.0:
        case True:
            pass
        case False:
            raise ValueError("retention lease timeout must be positive")
    command = _producer_command(arguments.command)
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
    input_problems = _input_artifact_problems(
        job_directory,
        roots,
        input_artifacts,
    )
    repository = _repository_state()
    write_json_atomic(
        job_path / "retention_contract.json",
        _retention_contract_mapping(
            arguments,
            job_directory,
            lease_timeout_seconds,
            input_artifacts,
        ),
        indent=2,
    )
    match (
        repository.revision == arguments.source_revision,
        repository.status,
        preexisting,
        input_problems,
    ):
        case (True, "", (), ()):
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
        case (False, _, (), ()):
            print(
                "remote workload refused because its source revision is not "
                f"{arguments.source_revision}",
                flush=True,
            )
            returncode = 126
        case (True, status, (), ()):
            print(
                "remote workload refused because source is uncommitted:\n"
                f"{status}",
                flush=True,
            )
            returncode = 125
        case (_, _, retained, ()):
            print(
                "remote workload refused because its output mapping is not "
                f"empty: {retained!r}",
                flush=True,
            )
            returncode = 124
        case (_, _, _, problems):
            print(
                "remote workload refused because its read-only input binding "
                f"is invalid: {problems!r}",
                flush=True,
            )
            returncode = 122
    write_text_atomic(job_path / "producer_exit", f"{returncode}\n")
    manifest = _manifest_mapping(
        job_directory,
        roots,
        command,
        returncode,
        arguments.invocation_sha256,
        input_artifacts,
    )
    manifest_payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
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


def _renew_lease_during_sync(
    transport: str,
    job: RemoteJob,
    stop: threading.Event,
    errors: queue.SimpleQueue[BaseException],
) -> None:
    while not stop.wait(5.0):
        try:
            renew_retention_lease(transport, job)
        except Exception as error:
            errors.put(error)
            return


def _sync_running_experiment(
    transport: str,
    job: RemoteJob,
    retained_roots: tuple[Path, ...],
    maintain_lease: bool,
) -> None:
    match maintain_lease:
        case False:
            _sync_experiment(transport, job, retained_roots)
            return
        case True:
            renew_retention_lease(transport, job)
    stop = threading.Event()
    errors: queue.SimpleQueue[BaseException] = queue.SimpleQueue()
    heartbeat = threading.Thread(
        target=_renew_lease_during_sync,
        args=(transport, job, stop, errors),
        name=f"{job.name}-retention-lease",
    )
    heartbeat.start()
    try:
        _sync_experiment(transport, job, retained_roots)
    finally:
        stop.set()
        heartbeat.join()
    match errors.empty():
        case True:
            pass
        case False:
            raise errors.get()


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
                paths.presentation,
                invocation_sha256=invocation_sha256,
            )
            return signature


def _controller_case(arguments: argparse.Namespace) -> ControllerCase:
    match arguments.operation:
        case "run":
            return TrainingControllerCase(
                _experiment_paths(arguments.configuration)
            )
        case "production-autoembedding":
            training = _experiment_paths(arguments.configuration)
            paths = _production_autoembedding_paths(training)
            return ProductionAutoembeddingControllerCase(
                paths,
                _production_autoembedding_inputs(paths),
            )
        case "coefficient-population":
            return CoefficientPopulationControllerCase(
                _coefficient_population_paths(
                    arguments.configuration,
                    arguments.output_directory,
                )
            )
        case unsupported:
            raise ValueError(f"unsupported controller operation {unsupported!r}")


def _controller_retained_roots(
    case: ControllerCase,
) -> tuple[Path, ...]:
    match case:
        case TrainingControllerCase(paths):
            return paths.retained_roots
        case ProductionAutoembeddingControllerCase(paths, _inputs):
            return (paths.output_directory,)
        case CoefficientPopulationControllerCase(paths):
            return (paths.presentation_directory,)


def _controller_input_artifacts(
    case: ControllerCase,
) -> tuple[ReadOnlyInputArtifact, ...]:
    match case:
        case TrainingControllerCase(_paths):
            return ()
        case ProductionAutoembeddingControllerCase(_paths, inputs):
            return inputs.artifacts
        case CoefficientPopulationControllerCase(_paths):
            return ()


def _controller_input_stagings(
    case: ControllerCase,
) -> tuple[ReadOnlyInputStaging, ...]:
    match case:
        case TrainingControllerCase(_paths):
            return ()
        case ProductionAutoembeddingControllerCase(_paths, inputs):
            return inputs.stagings
        case CoefficientPopulationControllerCase(_paths):
            return ()


def _controller_command(
    case: ControllerCase,
    cuda_visible_device: str,
) -> tuple[str, ...]:
    match case:
        case TrainingControllerCase(paths):
            return (
                "env",
                f"CUDA_VISIBLE_DEVICES={cuda_visible_device}",
                "uv",
                "run",
                "--frozen",
                "--extra",
                "viz",
                "python",
                "tools/run_sit_task_basis_experiment.py",
                paths.configuration_reference.as_posix(),
            )
        case ProductionAutoembeddingControllerCase(paths, inputs):
            checkpoint_arguments = tuple(
                argument
                for artifact in inputs.artifacts
                for argument in (
                    "--checkpoint",
                    f"{artifact.label}={artifact.path}",
                )
            )
            return (
                "env",
                f"CUDA_VISIBLE_DEVICES={cuda_visible_device}",
                "uv",
                "run",
                "--frozen",
                "--extra",
                "viz",
                "python",
                "tools/eval_sit_task_basis_autoembedding_series.py",
                paths.configuration_reference.as_posix(),
                *checkpoint_arguments,
                "--output-directory",
                paths.output_directory.as_posix(),
            )
        case CoefficientPopulationControllerCase(paths):
            return (
                "env",
                f"CUDA_VISIBLE_DEVICES={cuda_visible_device}",
                "uv",
                "run",
                "--frozen",
                "python",
                "tools/measure_coefficient_resolution_band_population.py",
                "--configuration",
                paths.configuration_reference.as_posix(),
                "--device",
                "cuda:0",
                "--output-directory",
                paths.presentation_directory.as_posix(),
            )


def _controller_invocation_sha256(
    case: ControllerCase,
    source_revision: str,
    command: tuple[str, ...],
) -> str:
    match case:
        case TrainingControllerCase(paths):
            return _invocation_sha256(paths, source_revision, command)
        case ProductionAutoembeddingControllerCase(paths, inputs):
            return _production_autoembedding_invocation_sha256(
                paths,
                source_revision,
                command,
                inputs,
            )
        case CoefficientPopulationControllerCase(paths):
            return _coefficient_population_invocation_sha256(
                paths,
                source_revision,
                command,
            )


def _controller_job_name(
    case: ControllerCase,
    invocation_sha256: str,
) -> str:
    match case:
        case TrainingControllerCase(paths):
            return f"{paths.name}-{invocation_sha256[:16]}"
        case ProductionAutoembeddingControllerCase(paths, _inputs):
            return (
                f"{paths.name}-production-autoembedding-"
                f"{invocation_sha256[:16]}"
            )
        case CoefficientPopulationControllerCase(paths):
            return (
                f"{paths.name}-coefficient-population-"
                f"{invocation_sha256[:16]}"
            )


def _controller_admit_renderer(case: ControllerCase) -> None:
    match case:
        case TrainingControllerCase(_paths):
            _admit_controller_renderer()
        case ProductionAutoembeddingControllerCase(_paths, _inputs):
            pass
        case CoefficientPopulationControllerCase(_paths):
            pass


def _controller_publish_live_overview(
    case: ControllerCase,
    previous_signature: tuple[int, int] | None,
    invocation_sha256: str,
) -> tuple[int, int] | None:
    match case:
        case TrainingControllerCase(paths):
            return _publish_live_overview(
                paths,
                previous_signature,
                invocation_sha256,
            )
        case ProductionAutoembeddingControllerCase(_paths, _inputs):
            return previous_signature
        case CoefficientPopulationControllerCase(_paths):
            return previous_signature


def _controller_local_preexisting(
    case: ControllerCase,
) -> tuple[Path, ...]:
    match case:
        case TrainingControllerCase(paths):
            return tuple(
                path
                for root in paths.retained_roots
                for path in _artifact_paths(ROOT / root)
            )
        case ProductionAutoembeddingControllerCase(paths, _inputs):
            roots = (
                ROOT / paths.output_directory,
                _controller_receipt_path(case),
                _controller_state_path(case),
                _controller_lost_path(case),
            )
            return tuple(
                entry
                for root in roots
                for entry in _retained_entries(root)
            )
        case CoefficientPopulationControllerCase(paths):
            return _retained_entries(
                ROOT / paths.presentation_directory
            )


def _controller_remote_preexisting(
    case: ControllerCase,
    transport: str,
    job: RemoteJob,
) -> tuple[str, ...]:
    match case:
        case TrainingControllerCase(_paths):
            return remote_retained_files(
                transport,
                job.remote_root,
                job.retained_roots,
            )
        case ProductionAutoembeddingControllerCase(_paths, _inputs):
            return remote_retained_entries(
                transport,
                job.remote_root,
                job.retained_roots,
            )
        case CoefficientPopulationControllerCase(_paths):
            return remote_retained_entries(
                transport,
                job.remote_root,
                job.retained_roots,
            )


def _controller_receipt_schema(case: ControllerCase) -> str:
    match case:
        case TrainingControllerCase(_paths):
            return RECEIPT_SCHEMA
        case ProductionAutoembeddingControllerCase(_paths, _inputs):
            return PRODUCTION_AUTOEMBEDDING_RECEIPT_SCHEMA
        case CoefficientPopulationControllerCase(_paths):
            return COEFFICIENT_POPULATION_RECEIPT_SCHEMA


def _controller_receipt_path(case: ControllerCase) -> Path:
    directory = ROOT / case.paths.presentation_directory / "remote_execution"
    match case:
        case TrainingControllerCase(_paths):
            return directory / "retention_receipt.json"
        case ProductionAutoembeddingControllerCase(_paths, _inputs):
            return directory / "production_autoembedding_retention_receipt.json"
        case CoefficientPopulationControllerCase(_paths):
            return directory / "coefficient_population_retention_receipt.json"


def _controller_state_path(case: ControllerCase) -> Path:
    directory = ROOT / case.paths.presentation_directory / "remote_execution"
    match case:
        case TrainingControllerCase(_paths):
            return directory / "controller_state.json"
        case ProductionAutoembeddingControllerCase(_paths, _inputs):
            return directory / "production_autoembedding_controller_state.json"
        case CoefficientPopulationControllerCase(_paths):
            return directory / "coefficient_population_controller_state.json"


def _controller_lost_path(case: ControllerCase) -> Path:
    directory = ROOT / case.paths.presentation_directory / "remote_execution"
    match case:
        case TrainingControllerCase(_paths):
            return directory / "lost_without_receipt.json"
        case ProductionAutoembeddingControllerCase(_paths, _inputs):
            return directory / "production_autoembedding_lost_without_receipt.json"
        case CoefficientPopulationControllerCase(_paths):
            return directory / "coefficient_population_lost_without_receipt.json"


def _manifest_path(job: RemoteJob) -> Path:
    return ROOT / Path(job.manifest_path)


def _manifest_artifacts(
    manifest: Mapping[str, object],
) -> tuple[ArtifactDigest, ...]:
    match manifest:
        case {
            "schema": "attn-demo.remote-artifact-manifest/v1",
            "artifacts": list() as artifacts,
        }:
            pass
        case malformed:
            raise TypeError(f"unsupported remote artifact manifest: {malformed!r}")
    retained = []
    for artifact in artifacts:
        match artifact:
            case {
                "path": str() as path,
                "size": int() as size,
                "sha256": str() as sha256,
            }:
                retained.append(ArtifactDigest(path, size, sha256))
            case malformed:
                raise TypeError(f"unsupported artifact digest: {malformed!r}")
    return tuple(retained)


def _verify_manifest_binding(
    case: ControllerCase,
    job: RemoteJob,
    command: tuple[str, ...],
    expected_machine_identity: str,
    manifest: Mapping[str, object],
) -> None:
    match manifest:
        case {
            "job_directory": str() as job_directory,
            "machine_identity": str() as machine_identity,
            "invocation_sha256": str() as invocation_sha256,
            "command": list() as retained_command,
            "retained_roots": list() as retained_roots,
        }:
            pass
        case malformed:
            raise TypeError(f"manifest binding is incomplete: {malformed!r}")
    declared_roots = tuple(
        _repository_relative_path(root) for root in retained_roots
    )
    expected_roots = _controller_retained_roots(case)
    match (
        job_directory == job.directory,
        machine_identity == expected_machine_identity,
        invocation_sha256 == job.invocation_sha256,
        tuple(str(part) for part in retained_command) == command,
        declared_roots == expected_roots,
    ):
        case (True, True, True, True, True):
            pass
        case binding:
            raise ValueError(f"manifest does not bind this invocation: {binding!r}")
    artifacts = _manifest_artifacts(manifest)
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
    contract = json.loads(
        (ROOT / job.directory / "retention_contract.json").read_text()
    )
    match contract:
        case {
            "schema": "attn-demo.retention-contract/v1",
            "invocation_sha256": str() as contract_invocation,
            "job_directory": str() as contract_job_directory,
            "source_revision": str() as contract_source_revision,
            "lease_timeout_seconds": float() | int() as contract_timeout,
        }:
            pass
        case malformed:
            raise TypeError(f"retention contract is malformed: {malformed!r}")
    match (
        contract_invocation == job.invocation_sha256,
        contract_job_directory == job.directory,
        contract_source_revision == job.source_revision,
        float(contract_timeout) == job.lease_timeout_seconds,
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


def _verify_input_artifact_binding(
    case: ControllerCase,
    job: RemoteJob,
    manifest: Mapping[str, object],
) -> None:
    expected = [
        read_only_input_mapping(artifact)
        for artifact in _controller_input_artifacts(case)
    ]
    match expected:
        case []:
            return
        case _:
            pass
    match manifest:
        case {"input_artifacts": list() as retained_inputs}:
            pass
        case malformed:
            raise TypeError(
                "artifact manifest omits its read-only input binding: "
                f"{malformed!r}"
            )
    contract = json.loads(
        (ROOT / job.directory / "retention_contract.json").read_text()
    )
    match contract:
        case {"input_artifacts": list() as contract_inputs}:
            pass
        case malformed:
            raise TypeError(
                "retention contract omits its read-only input binding: "
                f"{malformed!r}"
            )
    match (retained_inputs == expected, contract_inputs == expected):
        case (True, True):
            pass
        case binding:
            raise ValueError(
                "remote manifest and retention contract do not bind staged "
                f"inputs: {binding!r}"
            )


def _verified_controller_manifest(
    case: ControllerCase,
    job: RemoteJob,
    command: tuple[str, ...],
    expected_machine_identity: str,
    expected_manifest_sha256: str | None,
) -> tuple[Mapping[str, object], str]:
    manifest, manifest_sha256 = _verify_manifest(
        _manifest_path(job),
        expected_manifest_sha256,
        job.source_revision,
    )
    _verify_manifest_binding(
        case,
        job,
        command,
        expected_machine_identity,
        manifest,
    )
    _verify_input_artifact_binding(case, job, manifest)
    return manifest, manifest_sha256


def _verify_manifest(
    manifest_path: Path,
    expected_sha256: str | None,
    expected_source_revision: str,
) -> tuple[Mapping[str, object], str]:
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
    manifest = json.loads(payload)
    match manifest:
        case {
            "source_revision": str() as source_revision,
            "source_worktree_status": str() as source_status,
        }:
            pass
        case malformed:
            raise TypeError(
                f"manifest has no source identity: {malformed!r}"
            )
    match (
        source_revision == expected_source_revision,
        source_status,
    ):
        case (True, ""):
            pass
        case source_state:
            raise ValueError(
                "artifact source is not the controller's clean committed "
                f"revision: {source_state!r}"
            )
    for artifact in _manifest_artifacts(manifest):
        path = ROOT / _repository_relative_path(artifact.path)
        match path.is_file():
            case True:
                pass
            case False:
                raise FileNotFoundError(
                    f"manifested artifact was not received: {artifact.path}"
                )
        match (path.stat().st_size, _sha256_path(path)):
            case (artifact.size, artifact.sha256):
                pass
            case received:
                raise ValueError(
                    f"artifact receipt mismatch for {artifact.path}: {received!r}"
                )
    match manifest:
        case {"producer_returncode": int() as producer_returncode}:
            producer_exit = manifest_path.parent / "producer_exit"
            match int(producer_exit.read_text().strip()) == producer_returncode:
                case True:
                    pass
                case False:
                    raise ValueError(
                        "producer_exit does not equal the manifested return code"
                    )
        case malformed:
            raise TypeError(f"manifest has no producer result: {malformed!r}")
    return manifest, digest


def _require_success_evidence(
    paths: ExperimentPaths,
    manifest: Mapping[str, object],
) -> None:
    match manifest:
        case {"producer_returncode": int() as returncode}:
            pass
        case malformed:
            raise TypeError(f"manifest has no producer result: {malformed!r}")
    match returncode:
        case 0:
            manifested = {
                artifact.path for artifact in _manifest_artifacts(manifest)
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
                    ArtifactDigest(
                        candidate.relative_to(ROOT).as_posix(),
                        candidate.stat().st_size,
                        _sha256_path(candidate),
                    )
                )
            case False:
                pass
    return tuple(retained)


def _production_autoembedding_evidence(
    paths: ProductionAutoembeddingPaths,
    inputs: ProductionAutoembeddingInputs,
    manifest: Mapping[str, object],
) -> tuple[ProductionAutoembeddingEvidenceReference, ...]:
    from codec.production_autoembedding_evidence import (
        production_autoembedding_evidence_references,
    )

    match manifest:
        case {"producer_returncode": 0}:
            references = production_autoembedding_evidence_references(
                paths.output_directory,
                paths.configuration_reference,
                paths.training_contract_sha256,
                paths.autoembedding_contract,
                paths.autoembedding_contract_sha256,
                paths.member_names,
                inputs.evidence_bindings,
                ROOT,
            )
        case {"producer_returncode": int()}:
            return ()
        case malformed:
            raise TypeError(f"manifest has no producer result: {malformed!r}")
    manifested = {
        artifact.path: (artifact.size, artifact.sha256)
        for artifact in _manifest_artifacts(manifest)
    }
    bindings = tuple(
        (
            reference.path.as_posix() in manifested,
            manifested.get(reference.path.as_posix())
            == (reference.size, reference.sha256),
        )
        for reference in references
    )
    match bindings:
        case ():
            raise ValueError(
                "production-autoembedding evidence collection is empty"
            )
        case _:
            pass
    match all(binding == (True, True) for binding in bindings):
        case True:
            return references
        case False:
            raise ValueError(
                "production-autoembedding evidence is not byte-bound by the "
                f"remote manifest: {bindings!r}"
            )


def _coefficient_population_evidence(
    paths: CoefficientPopulationPaths,
    manifest: Mapping[str, object],
) -> tuple[ArtifactDigest, ...]:
    match manifest:
        case {
            "producer_returncode": 0,
            "source_revision": str() as source_revision,
            "invocation_sha256": str() as invocation_sha256,
        }:
            pass
        case {"producer_returncode": int()}:
            return ()
        case malformed:
            raise TypeError(f"manifest has no producer result: {malformed!r}")
    expected_references = (
        paths.presentation_directory
        / COEFFICIENT_POPULATION_RECEIPT_FILENAME,
        paths.presentation_directory
        / COEFFICIENT_POPULATION_FIGURE_FILENAME,
    )
    expected_names = tuple(
        reference.as_posix() for reference in expected_references
    )
    manifested_population_parts = []
    for artifact in _manifest_artifacts(manifest):
        path = _repository_relative_path(artifact.path)
        match path.is_relative_to(paths.presentation_directory):
            case True:
                manifested_population_parts.append(artifact)
            case False:
                pass
    manifested_population = tuple(manifested_population_parts)
    received_names = tuple(
        artifact.path for artifact in manifested_population
    )
    match (
        len(received_names) == len(expected_names),
        set(received_names) == set(expected_names),
    ):
        case (True, True):
            pass
        case retained:
            raise ValueError(
                "coefficient-population output mapping must contain exactly "
                "its JSON and SVG evidence: "
                f"{received_names!r} {retained!r}"
            )
    manifested = {
        artifact.path: artifact for artifact in manifested_population
    }
    retained = []
    for reference in expected_references:
        path = ROOT / reference
        match (path.is_file(), path.is_symlink()):
            case (True, False):
                received = ArtifactDigest(
                    reference.as_posix(),
                    path.stat().st_size,
                    _sha256_path(path),
                )
            case state:
                raise FileNotFoundError(
                    "coefficient-population evidence is not one ordinary Mac "
                    f"file: {reference} {state!r}"
                )
        expected = manifested[reference.as_posix()]
        match (
            received.size > 0,
            received == expected,
        ):
            case (True, True):
                retained.append(received)
            case binding:
                raise ValueError(
                    "coefficient-population evidence is empty or differs from "
                    f"the remote manifest: {reference} {binding!r}"
                )
    receipt = json.loads((ROOT / expected_references[0]).read_text())
    match receipt:
        case {
            "format": str() as format_name,
            "configuration": str() as configuration,
            "source_revision": str() as retained_revision,
            "retention_invocation_sha256": str() as retained_invocation,
            "members": list() as members,
            "figure": str() as figure,
        }:
            pass
        case malformed:
            raise TypeError(
                "coefficient-population JSON does not retain its evidence "
                f"binding: {malformed!r}"
            )
    match (
        format_name == COEFFICIENT_POPULATION_FORMAT,
        configuration == paths.configuration_reference.as_posix(),
        retained_revision == source_revision,
        retained_invocation == invocation_sha256,
        bool(members),
        figure == expected_references[1].as_posix(),
    ):
        case (True, True, True, True, True, True):
            return tuple(retained)
        case binding:
            raise ValueError(
                "coefficient-population JSON does not bind its configuration, "
                f"source, invocation, population, and SVG: {binding!r}"
            )


def _controller_evidence(
    case: ControllerCase,
    manifest: Mapping[str, object],
) -> EvidenceClosure:
    match case:
        case TrainingControllerCase(paths):
            _require_success_evidence(paths, manifest)
            return TrainingEvidenceClosure(
                _controller_artifact_digests(paths)
            )
        case ProductionAutoembeddingControllerCase(paths, inputs):
            return ProductionAutoembeddingEvidenceClosure(
                _production_autoembedding_evidence(
                    paths,
                    inputs,
                    manifest,
                )
            )
        case CoefficientPopulationControllerCase(paths):
            return CoefficientPopulationEvidenceClosure(
                _coefficient_population_evidence(paths, manifest)
            )


def _production_autoembedding_artifact_mapping(
    artifact: ProductionAutoembeddingEvidenceReference,
) -> dict[str, object]:
    return {
        "path": artifact.path.as_posix(),
        "size": artifact.size,
        "sha256": artifact.sha256,
    }


def _verify_controller_artifacts(
    artifacts: object,
) -> tuple[ArtifactDigest, ...]:
    match artifacts:
        case list() as retained:
            pass
        case malformed:
            raise TypeError(
                f"receipt controller artifacts are malformed: {malformed!r}"
            )
    verified = []
    for artifact in retained:
        match artifact:
            case {
                "path": str() as reference,
                "size": int() as size,
                "sha256": str() as sha256,
            }:
                path = ROOT / _repository_relative_path(reference)
            case malformed:
                raise TypeError(
                    f"receipt controller artifact is malformed: {malformed!r}"
                )
        match path.is_file():
            case True:
                received = (path.stat().st_size, _sha256_path(path))
            case False:
                raise FileNotFoundError(
                    f"controller artifact was not retained: {reference}"
                )
        match received == (size, sha256):
            case True:
                verified.append(ArtifactDigest(reference, size, sha256))
            case False:
                raise ValueError(
                    f"controller artifact receipt mismatch for {reference}: "
                    f"{received!r}"
                )
    return tuple(verified)


def _receipt_evidence_mapping(
    case: ControllerCase,
    evidence: EvidenceClosure,
) -> dict[str, object]:
    match (case, evidence):
        case (
            TrainingControllerCase(_paths),
            TrainingEvidenceClosure(controller_artifacts),
        ):
            return {
                "controller_artifacts": [
                    {
                        "path": artifact.path,
                        "size": artifact.size,
                        "sha256": artifact.sha256,
                    }
                    for artifact in controller_artifacts
                ]
            }
        case (
            ProductionAutoembeddingControllerCase(paths, inputs),
            ProductionAutoembeddingEvidenceClosure(evidence_artifacts),
        ):
            return {
                "training_contract_sha256": paths.training_contract_sha256,
                "production_autoembedding_contract_sha256": (
                    paths.autoembedding_contract_sha256
                ),
                "input_artifacts": [
                    read_only_input_mapping(artifact)
                    for artifact in inputs.artifacts
                ],
                "evidence_artifacts": [
                    _production_autoembedding_artifact_mapping(artifact)
                    for artifact in evidence_artifacts
                ],
            }
        case (
            CoefficientPopulationControllerCase(_paths),
            CoefficientPopulationEvidenceClosure(evidence_artifacts),
        ):
            return {
                "evidence_artifacts": [
                    {
                        "path": artifact.path,
                        "size": artifact.size,
                        "sha256": artifact.sha256,
                    }
                    for artifact in evidence_artifacts
                ]
            }
        case malformed:
            raise TypeError(
                f"controller/evidence receipt cases disagree: {malformed!r}"
            )


def _write_local_receipt(
    case: ControllerCase,
    job: RemoteJob,
    manifest: Mapping[str, object],
    manifest_sha256: str,
    evidence: EvidenceClosure,
) -> Path:
    match manifest:
        case {
            "producer_returncode": int() as returncode,
            "source_revision": str() as source_revision,
            "machine_identity": str() as machine_identity,
            "invocation_sha256": str() as invocation_sha256,
            "artifacts": list() as artifacts,
        }:
            pass
        case malformed:
            raise TypeError(f"manifest cannot form a receipt: {malformed!r}")
    match returncode:
        case 0:
            status = "evidence_complete"
        case _:
            status = "failed_evidence_retained"
    receipt = _controller_receipt_path(case)
    evidence_mapping = _receipt_evidence_mapping(case, evidence)
    write_json_atomic(
        receipt,
        {
            "schema": _controller_receipt_schema(case),
            "status": status,
            "received_at": datetime.now(timezone.utc).isoformat(),
            "island": job.island,
            "run_name": job.name,
            "machine_identity": machine_identity,
            "invocation_sha256": invocation_sha256,
            "source_revision": source_revision,
            "configuration": (
                case.paths.configuration_reference.as_posix()
            ),
            "manifest_sha256": manifest_sha256,
            "producer_returncode": returncode,
            "artifact_count": len(artifacts),
            **evidence_mapping,
            "retained_mappings": [
                {
                    "remote": root.as_posix(),
                    "local": root.as_posix(),
                }
                for root in (
                    *_controller_retained_roots(case),
                    Path(job.directory),
                )
            ],
        },
        indent=2,
    )
    return receipt


def _write_controller_state(
    case: ControllerCase,
    job: RemoteJob,
    state: str,
    detail: str,
) -> Path:
    path = _controller_state_path(case)
    write_json_atomic(
        path,
        {
            "schema": "attn-demo.remote-controller-state/v1",
            "state": state,
            "time": datetime.now(timezone.utc).isoformat(),
            "island": job.island,
            "run_name": job.name,
            "invocation_sha256": job.invocation_sha256,
            "configuration": (
                case.paths.configuration_reference.as_posix()
            ),
            "detail": detail,
        },
        indent=2,
    )
    return path


def _mark_lost_relation(case: ControllerCase) -> None:
    match case:
        case TrainingControllerCase(paths):
            telemetry_relation = (
                ROOT
                / paths.presentation_directory
                / "training_telemetry_relation.json"
            )
            match telemetry_relation.is_file():
                case True:
                    relation = json.loads(telemetry_relation.read_text())
                    write_json_atomic(
                        telemetry_relation,
                        relation
                        | {
                            "status": "lost_without_receipt",
                            "terminal_time": (
                                datetime.now(timezone.utc).isoformat()
                            ),
                        },
                        indent=2,
                    )
                case False:
                    pass
        case ProductionAutoembeddingControllerCase(_paths, _inputs):
            pass
        case CoefficientPopulationControllerCase(_paths):
            pass


def _retain_lost_state(
    transport: str,
    job: RemoteJob,
    case: ControllerCase,
    telemetry_signature: tuple[int, int] | None,
    state: str,
) -> None:
    _, sync_error = attempt(
        _sync_experiment,
        transport,
        job,
        _controller_retained_roots(case),
    )
    _, render_error = attempt(
        _controller_publish_live_overview,
        case,
        telemetry_signature,
        job.invocation_sha256,
    )
    _mark_lost_relation(case)
    write_json_atomic(
        _controller_lost_path(case),
        {
            "schema": "attn-demo.lost-without-receipt/v1",
            "state": state,
            "time": datetime.now(timezone.utc).isoformat(),
            "island": job.island,
            "run_name": job.name,
            "invocation_sha256": job.invocation_sha256,
            "configuration": (
                case.paths.configuration_reference.as_posix()
            ),
            "sync_error": sync_error,
            "render_error": render_error,
        },
        indent=2,
    )


def _retain_final(
    job: RemoteJob,
    case: ControllerCase,
    expected_manifest_sha256: str | None,
    telemetry_signature: tuple[int, int] | None,
    command: tuple[str, ...],
    expected_machine_identity: str,
) -> tuple[Mapping[str, object], str]:
    manifest, manifest_sha256 = _verified_controller_manifest(
        case,
        job,
        command,
        expected_machine_identity,
        expected_manifest_sha256,
    )
    match manifest:
        case {"producer_returncode": 0}:
            pass
        case {"producer_returncode": int()}:
            _controller_publish_live_overview(
                case,
                telemetry_signature,
                job.invocation_sha256,
            )
        case malformed:
            raise TypeError(f"manifest has no producer result: {malformed!r}")
    evidence = _controller_evidence(case, manifest)
    _write_local_receipt(
        case,
        job,
        manifest,
        manifest_sha256,
        evidence,
    )
    return manifest, manifest_sha256


def _verify_receipt_evidence(
    case: ControllerCase,
    receipt: Mapping[str, object],
    evidence: EvidenceClosure,
) -> None:
    match (case, evidence, receipt):
        case (
            TrainingControllerCase(_paths),
            TrainingEvidenceClosure(expected_artifacts),
            {"controller_artifacts": list() as controller_artifacts},
        ):
            verified = _verify_controller_artifacts(controller_artifacts)
            match verified == expected_artifacts:
                case True:
                    pass
                case False:
                    raise ValueError(
                        "local receipt omits or adds controller-generated figures"
                    )
        case (
            ProductionAutoembeddingControllerCase(paths, inputs),
            ProductionAutoembeddingEvidenceClosure(evidence_artifacts),
            {
                "training_contract_sha256": str() as contract_sha256,
                "production_autoembedding_contract_sha256": (
                    str() as autoembedding_contract_sha256
                ),
                "input_artifacts": list() as retained_inputs,
                "evidence_artifacts": list() as retained_evidence,
            },
        ):
            expected_inputs = [
                read_only_input_mapping(artifact)
                for artifact in inputs.artifacts
            ]
            expected_evidence = [
                _production_autoembedding_artifact_mapping(artifact)
                for artifact in evidence_artifacts
            ]
            match (
                contract_sha256 == paths.training_contract_sha256,
                autoembedding_contract_sha256
                == paths.autoembedding_contract_sha256,
                retained_inputs == expected_inputs,
                retained_evidence == expected_evidence,
            ):
                case (True, True, True, True):
                    pass
                case binding:
                    raise ValueError(
                        "production-autoembedding receipt does not bind its "
                        f"contract, inputs, and evidence: {binding!r}"
                    )
        case (
            CoefficientPopulationControllerCase(_paths),
            CoefficientPopulationEvidenceClosure(expected_artifacts),
            {"evidence_artifacts": list() as evidence_artifacts},
        ):
            verified = _verify_controller_artifacts(evidence_artifacts)
            match verified == expected_artifacts:
                case True:
                    pass
                case False:
                    raise ValueError(
                        "coefficient-population receipt does not bind exactly "
                        "the retained JSON and SVG"
                    )
        case malformed:
            raise TypeError(
                f"receipt evidence does not match controller case: {malformed!r}"
            )


def _local_receipt_returncode(
    case: ControllerCase,
    job: RemoteJob,
    command: tuple[str, ...],
    expected_machine_identity: str,
) -> int:
    receipt_path = _controller_receipt_path(case)
    match receipt_path.is_file():
        case True:
            values = json.loads(receipt_path.read_text())
        case False:
            raise FileNotFoundError(
                "remote job exited but this Mac has no retention receipt"
            )
    match values:
        case {
            "schema": str() as schema,
            "status": str() as status,
            "island": str() as island,
            "run_name": str() as run_name,
            "machine_identity": str() as machine_identity,
            "invocation_sha256": str() as invocation_sha256,
            "source_revision": str() as source_revision,
            "configuration": str() as configuration,
            "manifest_sha256": str() as manifest_sha256,
            "producer_returncode": int() as returncode,
        }:
            pass
        case malformed:
            raise TypeError(f"unsupported local retention receipt: {malformed!r}")
    match returncode:
        case 0:
            expected_status = "evidence_complete"
        case _:
            expected_status = "failed_evidence_retained"
    match (
        schema == _controller_receipt_schema(case),
        status == expected_status,
        run_name == job.name,
        island == job.island,
        machine_identity == expected_machine_identity,
        invocation_sha256 == job.invocation_sha256,
        source_revision == job.source_revision,
        configuration
        == case.paths.configuration_reference.as_posix(),
    ):
        case (True, True, True, True, True, True, True, True):
            pass
        case binding:
            raise ValueError(
                f"local receipt does not bind this experiment: {binding!r}"
            )
    manifest, verified_manifest_sha256 = _verified_controller_manifest(
        case,
        job,
        command,
        expected_machine_identity,
        manifest_sha256,
    )
    match (
        int(manifest["producer_returncode"]) == returncode,
        verified_manifest_sha256 == manifest_sha256,
    ):
        case (True, True):
            evidence = _controller_evidence(case, manifest)
            _verify_receipt_evidence(case, values, evidence)
            return returncode
        case binding:
            raise ValueError(
                f"local receipt does not bind its manifest: {binding!r}"
            )


def _run_controller(
    arguments: argparse.Namespace,
    case: ControllerCase,
) -> int:
    _controller_admit_renderer(case)
    local_repository = _repository_state()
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
        case,
        arguments.cuda_visible_device,
    )
    invocation_sha256 = _controller_invocation_sha256(
        case,
        local_repository.revision,
        command,
    )
    retained_roots = _controller_retained_roots(case)
    job = RemoteJob(
        arguments.island,
        _controller_job_name(case, invocation_sha256),
        arguments.remote_project_directory,
        tuple(root.as_posix() for root in retained_roots),
        invocation_sha256,
        local_repository.revision,
        RETENTION_LEASE_TIMEOUT_SECONDS,
    )
    initial_state = job_state(transport, job)
    match initial_state:
        case AbsentJob():
            local_preexisting = _controller_local_preexisting(case)
            match local_preexisting:
                case ():
                    pass
                case retained:
                    raise RuntimeError(
                        "new experiment output mapping is not empty; use a "
                        f"new configuration identity: {retained!r}"
                    )
            remote_preexisting = _controller_remote_preexisting(
                case,
                transport,
                job,
            )
            match remote_preexisting:
                case ():
                    pass
                case retained:
                    raise RuntimeError(
                        "remote experiment output mapping is not empty; use a "
                        f"new configuration identity: {retained!r}"
                    )
            stage_read_only_input_artifacts(
                transport,
                job.remote_root,
                ROOT,
                _controller_input_stagings(case),
            )
            start_detached(
                transport,
                job,
                command,
                _controller_input_artifacts(case),
            )
            lease_started = False
        case RunningJob():
            verify_read_only_input_artifacts(
                transport,
                job.remote_root,
                _controller_input_artifacts(case),
            )
            lease_started = True
        case AwaitingRetentionJob():
            verify_read_only_input_artifacts(
                transport,
                job.remote_root,
                _controller_input_artifacts(case),
            )
            lease_started = False
        case ExitedJob():
            return _local_receipt_returncode(
                case,
                job,
                command,
                arguments.expected_machine_id,
            )
        case LostJob():
            _retain_lost_state(
                transport,
                job,
                case,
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
                    case,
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
                    case,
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
                    _sync_running_experiment,
                    transport,
                    job,
                    retained_roots,
                    lease_started,
                )
                match sync_error:
                    case str() as detail:
                        _write_controller_state(
                            case,
                            job,
                            "artifact_retry",
                            detail,
                        )
                        time.sleep(min(interval, 1.0))
                        continue
                    case None:
                        pass
                rendered_signature, render_error = attempt(
                    _controller_publish_live_overview,
                    case,
                    telemetry_signature,
                    job.invocation_sha256,
                )
                match render_error:
                    case None:
                        telemetry_signature = rendered_signature
                    case str() as detail:
                        _write_controller_state(
                            case,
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
                        lease_started = True
                    case str() as detail:
                        _write_controller_state(
                            case,
                            job,
                            "lease_retry",
                            detail,
                        )
                time.sleep(min(interval, 1.0))
            case AwaitingRetentionJob(expected_manifest_sha256):
                verify_read_only_input_artifacts(
                    transport,
                    job.remote_root,
                    _controller_input_artifacts(case),
                )
                _, sync_error = attempt(
                    _sync_experiment,
                    transport,
                    job,
                    retained_roots,
                )
                match sync_error:
                    case str() as detail:
                        _write_controller_state(
                            case,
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
                        case,
                        expected_manifest_sha256,
                        telemetry_signature,
                        command,
                        arguments.expected_machine_id,
                    )
                except Exception as error:
                    _write_controller_state(
                        case,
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
                            case,
                            job,
                            "acknowledgement_retry",
                            detail,
                        )
                        time.sleep(min(interval, 1.0))
                        continue
                    case None:
                        return int(manifest["producer_returncode"])
            case ExitedJob():
                return _local_receipt_returncode(
                    case,
                    job,
                    command,
                    arguments.expected_machine_id,
                )
            case LostJob():
                _retain_lost_state(
                    transport,
                    job,
                    case,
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
                    case,
                    telemetry_signature,
                    "absent_after_launch",
                )
                raise RuntimeError(
                    f"remote run {job.name} disappeared before receipt"
                )
            case UnknownJob(detail):
                _write_controller_state(
                    case,
                    job,
                    "state_retry",
                    detail,
                )
                time.sleep(min(interval, 1.0))


def _recover_controller(
    arguments: argparse.Namespace,
    case: ControllerCase,
) -> int:
    """Retain one completed producer after controller-side receipt repair.

    Recovery never launches or resumes workload execution.  The caller names
    the original source revision and invocation digest; the current committed
    controller recomputes that digest from the unchanged configuration and
    command before attaching to the producer's awaiting-retention state.
    """

    _controller_admit_renderer(case)
    local_repository = _repository_state()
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
        case,
        arguments.cuda_visible_device,
    )
    expected_invocation_sha256 = _controller_invocation_sha256(
        case,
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
        _controller_job_name(case, invocation_sha256),
        arguments.remote_project_directory,
        tuple(
            root.as_posix()
            for root in _controller_retained_roots(case)
        ),
        invocation_sha256,
        source_revision,
        RETENTION_LEASE_TIMEOUT_SECONDS,
    )
    match job_state(transport, job):
        case AwaitingRetentionJob(expected_manifest_sha256):
            verify_read_only_input_artifacts(
                transport,
                job.remote_root,
                _controller_input_artifacts(case),
            )
            _sync_experiment(
                transport,
                job,
                _controller_retained_roots(case),
            )
            manifest, manifest_sha256 = _retain_final(
                job,
                case,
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
            return int(manifest["producer_returncode"])
        case ExitedJob():
            return _local_receipt_returncode(
                case,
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
    _add_controller_arguments(
        commands.add_parser("production-autoembedding")
    )
    recover = commands.add_parser("recover")
    _add_controller_arguments(recover)
    recover.add_argument("--source-revision", required=True)
    recover.add_argument("--invocation-sha256", required=True)
    coefficient_population = commands.add_parser("coefficient-population")
    _add_controller_arguments(coefficient_population)
    coefficient_population.add_argument(
        "--output-directory",
        required=True,
    )
    produce = commands.add_parser("produce")
    produce.add_argument("--job-directory", required=True)
    produce.add_argument("--invocation-sha256", required=True)
    produce.add_argument("--source-revision", required=True)
    produce.add_argument("--lease-timeout-seconds", type=float, required=True)
    produce.add_argument("--retained-root", action="append", required=True)
    produce.add_argument("--input-artifact", action="append", default=[])
    produce.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    match arguments.operation:
        case (
            "run"
            | "production-autoembedding"
            | "coefficient-population"
        ):
            raise SystemExit(
                _run_controller(arguments, _controller_case(arguments))
            )
        case "recover":
            raise SystemExit(
                _recover_controller(arguments, _controller_case(arguments))
            )
        case "produce":
            raise SystemExit(_produce(arguments))


match __name__:
    case "__main__":
        main()
    case _:
        pass
