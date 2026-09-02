"""Evaluate initial, middle, and final task-basis checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_task_basis_checkpoint_evaluation import (
    evaluate_checkpoint_in_session,
    open_task_basis_autoembedding_evaluation_session,
    open_task_basis_checkpoint_evaluation_session,
)
from codec.sit_configuration_io import LoadedConfiguration, load_configuration
from codec.task_basis_checkpoint_state import (
    BoundTaskBasisCheckpoint,
    TaskBasisCheckpointPolicy,
    load_task_basis_autoembedding_checkpoint,
    load_task_basis_checkpoint,
)
from codec.task_basis_evaluation_reports import (
    EVALUATION_SERIES_CHECKPOINT_NAMES,
    EvaluationAggregateReport,
    bind_evaluation_aggregate_reports,
    load_evaluation_aggregate_report,
)
from codec.task_basis_formats import (
    TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT,
    TASK_BASIS_EVALUATION_SERIES_FORMAT,
    TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT,
)
from codec.repository_paths import repository_reference
from codec.task_basis_training_trajectory import (
    write_task_basis_training_trajectory,
)
from src.artifact_publication import write_json_atomic
from tools.retention_context import require_retention_invocation


def _load_series_checkpoint(
    path: Path,
    policy: TaskBasisCheckpointPolicy,
) -> BoundTaskBasisCheckpoint:
    match policy:
        case "complete_autoencoder":
            return load_task_basis_checkpoint(path)
        case "production_autoembedding":
            return load_task_basis_autoembedding_checkpoint(path)


def _open_series_session(checkpoint, configuration, device_name, policy):
    match checkpoint, policy:
        case (
            BoundTaskBasisCheckpoint(policy="complete_autoencoder"),
            "complete_autoencoder",
        ):
            return open_task_basis_checkpoint_evaluation_session(
                checkpoint,
                configuration,
                device_name=device_name,
            )
        case (
            BoundTaskBasisCheckpoint(policy="production_autoembedding"),
            "production_autoembedding",
        ):
            return open_task_basis_autoembedding_evaluation_session(
                checkpoint,
                configuration,
                device_name=device_name,
            )
        case malformed:
            raise TypeError(f"evaluation-series policy mismatch: {malformed!r}")


def _telemetry_record_format(policy: TaskBasisCheckpointPolicy) -> str:
    match policy:
        case "complete_autoencoder":
            return TASK_BASIS_TRAINING_TELEMETRY_RECORD_FORMAT
        case "production_autoembedding":
            return TASK_BASIS_AUTOEMBEDDING_TELEMETRY_RECORD_FORMAT


def _evaluation_series_scope(
    reports: tuple[EvaluationAggregateReport, ...],
) -> str:
    match tuple(report.evaluation_scope for report in reports):
        case (("single_source" | "joint_source") as scope, *remaining) if all(
            item == scope for item in remaining
        ):
            return scope
        case malformed:
            raise ValueError(
                "initial/middle/final checkpoint reports disagree on evaluation "
                f"scope: {malformed!r}"
            )


def evaluate_training_series(
    checkpoint_directory: Path,
    loaded_configuration: LoadedConfiguration,
    device_name: str,
    *,
    policy: TaskBasisCheckpointPolicy = "complete_autoencoder",
) -> Path:
    """Publish one initial/middle/final evaluation into its configured mapping."""

    require_retention_invocation()
    configuration = loaded_configuration.values
    checkpoint_directory = checkpoint_directory.expanduser().resolve()
    output_directory = (
        ROOT / str(configuration["presentation"]["output_directory"])
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest = output_directory / "evaluation_series.json"
    write_json_atomic(
        manifest,
        {
            "format": TASK_BASIS_EVALUATION_SERIES_FORMAT,
            "status": "incomplete",
            "checkpoint_directory": repository_reference(
                checkpoint_directory
            ),
            "configuration": repository_reference(loaded_configuration.path),
        },
        indent=2,
    )
    checkpoints = {
        name: checkpoint_directory / f"{name}.pt"
        for name in EVALUATION_SERIES_CHECKPOINT_NAMES
    }
    match tuple(path.exists() for path in checkpoints.values()):
        case (True, True, True):
            pass
        case availability:
            raise FileNotFoundError(
                "training-series evaluation requires initial, middle, and "
                f"final checkpoints in {checkpoint_directory}; retained "
                f"availability is {availability!r}"
            )
    bound_checkpoints = {
        name: _load_series_checkpoint(checkpoint, policy)
        for name, checkpoint in checkpoints.items()
    }
    session = _open_series_session(
        bound_checkpoints["initial"],
        configuration,
        device_name,
        policy,
    )
    reports = {
        name: evaluate_checkpoint_in_session(
            checkpoints[name],
            checkpoint,
            session,
            publish_artifacts=True,
        )
        for name, checkpoint in bound_checkpoints.items()
    }
    aggregate_reports = bind_evaluation_aggregate_reports(
        tuple(load_evaluation_aggregate_report(path) for path in reports.values())
    )
    trajectory = write_task_basis_training_trajectory(
        aggregate_reports,
        output_directory,
        configuration["presentation"],
        ROOT / str(configuration["telemetry"]["path"]),
        telemetry_record_format=_telemetry_record_format(policy),
    )
    checkpoint_directory_reference = repository_reference(checkpoint_directory)
    checkpoint_references = {
        name: repository_reference(path) for name, path in checkpoints.items()
    }
    report_references = {
        name: repository_reference(path) for name, path in reports.items()
    }
    evaluation_scope = _evaluation_series_scope(aggregate_reports)
    write_json_atomic(
        manifest,
        {
            "format": TASK_BASIS_EVALUATION_SERIES_FORMAT,
            "status": "complete",
            "evaluation_scope": evaluation_scope,
            "checkpoint_directory": checkpoint_directory_reference,
            "configuration": repository_reference(loaded_configuration.path),
            "checkpoints": checkpoint_references,
            "reports": report_references,
            "training_trajectory": repository_reference(trajectory),
            "maximum_training_seconds": float(
                configuration["training"]["maximum_training_seconds"]
            ),
        },
        indent=2,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-directory", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    loaded_configuration = load_configuration(arguments.configuration)
    print(
        evaluate_training_series(
            arguments.checkpoint_directory,
            loaded_configuration,
            arguments.device,
        )
    )


match __name__:
    case "__main__":
        main()
    case _:
        pass
