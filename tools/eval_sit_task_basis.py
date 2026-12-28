"""Evaluate one task-basis checkpoint or an initial/middle/final series."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import TYPE_CHECKING


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    from codec.experiment import LoadedConfiguration
    from codec.evaluation import EvaluationAggregateReport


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
) -> Path:
    """Publish one initial/middle/final evaluation into its configured mapping."""

    from codec.experiment import repository_reference
    from codec.sit_task_basis_checkpoint_evaluation import (
        evaluate_checkpoint_in_session,
        open_task_basis_checkpoint_evaluation_session,
    )
    from codec.experiment import (
        load_task_basis_checkpoint,
        task_basis_checkpoint_policy,
        task_basis_telemetry_record_format,
    )
    from codec.evaluation import (
        EVALUATION_SERIES_CHECKPOINT_NAMES,
        bind_evaluation_aggregate_reports,
        load_evaluation_aggregate_report,
    )
    from codec.presentation import TASK_BASIS_EVALUATION_SERIES_FORMAT
    from codec.evaluation import (
        write_task_basis_training_trajectory,
    )
    from src.artifact_publication import write_json_atomic

    configuration = loaded_configuration.values
    policy = task_basis_checkpoint_policy(configuration)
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
        name: load_task_basis_checkpoint(checkpoint, policy)
        for name, checkpoint in checkpoints.items()
    }
    session = open_task_basis_checkpoint_evaluation_session(
        bound_checkpoints["initial"],
        configuration,
        device_name=device_name,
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
        telemetry_record_format=task_basis_telemetry_record_format(
            session.policy
        ),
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


def _evaluate_single_checkpoint(arguments: argparse.Namespace) -> Path:
    from codec.experiment import load_configuration, merge_configuration
    from codec.sit_task_basis_checkpoint_evaluation import evaluate_checkpoint

    loaded_configuration = load_configuration(arguments.configuration)
    match (arguments.source_member, arguments.source_identity):
        case (None, None):
            pass
        case (str() as source_member, list() as source_identities):
            loaded_configuration = loaded_configuration._replace(
                values=merge_configuration(
                    loaded_configuration.values,
                    {
                        "population": {
                            "evaluation": {
                                "members": {
                                    source_member: {
                                        "source_identities": source_identities,
                                    }
                                },
                            },
                        },
                    },
                ),
            )
        case malformed:
            raise ValueError(
                "--source-member and --source-identity must be supplied together: "
                f"{malformed!r}"
            )
    return evaluate_checkpoint(
        arguments.checkpoint,
        loaded_configuration.values,
        device_name=arguments.device,
        output_suffix=arguments.output_suffix,
        publish_artifacts=not arguments.omit_artifacts,
    )


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    checkpoint_parser = subparsers.add_parser(
        "checkpoint",
        help="Evaluate the configured task-basis row-PDF selection from one checkpoint.",
    )
    checkpoint_parser.add_argument("--checkpoint", type=Path, required=True)
    _add_common_arguments(checkpoint_parser)
    checkpoint_parser.add_argument("--output-suffix")
    checkpoint_parser.add_argument("--source-member")
    checkpoint_parser.add_argument("--source-identity", action="append", type=int)
    checkpoint_parser.add_argument("--omit-artifacts", action="store_true")

    series_parser = subparsers.add_parser(
        "series",
        help="Evaluate initial, middle, and final task-basis checkpoints.",
    )
    series_parser.add_argument("--checkpoint-directory", type=Path, required=True)
    _add_common_arguments(series_parser)

    arguments = parser.parse_args()
    match arguments.mode:
        case "checkpoint":
            print(_evaluate_single_checkpoint(arguments))
        case "series":
            from codec.experiment import load_configuration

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
