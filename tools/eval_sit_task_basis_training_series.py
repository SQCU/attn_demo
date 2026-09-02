"""Evaluate initial, middle, and final task-basis checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from collections.abc import Mapping


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_task_basis_checkpoint_evaluation import (
    evaluate_checkpoint_in_session,
    open_task_basis_checkpoint_evaluation_session,
)
from codec.sit_configuration_io import load_configuration
from codec.task_basis_checkpoint_state import load_task_basis_checkpoint_envelope
from codec.task_basis_formats import (
    TASK_BASIS_EVALUATION_FORMAT,
    TASK_BASIS_EVALUATION_SERIES_FORMAT,
)
from codec.repository_paths import repository_reference
from codec.task_basis_training_trajectory import (
    write_task_basis_training_trajectory,
)
from codec.artifact_publication import write_json_atomic
from tools.retention_context import require_retention_invocation


EVALUATION_SERIES_CHECKPOINT_NAMES = ("initial", "middle", "final")


def _evaluation_series_scope(report_paths: tuple[Path, ...]) -> str:
    scopes = []
    for path in report_paths:
        match json.loads(path.read_text()):
            case {
                "format": TASK_BASIS_EVALUATION_FORMAT,
                "evaluation_scope": str() as scope,
            }:
                scopes.append(scope)
            case Mapping() as malformed:
                raise TypeError(
                    f"checkpoint report has no evaluation scope: {path}: "
                    f"{malformed!r}"
                )
            case malformed:
                raise TypeError(
                    f"checkpoint report is not a mapping: {path}: {malformed!r}"
                )
    match tuple(scopes):
        case ("single_source", "single_source", "single_source"):
            return "single_source"
        case ("joint_source", "joint_source", "joint_source"):
            return "joint_source"
        case malformed:
            raise ValueError(
                "initial/middle/final checkpoint reports disagree on evaluation "
                f"scope: {malformed!r}"
            )


def evaluate_training_series(
    checkpoint_directory: Path,
    configuration_path: Path,
    device_name: str,
) -> Path:
    """Publish one initial/middle/final evaluation into its configured mapping."""

    require_retention_invocation()
    configuration_path = configuration_path.expanduser().resolve()
    configuration = load_configuration(configuration_path)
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
            "configuration": repository_reference(configuration_path),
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
    envelopes = {
        name: load_task_basis_checkpoint_envelope(checkpoint)
        for name, checkpoint in checkpoints.items()
    }
    session = open_task_basis_checkpoint_evaluation_session(
        envelopes["initial"],
        configuration,
        device_name=device_name,
    )
    reports = {
        name: evaluate_checkpoint_in_session(
            checkpoints[name],
            envelope,
            session,
            publish_artifacts=True,
        )
        for name, envelope in envelopes.items()
    }
    trajectory = write_task_basis_training_trajectory(
        tuple(reports.values()),
        output_directory,
        configuration["presentation"],
        ROOT / str(configuration["telemetry"]["path"]),
    )
    checkpoint_directory_reference = repository_reference(checkpoint_directory)
    checkpoint_references = {
        name: repository_reference(path) for name, path in checkpoints.items()
    }
    report_references = {
        name: repository_reference(path) for name, path in reports.items()
    }
    evaluation_scope = _evaluation_series_scope(tuple(reports.values()))
    write_json_atomic(
        manifest,
        {
            "format": TASK_BASIS_EVALUATION_SERIES_FORMAT,
            "status": "complete",
            "evaluation_scope": evaluation_scope,
            "checkpoint_directory": checkpoint_directory_reference,
            "configuration": repository_reference(configuration_path),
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
    print(
        evaluate_training_series(
            arguments.checkpoint_directory,
            arguments.configuration,
            arguments.device,
        )
    )


match __name__:
    case "__main__":
        main()
    case _:
        pass
