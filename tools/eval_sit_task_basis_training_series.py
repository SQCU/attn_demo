"""Evaluate initial, middle, and final task-basis checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_task_basis_checkpoint_evaluation import evaluate_checkpoint
from codec.sit_configuration_io import load_configuration
from codec.task_basis_formats import TASK_BASIS_EVALUATION_SERIES_FORMAT
from codec.task_basis_matched_wallclock import (
    EVALUATION_SERIES_CHECKPOINT_NAMES,
    preflight_task_basis_matched_wallclock_configuration,
    task_basis_evaluation_series_scope,
    tombstone_task_basis_matched_wallclock_relation,
    write_task_basis_matched_wallclock_relation,
)
from codec.repository_paths import repository_reference
from codec.task_basis_training_trajectory import (
    write_task_basis_training_trajectory,
)
from tools.direct_style import write_json_atomic
from tools.retention_context import require_retention_invocation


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
    tombstone_task_basis_matched_wallclock_relation(output_directory)
    preflight_task_basis_matched_wallclock_configuration(configuration)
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
    reports = {
        name: evaluate_checkpoint(
            checkpoint,
            configuration,
            device_name=device_name,
            publish_artifacts=True,
        )
        for name, checkpoint in checkpoints.items()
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
    evaluation_scope = task_basis_evaluation_series_scope(
        checkpoint_directory_reference,
        checkpoint_references,
        report_references,
    )
    match evaluation_scope:
        case "joint_source":
            matched_wallclock = write_task_basis_matched_wallclock_relation(
                checkpoint_directory_reference,
                checkpoint_references,
                report_references,
                output_directory,
                configuration["evaluation"],
                configuration["presentation"],
                float(configuration["training"]["maximum_training_seconds"]),
            )
        case "single_source":
            matched_wallclock = None
    match matched_wallclock:
        case None:
            matched_wallclock_reference = None
        case Path() as relation_path:
            matched_wallclock_reference = repository_reference(relation_path)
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
            "matched_wallclock_relation": matched_wallclock_reference,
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
