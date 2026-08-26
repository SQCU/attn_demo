"""Evaluate initial, middle, and final task-basis checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_task_basis_checkpoint_evaluation import evaluate_checkpoint
from codec.sit_configuration_io import load_configuration
from codec.task_basis_formats import TASK_BASIS_EVALUATION_SERIES_FORMAT
from codec.repository_paths import repository_reference
from codec.task_basis_training_trajectory import (
    write_task_basis_training_trajectory,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-directory", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--manifest", type=Path, required=True)
    arguments = parser.parse_args()

    configuration = load_configuration(arguments.configuration)
    checkpoint_directory = arguments.checkpoint_directory.expanduser().resolve()
    checkpoint_paths = []
    for path in (
        checkpoint_directory / "initial.pt",
        checkpoint_directory / "middle.pt",
        checkpoint_directory / "final.pt",
    ):
        match path.exists():
            case True:
                checkpoint_paths.append(path)
            case False:
                pass
    checkpoints = tuple(checkpoint_paths)
    match checkpoints:
        case ():
            raise FileNotFoundError(
                f"no initial, middle, or final checkpoints in {checkpoint_directory}"
            )
        case _:
            pass
    reports = tuple(
        evaluate_checkpoint(
            checkpoint,
            configuration,
            device_name=arguments.device,
            publish_artifacts=True,
        )
        for checkpoint in checkpoints
    )
    manifest = arguments.manifest.expanduser().resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    trajectory = write_task_basis_training_trajectory(
        reports,
        manifest.parent,
        configuration["presentation"],
        ROOT / str(configuration["telemetry"]["path"]),
    )
    pending = manifest.with_name(f"{manifest.name}.pending")
    pending.write_text(
        json.dumps(
            {
                "format": TASK_BASIS_EVALUATION_SERIES_FORMAT,
                "checkpoint_directory": repository_reference(
                    checkpoint_directory
                ),
                "checkpoints": [
                    repository_reference(path) for path in checkpoints
                ],
                "reports": [repository_reference(path) for path in reports],
                "training_trajectory": repository_reference(trajectory),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    pending.replace(manifest)
    print(manifest)


match __name__:
    case "__main__":
        main()
    case _:
        pass
