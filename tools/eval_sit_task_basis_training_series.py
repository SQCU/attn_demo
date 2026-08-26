"""Evaluate initial, middle, and final task-basis checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_task_basis_checkpoint_evaluation import evaluate_checkpoint
from codec.task_basis_formats import TASK_BASIS_EVALUATION_SERIES_FORMAT
from codec.task_basis_training_trajectory import (
    write_task_basis_training_trajectory,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-directory", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--manifest", type=Path, required=True)
    arguments = parser.parse_args()

    checkpoint_directory = arguments.checkpoint_directory.expanduser().resolve()
    checkpoints = tuple(
        path
        for path in (
            checkpoint_directory / "initial.pt",
            checkpoint_directory / "middle.pt",
            checkpoint_directory / "final.pt",
        )
        if path.exists()
    )
    reports = tuple(
        evaluate_checkpoint(checkpoint, device_name=arguments.device)
        for checkpoint in checkpoints
    )
    manifest = arguments.manifest.expanduser().resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    pending = manifest.with_name(f"{manifest.name}.pending")
    pending.write_text(
        json.dumps(
            {
                "format": TASK_BASIS_EVALUATION_SERIES_FORMAT,
                "checkpoint_directory": str(checkpoint_directory),
                "checkpoints": [str(path) for path in checkpoints],
                "reports": [str(path) for path in reports],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    pending.replace(manifest)
    write_task_basis_training_trajectory(reports, manifest.parent)
    print(manifest)


if __name__ == "__main__":
    main()
