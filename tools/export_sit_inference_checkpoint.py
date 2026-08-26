"""Strip optimizer state from a complete task-basis SiT checkpoint."""

from __future__ import annotations

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.task_basis_formats import TASK_BASIS_CHECKPOINT_FORMAT


INFERENCE_FIELDS = (
    "format",
    "model_state_scope",
    "configuration",
    "model_state",
    "training_state",
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    source = torch.load(
        arguments.checkpoint.expanduser().resolve(),
        map_location="cpu",
        weights_only=False,
    )
    if source["format"] != TASK_BASIS_CHECKPOINT_FORMAT:
        raise ValueError(
            "inference export accepts only complete task-basis checkpoints"
        )
    exported = {name: source[name] for name in INFERENCE_FIELDS}
    exported["checkpoint_role"] = "task_basis_inference_export"
    destination = arguments.out.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(exported, temporary)
    os.replace(temporary, destination)
    print(destination)


if __name__ == "__main__":
    main()
