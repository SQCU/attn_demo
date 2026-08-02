"""Strip optimizer-only state from a directly evaluable SIT checkpoint."""

from __future__ import annotations

from argparse import ArgumentParser
import os
from pathlib import Path

import torch


INFERENCE_FIELDS = (
    "format",
    "checkpoint_role",
    "configuration",
    "configuration_sha256",
    "patch_dimensions",
    "model_state",
    "critical_batch_state",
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
    exported = {name: source[name] for name in INFERENCE_FIELDS}
    exported["checkpoint_role"] = (
        f"{source['checkpoint_role']}_inference_export"
    )
    destination = arguments.out.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(exported, temporary)
    os.replace(temporary, destination)
    print(destination)


if __name__ == "__main__":
    main()
