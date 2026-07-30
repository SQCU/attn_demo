"""Render every periodic MPSAE evaluation checkpoint in step order."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.mpsae_checkpoint_evaluation import (  # noqa: E402
    evaluate_checkpoint,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint-directory", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-pattern",
        default="step_*.pt",
    )
    parser.add_argument("--device", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    arguments = parser.parse_args()

    checkpoint_directory = (
        arguments.checkpoint_directory.expanduser().resolve()
    )
    checkpoints = tuple(
        sorted(
            checkpoint_directory.glob(arguments.checkpoint_pattern)
        )
    )
    reports = tuple(
        evaluate_checkpoint(
            checkpoint,
            device_name=arguments.device,
        )
        for checkpoint in checkpoints
    )
    manifest = arguments.manifest.expanduser().resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_name(
        f"{manifest.name}.pending"
    )
    temporary.write_text(
        json.dumps(
            {
                "format": "mpsae_evaluation_series_v1",
                "checkpoint_directory": str(checkpoint_directory),
                "checkpoint_pattern": arguments.checkpoint_pattern,
                "checkpoints": [
                    str(checkpoint) for checkpoint in checkpoints
                ],
                "reports": [str(report) for report in reports],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    temporary.replace(manifest)
    print(manifest)


if __name__ == "__main__":
    main()
