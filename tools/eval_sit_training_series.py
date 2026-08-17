"""Render random-init, periodic, and final SIT checkpoint anchors."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_checkpoint_evaluation import (  # noqa: E402
    evaluate_checkpoint,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint-directory", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--last-complete-scales", type=int)
    parser.add_argument("--profile", action="append")
    arguments = parser.parse_args()

    checkpoint_directory = (
        arguments.checkpoint_directory.expanduser().resolve()
    )
    checkpoints = tuple(
        path
        for path in (
            checkpoint_directory / "initial.pt",
            *sorted(checkpoint_directory.glob("step_*.pt")),
            *sorted(checkpoint_directory.glob("*_evaluation_step_*.pt")),
            checkpoint_directory / "final.pt",
        )
        if path.exists()
    )
    profiles = tuple(arguments.profile or (None,))
    reports = tuple(
        evaluate_checkpoint(
            checkpoint,
            device_name=arguments.device,
            evaluation_profile=profile,
            output_suffix=profile,
            last_complete_scales=arguments.last_complete_scales,
        )
        for checkpoint in checkpoints
        for profile in profiles
    )
    manifest = arguments.manifest.expanduser().resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_name(f"{manifest.name}.pending")
    temporary.write_text(
        json.dumps(
            {
                "format": "sit_continuous_evaluation_series_v1",
                "checkpoint_directory": str(checkpoint_directory),
                "checkpoints": [str(path) for path in checkpoints],
                "profiles": list(profiles),
                "reports": [str(path) for path in reports],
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
