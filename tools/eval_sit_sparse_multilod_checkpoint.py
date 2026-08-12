"""Evaluate a counted sparse multi-LOD SIT checkpoint."""

from argparse import ArgumentParser
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_sparse_multilod_checkpoint_evaluation import (  # noqa: E402
    evaluate_checkpoint,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile")
    parser.add_argument("--route-mode")
    parser.add_argument("--last-complete-scales", type=int)
    parser.add_argument("--output-suffix")
    arguments = parser.parse_args()
    print(
        evaluate_checkpoint(
            arguments.checkpoint,
            device_name=arguments.device,
            evaluation_profile=arguments.profile,
            output_suffix=arguments.output_suffix,
            last_complete_scales=arguments.last_complete_scales,
            route_mode=arguments.route_mode,
        )
    )


if __name__ == "__main__":
    main()
