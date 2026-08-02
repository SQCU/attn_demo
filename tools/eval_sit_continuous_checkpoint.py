"""Evaluate one continuous Morton-causal SIT checkpoint."""

from argparse import ArgumentParser
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_checkpoint_evaluation import (  # noqa: E402
    evaluate_checkpoint,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--geometry-side", type=int)
    parser.add_argument("--evidence-side", type=int)
    parser.add_argument("--output-suffix")
    arguments = parser.parse_args()
    evaluation_overrides = {
        name: value
        for name, value in (
            ("geometry_side", arguments.geometry_side),
            ("evidence_side", arguments.evidence_side),
        )
        if value is not None
    }
    print(
        evaluate_checkpoint(
            arguments.checkpoint,
            device_name=arguments.device,
            evaluation_overrides=evaluation_overrides,
            output_suffix=arguments.output_suffix,
        )
    )


if __name__ == "__main__":
    main()
