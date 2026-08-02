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
    arguments = parser.parse_args()
    print(
        evaluate_checkpoint(
            arguments.checkpoint,
            device_name=arguments.device,
        )
    )


if __name__ == "__main__":
    main()
