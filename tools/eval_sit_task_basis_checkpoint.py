"""Evaluate every configured task-basis policy and rate from one checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_task_basis_checkpoint_evaluation import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-suffix")
    parser.add_argument("--sample-key", action="append", type=int)
    arguments = parser.parse_args()
    overrides = (
        None
        if arguments.sample_key is None
        else {"sample_keys": arguments.sample_key}
    )
    print(
        evaluate_checkpoint(
            arguments.checkpoint,
            device_name=arguments.device,
            evaluation_overrides=overrides,
            output_suffix=arguments.output_suffix,
        )
    )


if __name__ == "__main__":
    main()
