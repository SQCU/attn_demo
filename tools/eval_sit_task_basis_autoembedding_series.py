"""Retain one production-autoembedding series for the joint source model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_task_basis_autoembedding_evaluation import (
    CHECKPOINT_NAMES,
    evaluate_production_autoembedding_series,
)


def _checkpoint_mapping(values: list[str]) -> dict[str, Path]:
    parsed = {}
    for value in values:
        match value.partition("="):
            case (str() as name, "=", str() as reference):
                parsed[name] = Path(reference)
            case malformed:
                raise ValueError(
                    "checkpoint operand is not name=path: "
                    f"{malformed!r}"
                )
    match tuple(parsed):
        case ("initial", "middle", "final"):
            return {name: parsed[name] for name in CHECKPOINT_NAMES}
        case malformed:
            raise ValueError(
                "checkpoint operands must be ordered initial, middle, final: "
                f"{malformed!r}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    print(
        evaluate_production_autoembedding_series(
            arguments.configuration,
            _checkpoint_mapping(arguments.checkpoint),
            arguments.output_directory,
            device_name=arguments.device,
        )
    )


match __name__:
    case "__main__":
        main()
    case _:
        pass
