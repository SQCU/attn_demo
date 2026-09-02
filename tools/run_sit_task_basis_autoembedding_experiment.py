"""Train and completely evaluate the production coefficient-affine policy."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import LoadedConfiguration, load_configuration
from tools.eval_sit_task_basis_training_series import (
    evaluate_training_series,
)
from tools.retention_context import require_retention_invocation
from tools.train_sit_task_basis_autoembedding import train


def run_task_basis_autoembedding_experiment(
    loaded_configuration: LoadedConfiguration,
) -> Path:
    """Train, evaluate initial/middle/final, and return retained evidence."""

    require_retention_invocation()
    configuration = loaded_configuration.values
    train(loaded_configuration)
    return evaluate_training_series(
        ROOT / str(configuration["checkpoint"]["directory"]),
        loaded_configuration,
        "cuda:0",
        policy="production_autoembedding",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configuration", type=Path)
    arguments = parser.parse_args()
    print(
        run_task_basis_autoembedding_experiment(
            load_configuration(arguments.configuration)
        )
    )


match __name__:
    case "__main__":
        main()
    case _:
        pass
