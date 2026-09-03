"""Run the configured task-basis training policy and retained evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import LoadedConfiguration, load_configuration
from codec.task_basis_checkpoint_state import task_basis_checkpoint_policy
from tools.eval_sit_task_basis_training_series import evaluate_training_series
from tools.train_sit_task_basis import train as train_autoencoder
from tools.train_sit_task_basis_autoembedding import (
    train as train_autoembedding,
)


def run_task_basis_training(
    loaded_configuration: LoadedConfiguration,
) -> Path:
    """Execute the declared algorithm and evaluate its retained checkpoints."""

    configuration = loaded_configuration.values
    match task_basis_checkpoint_policy(configuration):
        case "complete_autoencoder":
            train_autoencoder(loaded_configuration)
        case "production_autoembedding":
            train_autoembedding(loaded_configuration)
    return evaluate_training_series(
        ROOT / str(configuration["checkpoint"]["directory"]),
        loaded_configuration,
        "cuda:0",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configuration", type=Path)
    arguments = parser.parse_args()
    print(run_task_basis_training(load_configuration(arguments.configuration)))


match __name__:
    case "__main__":
        main()
    case _:
        pass
