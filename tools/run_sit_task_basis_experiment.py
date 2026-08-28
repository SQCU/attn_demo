"""Run training and its complete retained evaluation as one remote workload."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_configuration_io import load_configuration
from tools.eval_sit_task_basis_training_series import evaluate_training_series
from tools.retention_context import require_retention_invocation
from tools.train_sit_task_basis import train


def run_task_basis_experiment(
    configuration_path: Path,
) -> Path:
    """Train, evaluate every retained checkpoint, and return the figure manifest."""

    require_retention_invocation()
    configuration_path = configuration_path.expanduser().resolve()
    configuration = load_configuration(configuration_path)
    train(configuration_path)
    checkpoint_directory = ROOT / str(
        configuration["checkpoint"]["directory"]
    )
    return evaluate_training_series(
        checkpoint_directory,
        configuration_path,
        "cuda:0",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configuration", type=Path)
    arguments = parser.parse_args()
    print(run_task_basis_experiment(arguments.configuration))


match __name__:
    case "__main__":
        main()
    case _:
        pass
