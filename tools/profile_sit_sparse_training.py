"""Profile the public sparse trainer without replacing any model/data interface."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from train_sit_sparse_multilod import train


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    with torch.profiler.profile(
        activities=(
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ),
        record_shapes=True,
        profile_memory=True,
    ) as profile:
        train(
            arguments.configuration,
            resume_path=None,
            deployment_path=None,
            island_name=None,
        )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        profile.key_averages(group_by_input_shape=True).table(
            sort_by="self_cuda_time_total",
            row_limit=200,
        )
    )


if __name__ == "__main__":
    main()
