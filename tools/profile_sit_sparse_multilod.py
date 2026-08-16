"""Profile the public sparse SIT trainer on its literal configured workload."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import torch

from train_sit_sparse_multilod import train


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--row-limit", type=int, default=80)
    parser.add_argument("--trace", type=Path)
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
    averages = profile.key_averages()
    print(averages.table(
        sort_by="self_cuda_time_total",
        row_limit=arguments.row_limit,
    ))
    print(averages.table(
        sort_by="self_cpu_time_total",
        row_limit=arguments.row_limit,
    ))
    if arguments.trace is not None:
        arguments.trace.parent.mkdir(parents=True, exist_ok=True)
        profile.export_chrome_trace(str(arguments.trace))


if __name__ == "__main__":
    main()
