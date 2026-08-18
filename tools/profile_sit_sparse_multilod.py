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
            fold_index=None,
            resume_path=None,
            deployment_path=None,
            island_name=None,
        )
    averages = profile.key_averages()
    print(averages.table(
        sort_by="self_cuda_time_total",
        row_limit=arguments.row_limit,
    ))
    # Device-time split by kernel family: where a whole-forward compiler could
    # act (aten pointwise/reshape glue) versus opaque libraries and Triton.
    families = {}
    for row in averages:
        cuda = float(getattr(row, "self_device_time_total", getattr(row, "self_cuda_time_total", 0.0)))
        if cuda <= 0.0 or row.key.startswith("cuda") or row.key.startswith("Memcpy"):
            continue
        key = row.key
        if key.startswith("triton_") or key.startswith("_") or "_kernel" in key:
            family = "triton/custom"
        elif "gemm" in key.lower() or "cutlass" in key.lower() or "sm120" in key.lower() or "sm90" in key.lower() or "nvjet" in key.lower():
            family = "gemm/cutlass"
        elif key.startswith("aten::") or "elementwise_kernel" in key or "vectorized" in key or "reduce_kernel" in key or "index" in key.lower():
            family = "aten"
        else:
            family = "other"
        families[family] = families.get(family, 0.0) + cuda
    total = sum(families.values()) or 1.0
    print("device time by family (us, share):")
    for family, value in sorted(families.items(), key=lambda kv: -kv[1]):
        print(f"  {family:14s} {value:14.0f} {value / total:6.1%}")
    print(averages.table(
        sort_by="self_cpu_time_total",
        row_limit=arguments.row_limit,
    ))
    if arguments.trace is not None:
        arguments.trace.parent.mkdir(parents=True, exist_ok=True)
        profile.export_chrome_trace(str(arguments.trace))


if __name__ == "__main__":
    main()
