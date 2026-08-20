"""Measure the torch.compile backend-config lever stack per model on GPU.

For each model: eager baseline, then one JIT per backend configuration
(``default``, ``reduce-overhead``, ``max-autotune-no-cudagraphs``,
``max-autotune``) — each (model, config) pair is measured exactly once and
its row is immutable; compiler-side analyses re-join against these rows
without ever re-JIT-ing. Also records a kernel-time decomposition
(GEMM-class vs other vs gap) for eager and default-compiled execution via
torch.profiler, which bounds what non-GEMM elimination can buy on
matmul-bound programs, plus the dynamo counters each compile produced
(graph breaks with reasons, unique graphs, captured calls — absorbed from
the retired measure_timm_compile harness). Measurement primitives,
numerics, and the row loop come from harness_numerics (the single
measurement authority); the numeric-config stamp lands in every row.

argv[1] = JSON list of timm model names; argv[2] = output JSON.
"""

from __future__ import annotations

import json
import os
import sys

import torch

from direct_style import error_string
from harness_numerics import (
    BATCH,
    apply_numeric_config,
    autocast_call,
    kernel_decomposition,
    measure_rows,
    median_ms,
    model_and_batch,
    timed_first_call,
)

# Numerics refinement is part of the backend-config key: rows measured
# under TF32 are distinct immutable ledger rows, never overwrites. Both
# TF32 flags are set (not bypassed) so the stamped state is the whole
# numeric configuration, not whatever the process inherited.
# ALLOW_TF32=1 forces TF32 on; otherwise observe process defaults
# (baseline behavior — cudnn TF32 defaults on; never silently force off).
NUMERIC_CONFIG = apply_numeric_config(tf32=True if os.environ.get("ALLOW_TF32") == "1" else None)

MODES = tuple(
    os.environ.get("MODES_OVERRIDE", "default,reduce-overhead,max-autotune-no-cudagraphs,max-autotune").split(",")
)

AUTOCAST_BF16 = os.environ.get("AUTOCAST_BF16") == "1"

PROFILE_ITERATIONS = 5


def profiled_decomposition(function, argument, iterations: int = PROFILE_ITERATIONS) -> dict:
    """Warm up, profile ``iterations`` calls, and split kernel time via
    harness_numerics.kernel_decomposition (the GEMM_TOKENS authority).
    Keeps this harness's per-iteration row keys, dividing the authority's
    total microseconds by the profiled iteration count."""

    from torch.profiler import ProfilerActivity, profile

    with torch.inference_mode():
        for _ in range(3):
            function(argument)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(iterations):
                function(argument)
            torch.cuda.synchronize()
    split = kernel_decomposition(prof)
    return {
        "gemm_us_per_iter": round(split["gemm_us"] / iterations, 1),
        "other_us_per_iter": round(split["other_us"] / iterations, 1),
        "gemm_fraction": split["gemm_fraction"],
    }


def measure(name: str, entry=None) -> dict:
    record: dict[str, object] = {
        "model": name,
        "batch": BATCH,
        "autocast_bf16": AUTOCAST_BF16,
        "numeric_config": NUMERIC_CONFIG,
    }
    model, batch, _input_size = model_and_batch(name)
    call = autocast_call(model) if AUTOCAST_BF16 else model
    with torch.inference_mode():
        for _ in range(5):
            call(batch)
        record["eager_ms"] = median_ms(call, batch)
    record["eager_decomposition"] = profiled_decomposition(call, batch)
    from torch._dynamo.utils import counters

    for mode in MODES:
        row: dict[str, object] = {}
        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(call, mode=mode)
        try:
            with torch.inference_mode():
                row["compile_first_call_s"] = timed_first_call(compiled, batch)
                for _ in range(5):
                    compiled(batch)
                row["ms"] = median_ms(compiled, batch)
            row["speedup"] = round(record["eager_ms"] / row["ms"], 3)
            # Dynamo counters block; break_reasons/unique_graphs/calls_captured
            # absorbed from the retired measure_timm_compile harness.
            row["graph_breaks"] = int(sum(counters["graph_break"].values()))
            row["break_reasons"] = [key[:200] for key in list(counters["graph_break"].keys())[:16]]
            row["unique_graphs"] = int(counters["stats"].get("unique_graphs", 0))
            row["calls_captured"] = int(counters["stats"].get("calls_captured", 0))
            if mode == "default":
                record["compiled_decomposition"] = profiled_decomposition(compiled, batch)
        except Exception as error:
            row["error"] = error_string(error)
        record[mode] = row
    return record


def main() -> None:
    names = json.loads(open(sys.argv[1]).read())
    measure_rows(
        ((name, None) for name in names),
        measure,
        sys.argv[2],
        cleanup=lambda: (torch._dynamo.reset(), torch.cuda.empty_cache()),
    )


if __name__ == "__main__":
    main()
