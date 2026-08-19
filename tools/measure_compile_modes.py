"""Measure the torch.compile backend-config lever stack per model on GPU.

For each model: eager baseline, then one JIT per backend configuration
(``default``, ``reduce-overhead``, ``max-autotune-no-cudagraphs``,
``max-autotune``) — each (model, config) pair is measured exactly once and
its row is immutable; compiler-side analyses re-join against these rows
without ever re-JIT-ing. Also records a kernel-time decomposition
(GEMM-class vs other vs gap) for eager and default-compiled execution via
torch.profiler, which bounds what non-GEMM elimination can buy on
matmul-bound programs.

argv[1] = JSON list of timm model names; argv[2] = output JSON.
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch
import timm

# Numerics refinement is part of the backend-config key: rows measured
# under TF32 are distinct immutable ledger rows, never overwrites.
if os.environ.get("ALLOW_TF32") == "1":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

MODES = tuple(
    os.environ.get("MODES_OVERRIDE", "default,reduce-overhead,max-autotune-no-cudagraphs,max-autotune").split(",")
)
GEMM_TOKENS = ("gemm", "matmul", "cutlass", "wgmma", "nvjet", "attention", "flash", "mha")


def median_ms(function, argument, iterations: int = 20) -> float:
    times = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function(argument)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    times.sort()
    return round(times[len(times) // 2], 3)


def kernel_decomposition(function, argument) -> dict:
    from torch.profiler import ProfilerActivity, profile

    with torch.inference_mode():
        for _ in range(3):
            function(argument)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                function(argument)
            torch.cuda.synchronize()
    gemm_us = 0.0
    other_us = 0.0
    for event in prof.key_averages():
        if event.device_type is None or "cuda" not in str(event.device_type).lower():
            continue
        duration = event.self_device_time_total
        if duration <= 0:
            continue
        name = event.key.lower()
        if any(token in name for token in GEMM_TOKENS):
            gemm_us += duration
        else:
            other_us += duration
    total = gemm_us + other_us
    return {
        "gemm_us_per_iter": round(gemm_us / 5, 1),
        "other_us_per_iter": round(other_us / 5, 1),
        "gemm_fraction": round(gemm_us / total, 3) if total else None,
    }


AUTOCAST_BF16 = os.environ.get("AUTOCAST_BF16") == "1"


def maybe_autocast(function):
    if not AUTOCAST_BF16:
        return function

    def wrapped(argument):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return function(argument)

    return wrapped


def measure(name: str) -> dict:
    record: dict[str, object] = {"model": name, "batch": 8, "autocast_bf16": AUTOCAST_BF16}
    model = timm.create_model(name, pretrained=False).cuda().eval()
    size = model.default_cfg["input_size"]
    batch = torch.randn(8, *size, device="cuda")
    model = maybe_autocast(model) if AUTOCAST_BF16 else model
    with torch.inference_mode():
        for _ in range(5):
            model(batch)
        record["eager_ms"] = median_ms(model, batch)
    record["eager_decomposition"] = kernel_decomposition(model, batch)
    for mode in MODES:
        row: dict[str, object] = {}
        torch._dynamo.reset()
        from torch._dynamo.utils import counters

        counters.clear()
        compiled = torch.compile(model, mode=mode)
        try:
            with torch.inference_mode():
                torch.cuda.synchronize()
                start = time.perf_counter()
                compiled(batch)
                torch.cuda.synchronize()
                row["compile_first_call_s"] = round(time.perf_counter() - start, 2)
                for _ in range(5):
                    compiled(batch)
                row["ms"] = median_ms(compiled, batch)
            row["speedup"] = round(record["eager_ms"] / row["ms"], 3)
            row["graph_breaks"] = int(sum(counters["graph_break"].values()))
            if mode == "default":
                record["compiled_decomposition"] = kernel_decomposition(compiled, batch)
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"[:240]
        record[mode] = row
    return record


def main() -> None:
    names = json.loads(open(sys.argv[1]).read())
    results = []
    for name in names:
        try:
            record = measure(name)
        except Exception as error:
            record = {"model": name, "error": f"{type(error).__name__}: {error}"[:300]}
        finally:
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        results.append(record)
        print(json.dumps({k: (record.get(k, {}).get("speedup") if isinstance(record.get(k), dict) and k in MODES else record.get(k)) for k in ("model", "eager_ms", *MODES)}), flush=True)
        open(sys.argv[2], "w").write(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
