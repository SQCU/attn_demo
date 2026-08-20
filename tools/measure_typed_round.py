"""Measure a fresh round's typed-precision plans on GPU: parity + speed.

argv[1] = JSON {model_name: plan_path}; argv[2] = output JSON.

Per model (one JIT per (model, config) key, rows immutable):
* bf16 baseline: eager and compiled(default) under autocast bf16;
* typed-fp8 plan: certified sites swapped by ``apply_precision_plan``,
  eager and compiled(default);
* parity: max relative output difference vs the bf16 baseline on one
  fixed input (the a-posteriori validity check that licenses the plan).
"""

from __future__ import annotations

import json

from direct_style import error_string
import sys
import time

import torch
import timm

sys.path.insert(0, ".")
from apply_precision_plan import apply_plan  # noqa: E402

from harness_numerics import apply_numeric_config  # noqa: E402

NUMERIC_CONFIG = apply_numeric_config()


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


GEMM_TOKENS = ("gemm", "matmul", "cutlass", "wgmma", "nvjet", "attention", "flash", "mha", "tile")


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
    gemm_us = other_us = 0.0
    for event in prof.key_averages():
        duration = event.self_device_time_total
        if duration <= 0:
            continue
        if any(token in event.key.lower() for token in GEMM_TOKENS):
            gemm_us += duration
        else:
            other_us += duration
    total = gemm_us + other_us
    return {"gemm_fraction": round(gemm_us / total, 3) if total else None}


def autocast_call(model):
    def call(argument):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(argument)

    return call


def measure(name: str, plan: dict) -> dict:
    record: dict[str, object] = {"model": name, "batch": 8, "numeric_config": NUMERIC_CONFIG}
    model = timm.create_model(name, pretrained=False).cuda().eval()
    size = model.default_cfg["input_size"]
    batch = torch.randn(8, *size, device="cuda")
    baseline = autocast_call(model)
    with torch.inference_mode():
        for _ in range(5):
            baseline(batch)
        record["bf16_eager_ms"] = median_ms(baseline, batch)
        reference = baseline(batch).float()
    record["bf16_decomposition"] = kernel_decomposition(baseline, batch)
    torch._dynamo.reset()
    compiled = torch.compile(baseline)
    with torch.inference_mode():
        start = time.perf_counter()
        compiled(batch)
        torch.cuda.synchronize()
        record["bf16_compile_s"] = round(time.perf_counter() - start, 2)
        record["bf16_compiled_ms"] = median_ms(compiled, batch)

    swapped = apply_plan(model, plan)
    record["swapped_sites"] = len(swapped)
    record["swapped_examples"] = swapped[:6]
    if not swapped:
        return record
    model.cuda()
    typed = autocast_call(model)
    with torch.inference_mode():
        for _ in range(5):
            typed(batch)
        record["fp8plan_eager_ms"] = median_ms(typed, batch)
        outputs = typed(batch).float()
        record["parity_max_rel"] = round(
            ((outputs - reference).abs().max() / (reference.abs().max() + 1e-8)).item(), 5
        )
    torch._dynamo.reset()
    typed_compiled = torch.compile(typed)
    with torch.inference_mode():
        start = time.perf_counter()
        typed_compiled(batch)
        torch.cuda.synchronize()
        record["fp8plan_compile_s"] = round(time.perf_counter() - start, 2)
        record["fp8plan_compiled_ms"] = median_ms(typed_compiled, batch)
    record["plan_speedup_compiled"] = round(
        record["bf16_compiled_ms"] / record["fp8plan_compiled_ms"], 3
    )
    # The assertion target: composed typed lowering vs the torch.compile
    # backend on the same model.
    record["plan_eager_vs_torch_compile"] = round(
        record["bf16_compiled_ms"] / record["fp8plan_eager_ms"], 3
    )
    return record


def main() -> None:
    manifest = json.loads(open(sys.argv[1]).read())
    results = []
    for name, plan_path in manifest.items():
        plan = json.loads(open(plan_path).read())
        try:
            record = measure(name, plan)
        except Exception as error:
            record = {"model": name, "error": error_string(error)}
        finally:
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        results.append(record)
        print(json.dumps(record), flush=True)
        open(sys.argv[2], "w").write(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
