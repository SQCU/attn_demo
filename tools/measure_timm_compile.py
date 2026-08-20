"""Measure real torch.compile behavior for a list of TIMM models on GPU.

Runs on an accelerator host. For each model name (JSON list, argv[1]):
instantiate (no pretrained weights), measure eager steady latency, then
``torch.compile`` and measure first-call (compile) time, steady compiled
latency, a batch-size-change recompile probe, and the dynamo counters the
compile actually produced (graph breaks with reasons, unique graphs,
captured calls). Results to argv[2] as JSON — the dynamic half of the
static↔dynamic correspondence ledger. No proxies: every number is from
executing the compiled program on the device.
"""

from __future__ import annotations

import json

from direct_style import error_string
import sys
import time

import torch
import timm


def median_ms(function, argument, iterations: int = 20) -> float:
    times = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function(argument)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def measure(name: str) -> dict:
    record: dict[str, object] = {"model": name}
    model = timm.create_model(name, pretrained=False).cuda().eval()
    size = model.default_cfg["input_size"]
    record["input_size"] = list(size)
    batch = torch.randn(8, *size, device="cuda")
    with torch.inference_mode():
        for _ in range(5):
            model(batch)
        record["eager_ms"] = median_ms(model, batch)

    torch._dynamo.reset()
    from torch._dynamo.utils import counters

    counters.clear()
    compiled = torch.compile(model)
    with torch.inference_mode():
        torch.cuda.synchronize()
        start = time.perf_counter()
        compiled(batch)
        torch.cuda.synchronize()
        record["compile_first_call_s"] = round(time.perf_counter() - start, 2)
        for _ in range(5):
            compiled(batch)
        record["compiled_ms"] = median_ms(compiled, batch)
        smaller = torch.randn(4, *size, device="cuda")
        torch.cuda.synchronize()
        start = time.perf_counter()
        compiled(smaller)
        torch.cuda.synchronize()
        record["batch_change_first_call_s"] = round(time.perf_counter() - start, 2)
    record["graph_breaks"] = int(sum(counters["graph_break"].values()))
    record["break_reasons"] = [key[:200] for key in list(counters["graph_break"].keys())[:16]]
    record["unique_graphs"] = int(counters["stats"].get("unique_graphs", 0))
    record["calls_captured"] = int(counters["stats"].get("calls_captured", 0))
    record["speedup"] = round(record["eager_ms"] / record["compiled_ms"], 3)
    record["eager_ms"] = round(record["eager_ms"], 3)
    record["compiled_ms"] = round(record["compiled_ms"], 3)
    return record


def main() -> None:
    names = json.loads(open(sys.argv[1]).read())
    results = []
    for name in names:
        try:
            record = measure(name)
        except Exception as error:  # a model that fails to compile is a data point
            record = {"model": name, "error": error_string(error)}
        finally:
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        results.append(record)
        print(json.dumps({k: record.get(k) for k in ("model", "speedup", "graph_breaks", "unique_graphs", "compile_first_call_s", "error")}), flush=True)
        open(sys.argv[2], "w").write(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
