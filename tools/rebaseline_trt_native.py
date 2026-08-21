"""Re-baseline a measured round against WELL-CONFIGURED native TensorRT.

Per model: whole-network ONNX -> native engine (opt level 5, fp16+bf16,
timing cache) at each batch in the sweep; measure (a) warmed enqueueV3
on-stream and (b) warmed CUDA-GRAPH REPLAY — the runtime-overhead-free
number — with parity vs eager. Only NEW (model, trt-native@batch)
configs are measured; the round's stored candidates are not re-run
(one JIT per key stands). Output: a sidecar next to the round rows.

Every config here strengthens the baseline AND the portfolio: the same
engines are candidate bases for composition in future rounds.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import time

import torch
import timm

from direct_style import attempt, error_string, write_json_atomic
from harness_numerics import graphed_call, median_ms, parity_max_rel
from trt_native import native_trt_callable

BATCHES = (1, 8, 32)


def measure_model(name: str) -> dict:
    row = {"model": name, "batches": {}}
    model = timm.create_model(name, pretrained=False).cuda().eval()
    size = model.default_cfg["input_size"]
    for batch in BATCHES:
        entry: dict = {}
        x = torch.randn(batch, *size, device="cuda")
        with torch.inference_mode():
            reference = model(x).float()
        build_start = time.perf_counter()
        runner, config, reason = native_trt_callable(model, x)
        entry["build_s"] = round(time.perf_counter() - build_start, 1)
        entry["config"] = config
        if runner is None:
            entry["status"] = "unavailable"
            entry["reason"] = reason
            row["batches"][str(batch)] = entry
            continue
        with torch.inference_mode():
            out = runner(x).float()
        entry["parity_max_rel"] = parity_max_rel(out, reference)
        for _ in range(10):
            runner(x)
        entry["enqueue_ms"] = round(median_ms(runner, x), 4)
        replay, graph_error = graphed_call(runner, x)
        if replay is None:
            entry["replay"] = f"capture_failed: {graph_error[:120]}"
        else:
            with torch.inference_mode():
                replay_out = replay(x).float()
            entry["replay_parity"] = parity_max_rel(replay_out, reference)
            entry["replay_ms"] = round(median_ms(replay, x), 4)
        entry["status"] = "ok"
        row["batches"][str(batch)] = entry
        del runner
        torch.cuda.empty_cache()
    return row


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("models", help="JSON list of model names")
    parser.add_argument("out", help="sidecar output path")
    arguments = parser.parse_args()
    models = json.loads(Path(arguments.models).read_text())
    rows = []
    for name in models:
        row, error = attempt(measure_model, name)
        if row is None:
            row = {"model": name, "error": error}
        rows.append(row)
        print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()
    write_json_atomic(arguments.out, {"schema": 1, "sweep_batches": list(BATCHES),
                                      "methodology": "native ONNX whole-network, opt5, fp16+bf16, timing cache; warmed enqueueV3 + warmed CUDA-graph replay; parity vs eager",
                                      "rows": rows})


if __name__ == "__main__":
    main()
