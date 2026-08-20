"""Backend-vs-backend measurement: typed backend vs inductor, one JIT each.

argv[1] = JSON {model: plan_path}; argv[2] = output JSON. Per model:
inductor row (torch.compile backend="inductor"), typed row
(torch.compile backend=typed_backend(plan)), parity between the two
compiled outputs on one fixed input, and the rewrite report.
"""

from __future__ import annotations

import json
import sys
import time

import torch
import timm

sys.path.insert(0, ".")
from typed_backend import typed_backend  # noqa: E402
import inductor_counterfactual  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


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


def autocast_call(model):
    def call(argument):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(argument)

    return call


def measure(name: str, plan: dict) -> dict:
    record: dict[str, object] = {"model": name, "batch": 8}
    model = timm.create_model(name, pretrained=False).cuda().eval()
    size = model.default_cfg["input_size"]
    batch = torch.randn(8, *size, device="cuda")
    call = autocast_call(model)

    torch._dynamo.reset()
    inductor = torch.compile(call, backend="inductor")
    inductor_counterfactual.SNAPSHOTS.clear()
    with inductor_counterfactual.capture():
        with torch.inference_mode():
            start = time.perf_counter()
            inductor(batch)
            torch.cuda.synchronize()
            record["inductor_compile_s"] = round(time.perf_counter() - start, 2)
    with torch.inference_mode():
        for _ in range(5):
            inductor(batch)
        record["inductor_ms"] = median_ms(inductor, batch)
        reference = inductor(batch).float()
    snapshot = {"kernels": [k for s_ in inductor_counterfactual.SNAPSHOTS for k in s_.get("kernels", [])]}
    record["inductor_kernels"] = len(snapshot["kernels"])
    predictions = inductor_counterfactual.predict_interventions(plan, snapshot)
    record["predictions"] = {
        "cutile_chain": predictions["cutile_chain"],
        "fp8": predictions["fp8"],
        "vetoed": len(predictions["vetoed"]),
        "veto_reasons": [v["reason"] for v in predictions["vetoed"]][:6],
    }
    # Restrict the plan to the authorized interventions: no prediction, no rewrite.
    authorized_chain_sites = {c["site"] for c in predictions["cutile_chain"]}
    authorized_fp8_sites = {c["site"] for c in predictions["fp8"]}
    plan = dict(plan)
    plan["fused_chains"] = [c for c in plan.get("fused_chains", []) if c.get("site") in authorized_chain_sites]
    plan["plan"] = [
        e for e in plan.get("plan", [])
        if e.get("rung") not in ("fp8_e4m3", "nvfp4") or e["site"] in authorized_fp8_sites
    ]
    if not authorized_chain_sites and not authorized_fp8_sites:
        record["typed_row"] = "skipped: no authorized interventions (correct null behavior)"
        return record

    torch._dynamo.reset()
    backend = typed_backend(plan)
    typed = torch.compile(call, backend=backend)
    with torch.inference_mode():
        start = time.perf_counter()
        typed(batch)
        torch.cuda.synchronize()
        record["typed_compile_s"] = round(time.perf_counter() - start, 2)
        for _ in range(5):
            typed(batch)
        record["typed_ms"] = median_ms(typed, batch)
        outputs = typed(batch).float()
    record["rewrites"] = dict(backend.report)
    record["typed_vs_inductor"] = round(record["inductor_ms"] / record["typed_ms"], 3)
    record["parity_max_rel"] = round(
        ((outputs - reference).abs().max() / (reference.abs().max() + 1e-8)).item(), 5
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
            record = {"model": name, "error": f"{type(error).__name__}: {error}"[:300]}
        finally:
            torch._dynamo.reset()
            torch.cuda.empty_cache()
        results.append(record)
        print(json.dumps(record), flush=True)
        open(sys.argv[2], "w").write(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
