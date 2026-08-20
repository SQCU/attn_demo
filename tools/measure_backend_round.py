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
from typed_backend import make_typed_backend, merged_report, reset_constants  # noqa: E402
from direct_style import attempt, error_string  # noqa: E402
import inductor_counterfactual  # noqa: E402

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


def autocast_call(model):
    def call(argument):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(argument)

    return call


PARITY_TOLERANCE = 0.05  # fp8-rung certificate: beyond this, roll back


def measure(name: str, plan: dict) -> dict:
    record: dict[str, object] = {"model": name, "batch": 8, "numeric_config": NUMERIC_CONFIG}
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
    backend, typed_reports = make_typed_backend(plan)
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
    record["rewrites"] = merged_report(typed_reports)
    record["typed_vs_inductor"] = round(record["inductor_ms"] / record["typed_ms"], 3)
    record["parity_max_rel"] = round(
        ((outputs - reference).abs().max() / (reference.abs().max() + 1e-8)).item(), 5
    )
    if record["parity_max_rel"] > PARITY_TOLERANCE:
        record["typed_rolled_back"] = f"parity {record['parity_max_rel']} > {PARITY_TOLERANCE}"
        # Bisection salvage: retry once with the first half of the fp8
        # sites (a distinct config key). Miscertification then costs the
        # bad half, not the whole intervention set.
        fp8_entries = [e for e in plan.get("plan", []) if e.get("rung") in ("fp8_e4m3", "nvfp4")]
        if len(fp8_entries) >= 2:
            half = {e["site"] for e in fp8_entries[: len(fp8_entries) // 2]}
            reduced = dict(plan)
            reduced["plan"] = [
                e for e in plan.get("plan", [])
                if e.get("rung") not in ("fp8_e4m3", "nvfp4") or e["site"] in half
            ]
            torch._dynamo.reset()
            half_backend, half_reports = make_typed_backend(reduced)
            half_typed = torch.compile(call, backend=half_backend)
            try:
                with torch.inference_mode():
                    half_typed(batch)
                    for _ in range(5):
                        half_typed(batch)
                    half_ms = median_ms(half_typed, batch)
                    half_out = half_typed(batch).float()
                half_parity = ((half_out - reference).abs().max() / (reference.abs().max() + 1e-8)).item()
                record["half_parity"] = round(half_parity, 5)
                if half_parity <= PARITY_TOLERANCE:
                    record["typed_ms"] = half_ms
                    record["typed_vs_inductor"] = round(record["inductor_ms"] / half_ms, 3)
                    record["parity_max_rel"] = round(half_parity, 5)
                    record["rewrites"] = merged_report(half_reports)
                    record.pop("typed_rolled_back", None)
                    record["typed_salvaged"] = f"half set ({len(half)} sites)"
            except Exception as error:
                record["half_error"] = error_string(error)
    return record


def measure_portfolio(name: str, plan: dict, allow_reduce_overhead: bool) -> dict:
    """Portfolio floor: candidates = {inductor, typed?, inductor-RO?};
    select by measurement with parity gates. min() over candidates that
    include the baseline can never lose to the baseline."""

    record = measure(name, plan)
    candidates = {"inductor": record.get("inductor_ms")}
    if record.get("typed_ms") is not None and "typed_rolled_back" not in record:
        candidates["typed"] = record["typed_ms"]
    if allow_reduce_overhead and record.get("inductor_ms") is not None:
        import timm as _timm

        model = _timm.create_model(name, pretrained=False).cuda().eval()
        size = model.default_cfg["input_size"]
        batch = torch.randn(8, *size, device="cuda")
        call = autocast_call(model)
        torch._dynamo.reset()
        ro = torch.compile(call, backend="inductor", mode="reduce-overhead")
        try:
            with torch.inference_mode():
                start = time.perf_counter()
                ro(batch)
                torch.cuda.synchronize()
                record["ro_compile_s"] = round(time.perf_counter() - start, 2)
                for _ in range(5):
                    ro(batch)
                record["ro_ms"] = median_ms(ro, batch)
            candidates["reduce-overhead"] = record["ro_ms"]
        except Exception as error:
            record["ro_error"] = error_string(error)
        finally:
            del model
            torch._dynamo.reset()
            torch.cuda.empty_cache()
    viable = {k: v for k, v in candidates.items() if v is not None}
    choice = min(viable, key=viable.get)
    record["portfolio"] = {
        "candidates": viable,
        "choice": choice,
        "gain_vs_inductor": round(viable["inductor"] / viable[choice], 3),
        "reduce_overhead_authorized": allow_reduce_overhead,
    }
    return record


def main() -> None:
    manifest = json.loads(open(sys.argv[1]).read())
    results = []
    for name, entry in manifest.items():
        plan_path = entry["plan"] if isinstance(entry, dict) else entry
        allow_ro = bool(entry.get("cudagraph_safe")) if isinstance(entry, dict) else False
        plan = json.loads(open(plan_path).read())
        try:
            record = measure_portfolio(name, plan, allow_ro)
        except Exception as error:
            record = {"model": name, "error": error_string(error)}
        finally:
            torch._dynamo.reset()
            reset_constants()  # baked fetch_const tensors die with the compiled graphs
            torch.cuda.empty_cache()
        results.append(record)
        print(json.dumps(record), flush=True)
        open(sys.argv[2], "w").write(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
