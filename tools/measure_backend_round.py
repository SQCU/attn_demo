"""Backend-vs-backend measurement: typed backend vs inductor, one JIT each.

argv[1] = JSON manifest {model: {"plan": path, "cudagraph_safe": bool}}
(bare plan-path strings also accepted); argv[2] = output JSON. Per model:
inductor row (torch.compile backend="inductor"), typed row
(torch.compile backend=typed_backend(plan)), parity between the two
compiled outputs on one fixed input, and the rewrite report. Measurement
primitives, numerics, and the row loop come from harness_numerics (the
single measurement authority); a typed-phase failure keeps the measured
inductor baseline in the row under "typed_error" instead of destroying it.
"""

from __future__ import annotations

import json
import sys

import torch

sys.path.insert(0, ".")
from typed_backend import make_typed_backend, merged_report, reset_constants  # noqa: E402
from direct_style import attempt, error_string  # noqa: E402
import inductor_counterfactual  # noqa: E402
from cutile_kernels import FP8_RUNGS  # noqa: E402
from harness_numerics import (  # noqa: E402
    BATCH,
    PARITY_TOLERANCE,
    apply_numeric_config,
    autocast_call,
    measure_rows,
    median_ms,
    model_and_batch,
    parity_max_rel,
    timed_first_call,
    graphed_call,
)

NUMERIC_CONFIG = apply_numeric_config()


def measure(name: str, plan: dict, allow_reduce_overhead: bool = False) -> dict:
    record: dict[str, object] = {"model": name, "batch": BATCH, "numeric_config": NUMERIC_CONFIG}
    model, batch, _input_size = model_and_batch(name)
    call = autocast_call(model)

    torch._dynamo.reset()
    inductor = torch.compile(call, backend="inductor")
    with inductor_counterfactual.capture() as snapshots:
        with torch.inference_mode():
            record["inductor_compile_s"] = timed_first_call(inductor, batch)
    with torch.inference_mode():
        for _ in range(5):
            inductor(batch)
        record["inductor_ms"] = median_ms(inductor, batch)
        reference = inductor(batch).float()
    snapshot = {"kernels": [k for s_ in snapshots for k in s_.get("kernels", [])]}
    record["inductor_kernels"] = len(snapshot["kernels"])
    record["snapshot_errors"] = [s_["error"] for s_ in snapshots if "error" in s_]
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
    plan = inductor_counterfactual.restrict_plan(
        plan, fp8_sites=authorized_fp8_sites, chain_sites=authorized_chain_sites
    )
    if not authorized_chain_sites and not authorized_fp8_sites:
        record["typed_row"] = "skipped: no authorized interventions (correct null behavior)"
        return record

    def typed_phase() -> dict:
        fields: dict[str, object] = {}
        torch._dynamo.reset()
        backend, typed_reports = make_typed_backend(plan)
        typed = torch.compile(call, backend=backend)
        with torch.inference_mode():
            fields["typed_compile_s"] = timed_first_call(typed, batch)
            for _ in range(5):
                typed(batch)
            fields["typed_ms"] = median_ms(typed, batch)
            outputs = typed(batch).float()
        fields["rewrites"] = merged_report(typed_reports)
        fields["_survivor"] = typed  # graph-capture target; popped before the row persists
        fields["typed_vs_inductor"] = round(record["inductor_ms"] / fields["typed_ms"], 3)
        fields["parity_max_rel"] = parity_max_rel(outputs, reference)
        if fields["parity_max_rel"] > PARITY_TOLERANCE:
            fields["typed_rolled_back"] = f"parity {fields['parity_max_rel']} > {PARITY_TOLERANCE}"
            # Bisection salvage: retry once with the first half of the fp8
            # sites (a distinct config key). Miscertification then costs the
            # bad half, not the whole intervention set.
            fp8_entries = [e for e in plan.get("plan", []) if e.get("rung") in FP8_RUNGS]
            if len(fp8_entries) >= 2:
                half = {e["site"] for e in fp8_entries[: len(fp8_entries) // 2]}
                # Resolved divergence: the inline salvage copy filtered only
                # fp8 entries, not fused_chains; restrict_plan re-applies the
                # authorized-chain filter too (idempotent here — the plan is
                # already chain-restricted), so both restrictions share one
                # enforcement beside the predictor.
                reduced = inductor_counterfactual.restrict_plan(
                    plan, fp8_sites=half, chain_sites=authorized_chain_sites
                )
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
                    # Gate on the UNROUNDED value (baseline salvage semantics);
                    # rounding-before-compare moved the certification boundary.
                    half_raw = ((half_out - reference).abs().max() / (reference.abs().max() + 1e-8)).item()
                    half_parity = round(half_raw, 5)
                    fields["half_parity"] = half_parity
                    if half_raw <= PARITY_TOLERANCE:
                        fields["typed_ms"] = half_ms
                        fields["typed_vs_inductor"] = round(record["inductor_ms"] / half_ms, 3)
                        fields["parity_max_rel"] = half_parity
                        fields["rewrites"] = merged_report(half_reports)
                        fields.pop("typed_rolled_back", None)
                        fields["typed_salvaged"] = f"half set ({len(half)} sites)"
                        fields["_survivor"] = half_typed
                except Exception as error:
                    fields["half_error"] = error_string(error)
        return fields

    # A typed-backend failure must not destroy the expensive already-measured
    # inductor baseline (one JIT per key): the error lands in the row instead.
    fields, typed_error = attempt(typed_phase)
    if typed_error is not None:
        record["typed_error"] = typed_error
        return record
    survivor = fields.pop("_survivor", None)
    record.update(fields)
    # Composition candidate: graph-capture the SURVIVING typed callable.
    # Zero extra JITs — capture replays only device work — so the typed
    # rewrites and the launch-collapse mechanism stack instead of
    # competing as separate portfolio rows. Parity-gated like everything.
    if (
        allow_reduce_overhead
        and survivor is not None
        and record.get("typed_ms") is not None
        and "typed_rolled_back" not in record
    ):
        def graph_phase() -> dict:
            replay, graph_error = graphed_call(survivor, batch)
            if replay is None:
                return {"typed_graph_error": graph_error}
            graph_out = replay(batch).float()
            graph_parity = parity_max_rel(graph_out, reference)
            if graph_parity > PARITY_TOLERANCE:
                return {"typed_graph_error": f"parity {graph_parity} > {PARITY_TOLERANCE}"}
            return {"typed_graph_ms": median_ms(replay, batch), "typed_graph_parity": graph_parity}

        graph_fields, graph_phase_error = attempt(graph_phase)
        if graph_phase_error is not None:
            record["typed_graph_error"] = graph_phase_error
        else:
            record.update(graph_fields)
    return record


def measure_portfolio(name: str, plan: dict, allow_reduce_overhead: bool) -> dict:
    """Portfolio floor: candidates = {inductor, typed?, inductor-RO?};
    select by measurement with parity gates. min() over candidates that
    include the baseline can never lose to the baseline."""

    record = measure(name, plan, allow_reduce_overhead)
    candidates = {"inductor": record.get("inductor_ms")}
    if record.get("typed_ms") is not None and "typed_rolled_back" not in record:
        candidates["typed"] = record["typed_ms"]
    if record.get("typed_graph_ms") is not None:
        candidates["typed-graph"] = record["typed_graph_ms"]
    if allow_reduce_overhead and record.get("inductor_ms") is not None:
        model, batch, _input_size = model_and_batch(name)
        call = autocast_call(model)
        torch._dynamo.reset()
        ro = torch.compile(call, backend="inductor", mode="reduce-overhead")
        try:
            with torch.inference_mode():
                record["ro_compile_s"] = timed_first_call(ro, batch)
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

    def measure_entry(name: str, entry) -> dict:
        # The plan-file load lives inside the runner's error channel: a
        # missing or corrupt plan file becomes this model's error row
        # instead of aborting the remaining models of the round.
        plan_path = entry["plan"] if isinstance(entry, dict) else entry
        allow_ro = bool(entry.get("cudagraph_safe")) if isinstance(entry, dict) else False
        plan = json.loads(open(plan_path).read())
        return measure_portfolio(name, plan, allow_ro)

    measure_rows(
        manifest.items(),
        measure_entry,
        sys.argv[2],
        cleanup=lambda: (torch._dynamo.reset(), reset_constants(), torch.cuda.empty_cache()),
    )


if __name__ == "__main__":
    main()
