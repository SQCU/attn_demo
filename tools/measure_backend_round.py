"""Backend-vs-backend measurement: typed backend vs inductor, one JIT each.

argv[1] = measurement manifest (build_measure_manifest, schema 2: an
evidence header {probe_dump, probe_sha256, kernel_dir, draw_seed, ...}
plus per-model entries under "models"; a legacy flat mapping is accepted
as models with an empty header — the round then runs baseline-only,
loudly). argv[2] = output JSON (the round's row ledger). A sidecar
``<out>_lowering_waterfall.json`` is written next to it.

Evidence is a value: ``lowering_evidence.load_evidence`` runs ONCE here,
at this process boundary, from the manifest header — probe dump path,
pinned sha256, kernel dir — and the resulting Evidence flows into
``make_typed_backend`` by argument. No evidence means the typed
candidates are REFUSED (rows record the coded evidence_unavailable
reason) while the inductor baseline and reduce-overhead candidates are
still measured; the evidence identity is stamped into every row.

Candidates are a pipeline, not an accretion of phases: every candidate
— inductor baseline, typed, typed-salvage, typed-graph (CUDA-graph
composition over the surviving typed callable), reduce-overhead — goes
through the ONE gate/measure sequence ``harness_numerics.run_candidate``
(reset -> build -> first call -> warm -> median -> parity vs the
reference), all measured against the SAME single (model, batch)
instantiation, and lands in the row as a uniform sub-record with an
explicit status ('ok' | 'rolled_back' | 'skipped' | 'error'), never as
key-presence patterns. ``measure`` returns ``(record, survivors)``
directly — live callables travel in the survivors dict, never smuggled
through the row. The portfolio is a pure fold over the candidate table
with a declared tie rule; min() over candidates that include the
baseline can never lose to the baseline.

Plan identity: manifest entries pin the plan's sha256; the received
file is verified before compiling (a stale scp is a named error row,
not a silent measurement of last round's plan) and the identity is
stamped into the row. Paths in the manifest resolve against the
MANIFEST FILE's directory, never the ambient cwd.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

from typed_backend import make_typed_backend, merged_report, reset_constants
from direct_style import write_json_atomic
import inductor_counterfactual
from cutile_kernels import FP8_RUNGS
from lowering_evidence import load_evidence
from harness_numerics import (
    BATCH,
    PARITY_TOLERANCE,
    ROUND_RATIO_DIGITS,
    apply_numeric_config,
    autocast_call,
    candidate_record,
    graphed_call,
    measure_rows,
    model_and_batch,
    run_candidate,
)

ROW_SCHEMA = 2
WATERFALL_SCHEMA = 1

# Declared candidate preference: the portfolio tie rule (equal ms) and
# the waterfall's presentation order. Selection itself is min-by-ms; the
# order only breaks ties, explicitly (census: min() over a dict broke
# ties by insertion order, an undeclared priority).
CANDIDATE_ORDER = ("eager", "inductor", "typed", "typed-salvage", "typed-graph", "reduce-overhead", "half", "half-graph", "tensorrt", "tensorrt-graph")

# Mechanisms a certified kind can fire through (decision records from the
# typed backend carry mechanism names; predictions carry kinds).
KIND_MECHANISMS = {"chain": ("vendor", "tile"), "fp8": ("fp8",)}


def _veto_code(veto: dict) -> str:
    """Reason code of one veto record: structured {code, detail} reasons
    yield the code; legacy prose strings ARE the code until the predictor
    emits structured reasons."""

    reason = veto.get("reason")
    if isinstance(reason, dict):
        return str(reason.get("code", "uncoded"))
    return str(reason)


def veto_histogram(vetoed: list) -> dict:
    """UNTRUNCATED {reason_code: count} over the veto records (census:
    the row kept only the first six prose reasons, so systematic vetoes
    of a site class were invisible and unrecoverable under the
    fresh-sample protocol)."""

    histogram: dict[str, int] = {}
    for veto in vetoed:
        code = _veto_code(veto)
        histogram[code] = histogram.get(code, 0) + 1
    return histogram


def plan_sites(plan: dict) -> list:
    """The certified-site universe of one plan, as row-stampable records:
    fp8-rung plan entries and fused chains, each {site, kind[, rung]}.
    Stamped into the row so the lowering waterfall is derivable from the
    round output alone."""

    sites = []
    for entry in plan.get("plan", []):
        if entry.get("rung") in FP8_RUNGS and entry.get("site"):
            sites.append({"site": entry["site"], "kind": "fp8", "rung": entry.get("rung")})
    for chain in plan.get("fused_chains", []):
        if chain.get("site"):
            sites.append({"site": chain["site"], "kind": "chain"})
    return sites


def salvage_fp8_split(plan: dict):
    """Deterministic bisection axis for parity salvage: fp8 entries
    ordered by (rung, site) — never plan serialization order (census:
    which half got blamed was an artifact of list order, unrecorded).
    Returns (kept_sites, dropped_sites) lists, or (None, None) when
    there are fewer than two fp8 entries to bisect."""

    entries = sorted(
        (e for e in plan.get("plan", []) if e.get("rung") in FP8_RUNGS and e.get("site")),
        key=lambda e: (str(e.get("rung")), str(e.get("site"))),
    )
    if len(entries) < 2:
        return None, None
    half = len(entries) // 2
    return [e["site"] for e in entries[:half]], [e["site"] for e in entries[half:]]


def _excluded_reason(fields: dict) -> str | None:
    """The uniform exclusion reason of a non-ok candidate sub-record."""

    status = fields.get("status")
    if status == "ok":
        return None
    if status == "skipped":
        return f"skipped: {fields.get('reason')}"
    if status == "rolled_back":
        return f"parity {fields.get('parity_max_rel')} > {PARITY_TOLERANCE}"
    return f"{status}: {fields.get('error')}"


def portfolio_fold(candidates: dict, allow_reduce_overhead: bool) -> dict:
    """Pure fold over the row's uniform candidate table — no torch calls
    (census: the old selection function measured a candidate inside
    itself, on a second random model draw). Every candidate appears in
    the table with its status and exclusion reason; viable = status 'ok'
    with a measured ms; choice = min ms, ties broken by CANDIDATE_ORDER."""

    table = []
    for name in CANDIDATE_ORDER:
        fields = candidates.get(name)
        if fields is None:
            continue
        table.append({
            "candidate": name,
            "status": fields.get("status"),
            "ms": fields.get("ms"),
            "excluded_reason": _excluded_reason(fields),
            "chosen": False,
        })
    viable = {
        row["candidate"]: row["ms"] for row in table
        if row["status"] == "ok" and row["ms"] is not None
    }
    if "inductor" not in viable:
        return {"error": "baseline_failed: no viable inductor candidate", "table": table}
    choice = min(viable, key=lambda name: (viable[name], CANDIDATE_ORDER.index(name)))
    for row in table:
        row["chosen"] = row["candidate"] == choice
    return {
        "candidates": viable,
        "choice": choice,
        "gain_vs_inductor": round(viable["inductor"] / viable[choice], ROUND_RATIO_DIGITS),
        # d_leg/d_eager for EVERY viable leg: the fully materializable
        # difference object. Absent legs are absent rows, never nulls
        # standing where a computable ratio could be (file-drawer guard).
        "vs_eager": ({leg: round(viable["eager"] / ms, ROUND_RATIO_DIGITS)
                      for leg, ms in viable.items()} if "eager" in viable else None),
        # The required baseline (2026-08-21 requirement shift): dominance
        # over TensorRT is structural when it is viable in this table;
        # absent/failed TRT is a named row, and gain_vs_tensorrt is None
        # rather than a pretended number.
        "gain_vs_tensorrt": (round(viable["tensorrt"] / viable[choice], ROUND_RATIO_DIGITS)
                             if "tensorrt" in viable else None),
        "tie_rule": "equal ms -> earlier candidate in declared CANDIDATE_ORDER",
        "reduce_overhead_authorized": allow_reduce_overhead,
        "table": table,
    }


def measure(name: str, plan: dict, allow_reduce_overhead: bool, evidence,
            evidence_reason, numeric_config: dict, plan_identity: dict):
    """Measure one model's candidate portfolio: ``(record, survivors)``.

    ``record`` is the pure-data ledger row; ``survivors`` maps candidate
    name -> live measured callable (a real return value — never smuggled
    through the record). Every candidate closes over ONE
    ``model_and_batch`` instantiation and is gated against the one
    inductor reference through ``run_candidate``.
    """

    record: dict[str, object] = {
        "row_schema": ROW_SCHEMA,
        "model": name,
        "batch": BATCH,
        "numeric_config": numeric_config,
        "plan_identity": plan_identity,
        "evidence": evidence.identity if evidence is not None else {"unavailable": evidence_reason},
        "plan_sites": plan_sites(plan),
        "candidates": {},
    }
    candidates: dict[str, dict] = record["candidates"]
    survivors: dict[str, object] = {}

    # ONE instantiation per row (model_and_batch's one-call-per-row
    # contract): every candidate measures the same model, batch, and
    # reference.
    model, batch, _input_size = model_and_batch(name)
    call = autocast_call(model)

    with inductor_counterfactual.capture() as snapshots:
        eager = run_candidate("eager", lambda: call, batch)
        candidates["eager"] = {**candidate_record(eager), "parity_exempt": "eager_baseline"}
        baseline = run_candidate(
            "inductor", lambda: torch.compile(call, backend="inductor"), batch,
        )
    candidates["inductor"] = {**candidate_record(baseline), "parity_exempt": "reference_definition"}
    if baseline.status != "ok":
        # The baseline is a named required candidate: its failure is an
        # explicit portfolio outcome, not an ambient abort two files away.
        record["portfolio"] = portfolio_fold(candidates, allow_reduce_overhead)
        return record, survivors
    reference = baseline.output
    survivors["inductor"] = baseline.callable_

    snapshot = {"kernels": [k for s_ in snapshots for k in s_.get("kernels", [])]}
    record["inductor_kernels"] = len(snapshot["kernels"])
    record["snapshot_errors"] = [s_["error"] for s_ in snapshots if "error" in s_]
    predictions = inductor_counterfactual.predict_interventions(plan, snapshot)
    record["predictions"] = {
        "cutile_chain": predictions["cutile_chain"],
        "fp8": predictions["fp8"],
        # Untruncated per-site veto records plus the derived histogram
        # (census: [:6] truncation destroyed per-site authorization
        # evidence forever under the fresh-sample protocol).
        "vetoed": predictions["vetoed"],
        "veto_histogram": veto_histogram(predictions["vetoed"]),
    }
    # Restrict the plan to the authorized interventions: no prediction, no rewrite.
    authorized_chain_sites = {c["site"] for c in predictions["cutile_chain"]}
    authorized_fp8_sites = {c["site"] for c in predictions["fp8"]}
    plan = inductor_counterfactual.restrict_plan(
        plan, fp8_sites=authorized_fp8_sites, chain_sites=authorized_chain_sites
    )

    # --- typed candidate (and its salvage variant) ---
    if not authorized_chain_sites and not authorized_fp8_sites:
        candidates["typed"] = {"status": "skipped",
                               "reason": "no_authorized_interventions (correct null behavior)"}
    elif evidence is None:
        # Refuse to run typed candidates without evidence: fail closed,
        # with the loader's coded reason in the row.
        candidates["typed"] = {"status": "skipped",
                               "reason": f"evidence_unavailable: {evidence_reason}"}
    else:
        backend, typed_reports = make_typed_backend(plan, evidence)
        typed = run_candidate(
            "typed", lambda: torch.compile(call, backend=backend), batch, reference=reference,
        )
        candidates["typed"] = candidate_record(typed)
        record["rewrites"] = merged_report(typed_reports)
        if typed.status == "ok":
            survivors["typed"] = typed.callable_
        elif typed.status == "rolled_back":
            # Bisection salvage: one retry on a deterministic half of the
            # fp8 sites, kept AND dropped sets recorded. Miscertification
            # then costs the named half, not the whole intervention set.
            kept, dropped = salvage_fp8_split(plan)
            if kept is None:
                candidates["typed-salvage"] = {"status": "skipped",
                                               "reason": "fewer_than_two_fp8_sites"}
            else:
                reduced = inductor_counterfactual.restrict_plan(
                    plan, fp8_sites=set(kept), chain_sites=authorized_chain_sites
                )
                half_backend, half_reports = make_typed_backend(reduced, evidence)
                salvage = run_candidate(
                    "typed-salvage", lambda: torch.compile(call, backend=half_backend),
                    batch, reference=reference,
                )
                candidates["typed-salvage"] = {
                    **candidate_record(salvage),
                    "kept_sites": kept,
                    "dropped_sites": dropped,
                    "rewrites": merged_report(half_reports),
                }
                if salvage.status == "ok":
                    survivors["typed"] = salvage.callable_

    # --- typed-graph: CUDA-graph composition over the surviving typed
    # callable (zero extra JITs — capture replays only device work), so
    # the typed rewrites and the launch-collapse mechanism stack instead
    # of competing. Parity-gated like everything. ---
    typed_survivor = survivors.get("typed")
    if not allow_reduce_overhead:
        candidates["typed-graph"] = {"status": "skipped", "reason": "cudagraph_unsafe"}
    elif typed_survivor is None:
        candidates["typed-graph"] = {"status": "skipped", "reason": "no_typed_survivor"}
    else:
        def build_graph():
            replay, graph_error = graphed_call(typed_survivor, batch)
            if replay is None:
                raise RuntimeError(f"graph_capture: {graph_error}")
            return replay

        graph = run_candidate("typed-graph", build_graph, batch, reference=reference, reset=False)
        candidates["typed-graph"] = candidate_record(graph)
        if graph.status == "ok":
            survivors["typed-graph"] = graph.callable_

    # --- reduce-overhead: same model, same batch, same reference, same
    # gate (census: it used to be measured on a SECOND random model draw
    # and entered the portfolio with no parity check at all). ---
    if not allow_reduce_overhead:
        candidates["reduce-overhead"] = {"status": "skipped", "reason": "cudagraph_unsafe"}
    else:
        ro = run_candidate(
            "reduce-overhead",
            lambda: torch.compile(call, backend="inductor", mode="reduce-overhead"),
            batch, reference=reference,
        )
        candidates["reduce-overhead"] = candidate_record(ro)
        if ro.status == "ok":
            survivors["reduce-overhead"] = ro.callable_

    # --- half: fp16-TYPED whole-model execution — the configuration the
    # native-TRT rebaseline showed drives its lead (TRT 11 is strongly
    # typed; our autocast paths keep fp32 master weights). Inheritance
    # rule: any configuration that strengthens a baseline joins OUR
    # candidate set. Parity-gated against the same reference. ---
    def build_half():
        import copy

        half_model = copy.deepcopy(model).half().eval()

        def call_half(t):
            return half_model(t.half())

        return torch.compile(call_half, backend="inductor")

    half = run_candidate("half", build_half, batch, reference=reference)
    candidates["half"] = candidate_record(half)
    if half.status == "ok":
        survivors["half"] = half.callable_
    half_survivor = survivors.get("half")
    if half_survivor is None:
        candidates["half-graph"] = {"status": "skipped", "reason": "no_half_survivor"}
    elif not allow_reduce_overhead:
        candidates["half-graph"] = {"status": "skipped", "reason": "cudagraph_unsafe"}
    else:
        def build_half_graph():
            replay, graph_error = graphed_call(half_survivor, batch)
            if replay is None:
                raise RuntimeError(f"graph_capture: {graph_error}")
            return replay

        half_graph = run_candidate("half-graph", build_half_graph, batch,
                                   reference=reference, reset=False)
        candidates["half-graph"] = candidate_record(half_graph)
        if half_graph.status == "ok":
            survivors["half-graph"] = half_graph.callable_

    # --- tensorrt: the REQUIRED baseline (requirement shift 2026-08-21:
    # strictly faster than TensorRT). TRT rides INSIDE the portfolio —
    # dominance over it is structural (it is a candidate we never lose
    # to) and wins come from layers it cannot do: composition across its
    # fallback boundaries (tensorrt-graph = OUR cudagraph over its
    # module), parity-gated numerics, persistence. min_block_size=1 so
    # TRT genuinely engages (default 5 silently falls back on small
    # graphs — smoke-proven). Absence of the package is a named skip. ---
    try:
        import torch_tensorrt  # noqa: F401
        trt_available = True
    except Exception as trt_import_error:
        trt_available = False
        candidates["tensorrt"] = {"status": "skipped",
                                  "reason": f"torch_tensorrt_unavailable: {trt_import_error}"[:160]}
    if trt_available:
        def build_trt():
            # WELL-CONFIGURED native engine first (whole-network ONNX,
            # strongly-typed fp16, opt level 5, timing cache — the honest
            # comparator per the 2436006821 rebaseline); torch_tensorrt
            # runtime only as a LABELED fallback when export/build fails.
            from trt_native import native_trt_callable

            runner, config, reason = native_trt_callable(model, batch)
            if runner is not None:
                runner.comparator_config = config
                return runner
            import torch_tensorrt

            fallback = torch_tensorrt.compile(
                model, inputs=[batch], ir="dynamo", min_block_size=1,
                enabled_precisions={torch.float32, torch.float16, torch.bfloat16},
            )
            fallback.comparator_config = {"path": "torch_tensorrt_runtime_fallback",
                                          "native_unavailable": reason}
            return fallback

        trt = run_candidate("tensorrt", build_trt, batch, reference=reference)
        if trt.status == "ok" and hasattr(trt.callable_, "comparator_config"):
            candidates_config = getattr(trt.callable_, "comparator_config", None)
        else:
            candidates_config = None
        candidates["tensorrt"] = candidate_record(trt)
        if candidates_config is not None:
            candidates["tensorrt"]["comparator_config"] = candidates_config
        if trt.status == "ok":
            survivors["tensorrt"] = trt.callable_
        trt_survivor = survivors.get("tensorrt")
        if trt_survivor is None:
            candidates["tensorrt-graph"] = {"status": "skipped", "reason": "no_tensorrt_survivor"}
        elif not allow_reduce_overhead:
            candidates["tensorrt-graph"] = {"status": "skipped", "reason": "cudagraph_unsafe"}
        else:
            def build_trt_graph():
                replay, graph_error = graphed_call(trt_survivor, batch)
                if replay is None:
                    raise RuntimeError(f"graph_capture: {graph_error}")
                return replay

            trt_graph = run_candidate("tensorrt-graph", build_trt_graph, batch,
                                      reference=reference, reset=False)
            candidates["tensorrt-graph"] = candidate_record(trt_graph)
            if trt_graph.status == "ok":
                survivors["tensorrt-graph"] = trt_graph.callable_

    record["portfolio"] = portfolio_fold(candidates, allow_reduce_overhead)
    return record, survivors


# --- lowering waterfall sidecar -----------------------------------------


def waterfall_path(out_path) -> Path:
    """Sidecar path next to the round output: <stem>_lowering_waterfall<suffix>."""

    path = Path(out_path)
    suffix = path.suffix or ".json"
    return path.with_name(path.stem + "_lowering_waterfall" + suffix)


def _site_authorization(row: dict, kind: str, site: str):
    """(authorized, veto_code) for one certified (site, kind) from the
    row's untruncated prediction records; (None, None) when no prediction
    record exists for it."""

    predictions = row.get("predictions") or {}
    authorized_key = "cutile_chain" if kind == "chain" else "fp8"
    for entry in predictions.get(authorized_key, []):
        if entry.get("site") == site:
            return True, None
    for veto in predictions.get("vetoed", []):
        if veto.get("site") == site and veto.get("kind") == kind:
            return False, _veto_code(veto)
    return None, None


def _typed_state(row: dict):
    """(status, reason) of the row's typed candidate sub-record."""

    fields = (row.get("candidates") or {}).get("typed")
    if fields is None:
        return None, "typed_not_recorded"
    return fields.get("status"), fields.get("reason") or fields.get("error")


def _site_waterfall(row: dict, certified: dict) -> dict:
    """One (model, site, kind) waterfall entry: certified -> authorized ->
    fx_matched -> decisions -> fired -> parity outcome, with a coded
    residual naming the FIRST stage that stopped it (None on full
    survival). Assembled from plan_sites + predictions + decision
    records + candidate outcomes — all row-resident, so the sidecar is a
    derived view of the round output."""

    site = certified["site"]
    kind = certified["kind"]
    mechanisms = KIND_MECHANISMS.get(kind, ())
    entry = dict(certified)
    entry["certified"] = True

    if "predictions" not in row:
        # The prediction table never came into being: the baseline
        # candidate failed before authorization could run.
        entry["authorized"] = None
        entry["residual"] = "baseline_failed"
        return entry
    authorized, veto_code = _site_authorization(row, kind, site)
    entry["authorized"] = authorized
    if veto_code is not None:
        entry["veto_reason"] = veto_code
    if authorized is False:
        entry["residual"] = f"vetoed:{veto_code}"
        return entry
    if authorized is None:
        entry["residual"] = "no_prediction_record"
        return entry

    typed_status, typed_reason = _typed_state(row)
    if typed_status == "skipped":
        entry["residual"] = f"typed_skipped:{typed_reason}"
        return entry
    if typed_status == "error":
        entry["residual"] = "typed_error"
        return entry
    if typed_status is None:
        entry["residual"] = str(typed_reason)
        return entry

    decisions = [
        r for r in (row.get("rewrites") or {}).get("decisions", [])
        if r.get("site") == site and r.get("mechanism") in mechanisms
    ]
    entry["fx_matched"] = bool(decisions)
    entry["decisions"] = decisions
    if not decisions:
        # The U residual: certified and authorized, but the FX walk never
        # produced a decision record for this site.
        entry["residual"] = "fx_unmatched"
        return entry

    fired = [r for r in decisions if r.get("outcome") == "fired"]
    entry["fired"] = bool(fired)
    if not fired:
        outcomes = ",".join(sorted(
            f"{r.get('mechanism')}={r.get('outcome')}:{r.get('reason_code')}" for r in decisions
        ))
        entry["residual"] = f"declined:{outcomes}"
        return entry

    salvage = (row.get("candidates") or {}).get("typed-salvage") or {}
    if typed_status == "ok":
        entry["parity"] = "survived"
        entry["residual"] = None
    elif salvage.get("status") == "ok":
        if site in (salvage.get("dropped_sites") or []):
            entry["parity"] = "salvaged_out"
            entry["residual"] = "salvaged_out"
        else:
            entry["parity"] = "survived"
            entry["residual"] = None
    elif typed_status == "rolled_back":
        entry["parity"] = "rolled_back"
        entry["residual"] = "parity_rolled_back"
    else:
        entry["parity"] = None
        entry["residual"] = "unexplained"
    return entry


def assemble_waterfall(rows: list, evidence, evidence_reason, out_path) -> dict:
    """The per-round lowering waterfall: one entry per (model, site,
    kind), a coded residual for every certified site that did not fire
    and survive parity, and an aggregate where the unexplained residual
    is a VISIBLE number (census: stage counts lived in five places under
    three key systems with no reconciling identity)."""

    models = []
    residual_counts: dict[str, int] = {}
    totals = {"models": 0, "certified_sites": 0, "authorized": 0,
              "fx_matched": 0, "fired": 0, "parity_survived": 0}
    for row in rows:
        if not isinstance(row, dict):
            continue
        totals["models"] += 1
        model_entry: dict[str, object] = {"model": row.get("model")}
        if row.get("excluded"):
            model_entry["row_outcome"] = f"excluded: {row['excluded']}"
            model_entry["sites"] = []
            models.append(model_entry)
            continue
        if row.get("error"):
            model_entry["row_outcome"] = f"error: {row['error']}"
            model_entry["sites"] = []
            models.append(model_entry)
            continue
        model_entry["row_outcome"] = "measured"
        sites = []
        for certified in row.get("plan_sites") or []:
            entry = _site_waterfall(row, certified)
            sites.append(entry)
            totals["certified_sites"] += 1
            if entry.get("authorized"):
                totals["authorized"] += 1
            if entry.get("fx_matched"):
                totals["fx_matched"] += 1
            if entry.get("fired"):
                totals["fired"] += 1
            if entry.get("parity") == "survived":
                totals["parity_survived"] += 1
            residual = entry.get("residual")
            if residual is not None:
                residual_counts[residual] = residual_counts.get(residual, 0) + 1
        model_entry["sites"] = sites
        models.append(model_entry)
    return {
        "schema": WATERFALL_SCHEMA,
        "round_output": str(out_path),
        "evidence": evidence.identity if evidence is not None else {"unavailable": evidence_reason},
        "models": models,
        "aggregate": {
            **totals,
            "residual_counts": dict(sorted(residual_counts.items())),
            "unexplained_residual": residual_counts.get("unexplained", 0),
        },
    }


# --- boundary ------------------------------------------------------------


def _resolve(base: Path, path):
    """Manifest-relative path resolution: relative paths resolve against
    the manifest file's directory, never the ambient cwd (census: the
    scp-by-convention cwd resolution could measure a stale plan with no
    witness)."""

    if path is None:
        return None
    candidate = Path(path)
    return candidate if candidate.is_absolute() else base / candidate


def main() -> None:
    manifest_path = Path(sys.argv[1])
    out_path = sys.argv[2]
    manifest = json.loads(manifest_path.read_text())
    if isinstance(manifest.get("models"), dict):
        header = {key: value for key, value in manifest.items() if key != "models"}
        models = manifest["models"]
    else:
        header = {}
        models = manifest

    # Boundary effects live in main, never at import: numerics set and
    # stamped here; evidence loaded exactly ONCE from the manifest header.
    numeric_config = apply_numeric_config()
    running_device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    evidence, evidence_reason = load_evidence(
        _resolve(manifest_path.parent, header.get("probe_dump")),
        _resolve(manifest_path.parent, header.get("kernel_dir")),
        running_device,
        expected_sha256=header.get("probe_sha256"),
    )
    if evidence is None:
        print(json.dumps({"evidence_unavailable": evidence_reason,
                          "consequence": "typed candidates refused; baseline and reduce-overhead still measured"}),
              flush=True)

    def measure_entry(name: str, entry) -> dict:
        if not isinstance(entry, dict):
            # The bare-string manifest form is retired, loudly (census:
            # it silently lost cudagraph gating and every identity check).
            return {"row_schema": ROW_SCHEMA, "model": name,
                    "error": "manifest_entry_untyped: bare plan-path strings are retired; "
                             "rebuild the manifest with build_measure_manifest (schema 2)"}
        if entry.get("excluded"):
            # Drawn-but-unplanned models get a ledgered row instead of
            # vanishing, so the draw and the measurement reconcile.
            return {"row_schema": ROW_SCHEMA, "model": name, "excluded": entry["excluded"]}
        if entry.get("plan") is None:
            # Baseline-only: a drawn model with no plan is still measured
            # (the draw is the k; the eager/inductor/half differences
            # materialize regardless of whether any intervention exists).
            record, _survivors = measure(
                name, {}, bool(entry.get("cudagraph_safe")), evidence, evidence_reason,
                numeric_config, {"path": None, "sha256": None, "verified": False,
                                 "baseline_only": entry.get("baseline_only")},
            )
            if header.get("draw_seed") is not None:
                record["draw_seed"] = header["draw_seed"]
            return record
        # The plan-file load lives inside the runner's error channel: a
        # missing or corrupt plan file becomes this model's error row
        # instead of aborting the remaining models of the round.
        plan_path = _resolve(manifest_path.parent, entry["plan"])
        raw = Path(plan_path).read_bytes()
        sha256 = hashlib.sha256(raw).hexdigest()
        expected = entry.get("plan_sha256")
        if expected is not None and sha256 != expected:
            return {"row_schema": ROW_SCHEMA, "model": name,
                    "error": f"plan_sha_mismatch: {plan_path} has sha256={sha256[:12]}..., "
                             f"manifest pinned {expected[:12]}... (stale or partial plan deploy)"}
        plan = json.loads(raw)
        plan_identity = {"path": str(plan_path), "sha256": sha256,
                         "verified": expected is not None}
        record, _survivors = measure(
            name, plan, bool(entry.get("cudagraph_safe")), evidence, evidence_reason,
            numeric_config, plan_identity,
        )
        if header.get("draw_seed") is not None:
            record["draw_seed"] = header["draw_seed"]
        return record

    rows = measure_rows(
        models.items(),
        measure_entry,
        out_path,
        cleanup=lambda: (torch._dynamo.reset(), reset_constants(), torch.cuda.empty_cache()),
    )
    waterfall = assemble_waterfall(rows, evidence, evidence_reason, out_path)
    sidecar = waterfall_path(out_path)
    write_json_atomic(sidecar, waterfall)
    print(json.dumps({"lowering_waterfall": str(sidecar),
                      "aggregate": waterfall["aggregate"]}), flush=True)


if __name__ == "__main__":
    main()
