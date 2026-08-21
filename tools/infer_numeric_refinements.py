"""Infer per-wire numeric refinements over the aligned pair: a precision plan.

The prototype rung inference for the strict extra-type ladder
(bf16 → scaled fp8 → block-scaled nvfp4). For each GEMM-class site in a
sampled program's dataflow DAG, assign the lowest rung whose certificates
discharge, from graph context alone:

* **weight wires** (producer is a module-attribute read): static range
  witness — block-scaled formats admissible.
* **activation wires**: admissible at fp8/nvfp4 iff the GEMM's *output*
  is tolerance-absorbed: every forward path reaches a
  normalization-class node (softmax / layer_norm / rms / mean-var) or a
  bounded activation before reaching a program output or an
  accumulation-sensitive reduction. Residual adds are traversed but
  counted; sites whose output feeds a program output directly (heads)
  keep bf16.
* **accumulators** stay fp32 (hardware mma contract), epilogue dtype
  bf16.

Fused-chain derivation is DATAFLOW-DERIVED for EVERY plan entry,
regardless of source spelling: pointwise membership is decided by
tracing the candidate op through ``lowering_semantics.trace_semantics``
(torch's own ``Tag.pointwise``), never by hand-authored activation
lists (the old ACTIVATION_TIR / ACTIVATION_LABELS / ACT_NOMINAL chain
gates are gone — functional-style models chain exactly like module
spellings now). ``SELF_ATTR`` only DECORATES chain records with the
receiver attribute; it never gates chain existence. Every plan entry
yields a chain-candidate record ``{site, formed, reason_code, ...}`` —
a chainless GEMM names its reason (no_consumers /
non_pointwise_frontier / horizon), and untaken fanout branches are
recorded as evidence instead of silently dropped.

Chain records carry the epilogue as a SUFFIX SEQUENCE
``[{name, line}, ...]`` (the maximal traced-pointwise frontier, in
dataflow order) with ``act_line`` = the first suffix line; downstream
(form_tile_regions, the counterfactual, the FX backend) consume the
sequence, so plan, region, and FX chains share one schema.

Output: per-site plan {site, rung, basis, ...} plus a program summary.
The plan is input to the applier/lowerer; nothing here executes. The
per-sample ``precision_plan.json`` (PLAN_FILENAME from
build_measure_manifest, the handoff authority) is the canonical seam
artifact consumed by build_measure_manifest — written through
``write_plan`` (the ONE write predicate) by the CLI below and intended
for run_dynamic_round.stage_plan alike.
"""

from __future__ import annotations

import time
from argparse import ArgumentParser
from collections import defaultdict, deque
from pathlib import Path

import torch

from build_measure_manifest import PLAN_FILENAME
from direct_style import write_json_atomic
from gemm_pipeline_analysis import NORM_TIR, classify
from inductor_counterfactual import build_site
from lowering_semantics import trace_semantics
from pair_analysis_common import (
    PairGraph,
    SELF_ATTR,
    artifact_path,
    iter_sample_dirs,
    operator_label,
    site_owner,
)
from sample_benchmark_callgraphs import OUT_ROOT, SUITE_DYNAMIC

PLAN_SCHEMA = 2  # 2: suffix-sequence chains + basis + chain_candidates

ABSORBING_LABELS = {
    "F.layer_norm", "F.softmax", "method:softmax", "F.batch_norm",
    "F.group_norm", "method:mean", "F.gelu", "F.relu", "F.silu",
    "torch.sigmoid", "F.sigmoid", "torch.tanh",
}
# Same four prefixes gemm_pipeline_analysis.NORM_TIR declares (order was the
# only difference); the pipeline analysis is the authority for the set.
ABSORBING_TIR = NORM_TIR
SENSITIVE_LABELS = {"method:sum", "torch.sum", "method:norm", "torch.linalg"}

# Chain-walk horizon: hops past which the walk STOPS AND SAYS SO — the
# stop lands in the chain-candidate record as reason_code 'horizon'
# (the old cap of 5 was a silent decline).
CHAIN_HORIZON = 8


def _resolve_torch_callable(name: str):
    """``name`` -> a torch callable, or None. Mechanical lookup only —
    torch.nn.functional first, then torch — no alias tables."""

    fn = getattr(torch.nn.functional, name, None)
    if fn is None:
        fn = getattr(torch, name, None)
    return fn if callable(fn) else None


def _pointwise_traceable(name: str, memo: dict) -> bool:
    """Derived pointwise membership: does ``name`` resolve to a torch
    callable whose unary trace classifies pointwise (torch's own
    ``Tag.pointwise`` via ``trace_semantics``)? Memoized per analyze()
    call — a pure classification, not evidence."""

    if name in memo:
        return memo[name]
    fn = _resolve_torch_callable(name)
    verdict = False
    if fn is not None:
        traced, _reason = trace_semantics(fn)
        verdict = traced is not None
    memo[name] = verdict
    return verdict


def analyze(sample_dir: Path, owners=None, absorb_horizon: int = 24) -> dict | None:
    """Precision plan for one sample directory.

    ``owners`` (a set of owner-class simple names, or None for no
    restriction) is applied per site BEFORE fused-chain derivation and
    the rung summary, so plan, fused_chains, rungs, and gemm_sites always
    agree for the same owner set.

    Returns ``None`` only when the pygraph artifact is absent (static
    evidence missing — callers must not conflate this with an analyzed
    empty plan, which returns a dict with ``gemm_sites == 0`` and
    ``status == "ok"``).
    """

    if not artifact_path(sample_dir, "pygraph").exists():
        return None
    graph = PairGraph(sample_dir)
    nodes = graph.nodes
    succs = graph.succs
    preds = graph.preds
    tir_by_node = graph.tir
    pointwise_memo: dict[str, bool] = {}

    entry_functions = {
        e.split(":")[-1].split(".")[-1] for e in graph.manifest.get("entries", [])
    }
    callers_of: dict[str, set[str]] = defaultdict(set)
    for record in graph.manifest.get("functions", []):
        for callee in record.get("callees", []):
            callers_of[callee].add(record["key"])
    nodes_by_function: dict[str, list[int]] = defaultdict(list)
    for node_id, node in nodes.items():
        if node["kind"] in ("call", "leaf"):
            nodes_by_function[node.get("function") or ""].append(node_id)
    call_sites_of: dict[str, list[int]] = defaultdict(list)
    for callee_key, caller_keys in callers_of.items():
        simple = callee_key.split(":")[-1].split(".")[-1]
        for caller_key in caller_keys:
            for node_id in nodes_by_function.get(caller_key, ()):
                head = (nodes[node_id].get("text") or "").split("(")[0].rsplit(".", 1)[-1]
                if head == simple or head == callee_key.split(":")[-1]:
                    call_sites_of[callee_key].append(node_id)
    # DESCENT tables (the abnegated half of the absorption walk): at an
    # in-set call site the value's fate is the CALLEE's treatment of its
    # tensor parameter — the metadata (manifest params + per-function
    # dataflow) has carried this since the emitter's first version.
    callee_at_site = {site: callee for callee, sites in call_sites_of.items() for site in sites}
    param_entry: dict[str, list[int]] = defaultdict(list)
    node_function = {node_id: (node.get("function") or "") for node_id, node in nodes.items()}
    first_tensor_param: dict[str, str] = {}
    for record in graph.manifest.get("functions", []):
        for param_name, param_type in record.get("params") or []:
            if param_name == "self":
                continue
            if param_type in ("T_Tensor", "T_Any") or str(param_type).startswith("T_"):
                first_tensor_param[record["key"]] = param_name
                break
    for edge in graph.raw.get("dataflow_edges", []):
        to_id = graph.canonical.get(edge["to"], edge["to"])
        fn_key = node_function.get(to_id, "")
        wanted = first_tensor_param.get(fn_key)
        if wanted is not None and edge.get("value") == wanted and to_id in nodes:
            param_entry[fn_key].append(to_id)

    def is_absorbing(node_id: int) -> bool:
        node = nodes[node_id]
        nominal = receiver_nominal(node)
        if nominal is not None and any(
            nominal.startswith(n)
            for n in ("LayerNorm", "RmsNorm", "BatchNorm", "GroupNorm", "RMSNorm",
                      "GELU", "QuickGELU", "SiLU", "ReLU", "Hardswish", "Sigmoid", "Tanh", "Softmax")
        ):
            return True
        if operator_label(node) in ABSORBING_LABELS:
            return True
        if any(t.startswith(ABSORBING_TIR) for t in tir_by_node.get(node_id, ())):
            return True
        text = node.get("text") or ""
        if node["kind"] in ("call", "leaf") and "(" in text:
            return any(t.startswith(ABSORBING_TIR) for t in graph.pred_tir(node_id))
        return False

    def is_sensitive(node_id: int) -> bool:
        return operator_label(nodes[node_id]) in SENSITIVE_LABELS

    def output_absorbed(gemm_id: int) -> tuple[bool | None, str]:
        queue = deque((successor, 0) for successor in succs.get(gemm_id, ()))
        visited = set()
        unknown = False
        frontier: list[str] = []
        descents = [0]
        if not queue:
            return None, "no consumers visible"
        while queue:
            node_id, depth = queue.popleft()
            if node_id in visited or depth > absorb_horizon:
                continue
            visited.add(node_id)
            if is_absorbing(node_id):
                continue
            node = nodes[node_id]
            if node["kind"] == "return":
                function_key = node.get("function") or ""
                simple = function_key.split(":")[-1].split(".")[-1]
                if simple in entry_functions:
                    return False, f"reaches entry return at {node_id}"
                continuations = call_sites_of.get(function_key, ())
                if not continuations:
                    return False, f"return with unmapped call sites in {function_key.split(':')[-1]}"
                for site in continuations:
                    for successor in succs.get(site, ()):
                        queue.append((successor, depth + 1))
                continue
            if is_sensitive(node_id):
                return False, f"path reaches sensitive node {node_id} ({operator_label(node)})"
            callee = callee_at_site.get(node_id)
            if callee is not None and param_entry.get(callee):
                # DESCEND: follow the value into the callee's body via its
                # first tensor parameter (positional heuristic, recorded in
                # the verdict; the parity gate arbitrates). Downstream of
                # the call resumes via the existing return-ascension.
                descents[0] += 1
                for entry_node in param_entry[callee]:
                    queue.append((entry_node, depth + 1))
                continue
            consumers = succs.get(node_id, ())
            if not consumers:
                unknown = True
                frontier.append(f"{node['kind']}:{operator_label(node)}@{(node.get('py') or {}).get('line')}")
                continue
            for successor in consumers:
                queue.append((successor, depth + 1))
        if unknown:
            return None, ("inconclusive: dataflow gap at [" + "; ".join(frontier[:3]) + "]"
                          + (f" ({descents[0]} descents)" if descents[0] else ""))
        if descents[0]:
            return True, f"all paths absorbed (interprocedural: {descents[0]} descents)"
        return True, "all paths absorbed"

    # Resolved divergence (documented, not silent): gemm_pipeline_analysis's
    # GEMM_TIR additionally contains "T_ConvNormAct"; the live plan path's
    # weight-static / pred-TIR witness deliberately keeps this narrower tuple.
    LINEAR_TIR = ("T_Linear", "T_Conv1d", "T_Conv2d", "T_Conv3d", "T_NDLinear")
    LINEAR_NOMINAL = ("Linear", "Conv1d", "Conv2d", "Conv3d", "NDLinear")
    NORM_NOMINAL = ("LayerNorm", "RmsNorm", "BatchNorm", "GroupNorm", "RMSNorm")

    def receiver_nominal(node) -> str | None:
        match = SELF_ATTR.match(node.get("text") or "")
        if not match:
            return None
        # Class-attribute nominal types straight from the manifest (the
        # cached PairGraph join): type evidence for method-call receivers
        # ("self.fc1(x)") without relying on TIR attachment to any twin.
        owner = site_owner(node.get("function") or "")
        return graph.attribute_nominals.get((owner, match.group(1)))

    def gemm_basis(node_id: int, node) -> dict | None:
        """The evidence tier that certifies this node as a GEMM site, or
        None. Recording WHICH tier admitted a site makes miscertification
        traceable and tier-precision statistics readable off the plan.
        Activation-module receivers are rejected by the DERIVED pointwise
        classification (traced), not a hand list."""

        nominal = receiver_nominal(node)
        if nominal is not None:
            if any(nominal.startswith(n) for n in NORM_NOMINAL):
                return None
            if _pointwise_traceable(nominal.lower(), pointwise_memo):
                return None  # a pointwise module receiver is not a contraction
            if any(nominal.startswith(n) for n in LINEAR_NOMINAL):
                return {"tier": "nominal", "value": nominal}
        kind = classify(node, tir_by_node.get(node_id, []))
        if kind == "norm" or is_absorbing(node_id):
            return None
        if kind == "gemm":
            return {"tier": "tir_classify", "value": kind}
        text = node.get("text") or ""
        if node["kind"] in ("call", "leaf") and "(" in text and "norm" not in text.split("(")[0].lower():
            hits = [t for t in graph.pred_tir(node_id) if t.startswith(LINEAR_TIR)]
            if hits:
                return {"tier": "pred_tir", "value": hits[0]}
        return None

    plan = []
    excluded = []
    site_node: dict[int, int] = {}
    for node_id, node in nodes.items():
        basis = gemm_basis(node_id, node)
        if basis is None:
            continue
        site, site_reason = build_site(node.get("function"),
                                       (node.get("py") or {}).get("line"))
        if site is None:
            # A site without buildable identity can never be matched by
            # any downstream mechanism — recorded, not silently minted
            # as "None@None".
            excluded.append({"reason_code": "site_identity_missing",
                             "detail": site_reason,
                             "statement": (node.get("text") or "")[:70]})
            continue
        if owners is not None and site_owner(site) not in owners:
            continue
        weight_static = any(
            operator_label(nodes[p]) == "attribute" or (nodes[p].get("text") or "").startswith("self.")
            for p in preds.get(node_id, ())
        ) or any(t.startswith(LINEAR_TIR) for t in graph.pred_tir(node_id))
        absorbed, certificate = output_absorbed(node_id)
        if absorbed is None:
            rung = "bf16_unknown"
        elif absorbed and weight_static:
            rung = "nvfp4"
        elif absorbed:
            rung = "fp8_e4m3"
        else:
            rung = "bf16"
        attr_match = SELF_ATTR.match(node.get("text") or "")
        entry = {
            "site": site,
            # Presentation ONLY — nothing dispatches on this field (the
            # receiver attribute is carried explicitly as linear_attr).
            "statement": (node.get("text") or "")[:70],
            "linear_attr": attr_match.group(1) if attr_match else None,
            "rung": rung,
            "weight_static": weight_static,
            "certificate": certificate,
            "basis": basis,
        }
        site_node[len(plan)] = node_id
        plan.append(entry)

    def suffix_candidates(node_id: int, node) -> list[str]:
        """Mechanical op-name candidates for one node, no alias tables:
        receiver nominal (lowercased), operator label with its F./torch./
        method: prefix stripped, and TIR type names with T_ stripped.
        Resolution + traced classification decide membership."""

        names: list[str] = []
        nominal = receiver_nominal(node)
        if nominal:
            names.append(nominal.lower())
        label = operator_label(node) or ""
        for prefix in ("F.", "torch.", "method:"):
            if label.startswith(prefix):
                names.append(label[len(prefix):])
        for t in list(tir_by_node.get(node_id, ())) + list(graph.pred_tir(node_id)):
            if t.startswith("T_"):
                names.append(t[2:].split("(")[0].split("[")[0].lower())
        seen: set[str] = set()
        ordered = []
        for name in names:
            if name and name not in seen:
                seen.add(name)
                ordered.append(name)
        return ordered

    def pointwise_name(node_id: int) -> str | None:
        for name in suffix_candidates(node_id, nodes[node_id]):
            if _pointwise_traceable(name, pointwise_memo):
                return name
        return None

    # DATAFLOW-derived fused chains, for EVERY plan entry (no SELF_ATTR
    # gate, no activation vocabulary): walk consumers to the maximal
    # traced-pointwise frontier. Every entry yields a candidate record;
    # a chain exists iff the suffix is nonempty.
    # Function A of the dyad: the chain EXTENT comes from the section
    # sheaf over this sample's paired graphs — gluing by term unification
    # (graph_sheaf), bounded by computed obstructions — instead of the
    # greedy one-consumer walk. Grammar of the artifact is unchanged, so
    # the runtime application (function B) applies extents as before.
    from vir_section_sheaf import build_sections
    from graph_sheaf import sheafify

    sheaf_sections, sheaf_edges = build_sections(Path(sample_dir))
    edge_pairs = {(e["from"], e["to"]) for e in sheaf_edges}

    def _adjacent(a_section, b_section):
        if a_section.region & b_section.region:
            return True
        return any((x, y) in edge_pairs or (y, x) in edge_pairs
                   for x in a_section.region for y in b_section.region)

    def _classify(value, path, left, right, a_section, b_section):
        if path and path[0] == 2:
            return "loop_carry"
        if path and path[0] == 1:
            return "access_pattern"
        return "type"

    glued_sections, sheaf_obstructions = sheafify(sheaf_sections, _adjacent, _classify)
    section_of_node: dict[int, frozenset] = {}
    for glued in glued_sections:
        for member in glued.region:
            section_of_node[member] = glued.region
    obstruction_at: dict[str, str] = {}
    for obstruction in sheaf_obstructions:
        obstruction_at.setdefault(obstruction.value, obstruction.kind)

    fused_chains = []
    chain_candidates = []
    for index, entry in enumerate(plan):
        suffix = []
        untaken = []
        stop = None
        seed = site_node[index]
        seed_line = None
        if "@" in entry["site"]:
            tail = entry["site"].rsplit("@", 1)[1]
            seed_line = int(tail) if tail.isdigit() else None
        region = section_of_node.get(seed, frozenset([seed]))
        # Downstream members of the glued section, in dataflow (BFS) order
        # from the seed; same-line twins traverse transparently as before.
        visited = {seed}
        frontier = deque([seed])
        ordered_members = []
        while frontier:
            current = frontier.popleft()
            for consumer in succs.get(current, ()):
                if consumer in visited:
                    continue
                visited.add(consumer)
                if consumer in region:
                    ordered_members.append(consumer)
                    frontier.append(consumer)
                else:
                    # The section boundary crossing, recorded as before.
                    untaken.append({
                        "node": consumer,
                        "line": (nodes[consumer].get("py") or {}).get("line"),
                        "label": operator_label(nodes[consumer]),
                    })
        capped = ordered_members[:CHAIN_HORIZON]
        for member in capped:
            line = (nodes[member].get("py") or {}).get("line")
            if seed_line is not None and line == seed_line:
                continue  # the seed expression's own twin
            name = pointwise_name(member)
            if name is not None:
                suffix.append({"name": name, "line": line})
        if not suffix:
            stop = ("section_extent_empty",
                    f"glued region size {len(region)}; no downstream pointwise members")
        elif len(ordered_members) > CHAIN_HORIZON:
            stop = ("horizon", f"section extent capped at {CHAIN_HORIZON} members")
        crossing_kinds: dict[str, int] = {}
        for edge in sheaf_edges:
            if (edge["from"] in region) != (edge["to"] in region):
                kind = obstruction_at.get(edge["value"])
                if kind is not None:
                    crossing_kinds[kind] = crossing_kinds.get(kind, 0) + 1
        candidate = {
            "site": entry["site"],
            "formed": bool(suffix),
            "reason_code": "ok" if suffix else (stop[0] if stop else "ok"),
            "detail": stop[1] if stop else None,
            "suffix_len": len(suffix),
            "untaken_branches": untaken,
            "extent_source": "section_sheaf",
            "region_size": len(region),
            "boundary_obstructions": crossing_kinds,
        }
        chain_candidates.append(candidate)
        if suffix:
            fused_chains.append({
                "owner": site_owner(entry["site"]),
                "linear_attr": entry["linear_attr"],  # decoration, never a gate
                "suffix": suffix,
                "act_line": suffix[0]["line"],
                "rung": entry["rung"],
                "site": entry["site"],
            })

    summary = defaultdict(int)
    for entry in plan:
        summary[entry["rung"]] += 1
    return {
        "schema": PLAN_SCHEMA,
        "status": "ok",
        "sample": Path(sample_dir).name,
        "produced_unix": int(time.time()),
        "gemm_sites": len(plan),
        "rungs": dict(summary),
        "fused_chains": fused_chains,
        "chain_candidates": chain_candidates,
        "excluded": excluded,
        "plan": plan,
    }


def write_plan(sample_dir: Path, report: dict) -> bool:
    """The ONE write predicate for the per-dir seam artifact: write iff
    the plan carries sites or chains (a zero-site artifact would let the
    manifest queue JITs for models with nothing planned). Both drivers —
    this CLI and run_dynamic_round.stage_plan — are meant to call this
    instead of keeping divergent inline predicates. Returns whether the
    artifact was written."""

    if report and (report.get("gemm_sites") or report.get("fused_chains")):
        write_json_atomic(Path(sample_dir) / PLAN_FILENAME, report)
        return True
    return False


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default=SUITE_DYNAMIC)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT,
                        help="data root for the suite aggregate (default: the "
                             "imported OUT_ROOT authority)")
    arguments = parser.parse_args()
    reports = []
    for _suite, sample_dir in iter_sample_dirs(suites=(arguments.suite,)):
        report = analyze(sample_dir)
        if report is None:
            continue
        write_plan(sample_dir, report)
        if report["gemm_sites"]:
            reports.append(report)
            print(f"{report['sample'][:55]:55s} sites={report['gemm_sites']:3d} rungs={report['rungs']}")
    # The suite aggregate is derived from the per-dir reports written above.
    out = arguments.out_root / arguments.suite / "precision_plans.json"
    write_json_atomic(out, reports)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
