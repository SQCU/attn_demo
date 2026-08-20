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

Output: per-site plan {site, kind, rung, scale_plan, certificate} plus a
program summary. The plan is input to the applier/lowerer; nothing here
executes. The per-sample ``precision_plan.json`` (PLAN_FILENAME from
build_measure_manifest, the handoff authority) is the canonical seam
artifact consumed by build_measure_manifest — written by the CLI below
and by run_dynamic_round.stage_plan alike.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict, deque
from pathlib import Path

from build_measure_manifest import PLAN_FILENAME
from direct_style import write_json_atomic
from gemm_pipeline_analysis import NORM_TIR, classify
from pair_analysis_common import (
    PairGraph,
    SELF_ATTR,
    artifact_path,
    iter_sample_dirs,
    operator_label,
    site_owner,
)
from sample_benchmark_callgraphs import OUT_ROOT, SUITE_DYNAMIC

ABSORBING_LABELS = {
    "F.layer_norm", "F.softmax", "method:softmax", "F.batch_norm",
    "F.group_norm", "method:mean", "F.gelu", "F.relu", "F.silu",
    "torch.sigmoid", "F.sigmoid", "torch.tanh",
}
# Same four prefixes gemm_pipeline_analysis.NORM_TIR declares (order was the
# only difference); the pipeline analysis is the authority for the set.
ABSORBING_TIR = NORM_TIR
SENSITIVE_LABELS = {"method:sum", "torch.sum", "method:norm", "torch.linalg"}


def analyze(sample_dir: Path, owners=None, absorb_horizon: int = 24) -> dict | None:
    """Precision plan for one sample directory.

    ``owners`` (a set of owner-class simple names, or None for no
    restriction) is applied per site BEFORE fused-chain derivation and
    the rung summary, so plan, fused_chains, rungs, and gemm_sites always
    agree for the same owner set. This absorbs the post-hoc re-filter and
    re-count run_dynamic_round.stage_plan used to perform on the returned
    dict (which omitted fused-chain rung consistency).
    """

    if not artifact_path(sample_dir, "pygraph").exists():
        return None
    graph = PairGraph(sample_dir)
    nodes = graph.nodes
    succs = graph.succs
    preds = graph.preds
    tir_by_node = graph.tir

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
            consumers = succs.get(node_id, ())
            if not consumers:
                unknown = True
                continue
            for successor in consumers:
                queue.append((successor, depth + 1))
        if unknown:
            return None, "inconclusive: dataflow gap on some path"
        return True, "all paths absorbed"

    # Resolved divergence (documented, not silent): gemm_pipeline_analysis's
    # GEMM_TIR additionally contains "T_ConvNormAct"; the live plan path's
    # weight-static / pred-TIR witness deliberately keeps this narrower tuple.
    LINEAR_TIR = ("T_Linear", "T_Conv1d", "T_Conv2d", "T_Conv3d", "T_NDLinear")
    LINEAR_NOMINAL = ("Linear", "Conv1d", "Conv2d", "Conv3d", "NDLinear")
    NORM_NOMINAL = ("LayerNorm", "RmsNorm", "BatchNorm", "GroupNorm", "RMSNorm")
    ACT_NOMINAL = ("GELU", "QuickGELU", "SiLU", "ReLU", "Hardswish", "Sigmoid", "Tanh")

    def receiver_nominal(node) -> str | None:
        match = SELF_ATTR.match(node.get("text") or "")
        if not match:
            return None
        # Class-attribute nominal types straight from the manifest (the
        # cached PairGraph join): type evidence for method-call receivers
        # ("self.fc1(x)") without relying on TIR attachment to any twin.
        owner = site_owner(node.get("function") or "")
        return graph.attribute_nominals.get((owner, match.group(1)))

    def is_gemm_site(node_id: int, node) -> bool:
        nominal = receiver_nominal(node)
        if nominal is not None:
            if any(nominal.startswith(n) for n in NORM_NOMINAL + ACT_NOMINAL):
                return False
            if any(nominal.startswith(n) for n in LINEAR_NOMINAL):
                return True
        kind = classify(node, tir_by_node.get(node_id, []))
        if kind == "norm" or is_absorbing(node_id):
            return False
        if kind == "gemm":
            return True
        text = node.get("text") or ""
        if node["kind"] in ("call", "leaf") and "(" in text and "norm" not in text.split("(")[0].lower():
            return any(t.startswith(LINEAR_TIR) for t in graph.pred_tir(node_id))
        return False

    plan = []
    site_node: dict[int, int] = {}
    for node_id, node in nodes.items():
        if not is_gemm_site(node_id, node):
            continue
        site = f"{node.get('function')}@{(node.get('py') or {}).get('line')}"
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
        entry = {
            "site": site,
            "statement": (node.get("text") or "")[:70],
            "rung": rung,
            "weight_static": weight_static,
            "certificate": certificate,
        }
        site_node[len(plan)] = node_id
        plan.append(entry)

    ACTIVATION_TIR = ("T_GELU", "T_SiLU", "T_ReLU", "T_Hardswish", "T_QuickGELU")
    ACTIVATION_LABELS = {"F.gelu", "F.silu", "F.relu", "torch.sigmoid", "F.sigmoid"}

    def activation_name(node_id: int) -> str | None:
        nominal = receiver_nominal(nodes[node_id])
        if nominal is not None and any(nominal.startswith(a) for a in ACT_NOMINAL):
            return nominal.lower()
        label = operator_label(nodes[node_id])
        if label in ACTIVATION_LABELS:
            return label.split(".")[-1]
        for t in tir_by_node.get(node_id, ()):
            for prefix in ACTIVATION_TIR:
                if t.startswith(prefix):
                    return prefix[2:].lower()
        for t in graph.pred_tir(node_id):
            for prefix in ACTIVATION_TIR:
                if t.startswith(prefix):
                    return prefix[2:].lower()
        return None

    fused_chains = []
    for index, entry in enumerate(plan):
        match = SELF_ATTR.match(entry["statement"])
        if not match:
            continue
        current = site_node[index]
        for _hop in range(5):
            consumers = succs.get(current, ())
            if not consumers or len(consumers) > 2:
                break
            current = consumers[0]
            act = activation_name(current)
            if act:
                act_match = SELF_ATTR.match(nodes[current].get("text") or "")
                fused_chains.append({
                    "owner": site_owner(entry["site"]),
                    "linear_attr": match.group(1),
                    "activation": act,
                    "activation_attr": act_match.group(1) if act_match else None,
                    "rung": entry["rung"],
                    "site": entry["site"],
                    "act_line": (nodes[current].get("py") or {}).get("line"),
                })
                break

    summary = defaultdict(int)
    for entry in plan:
        summary[entry["rung"]] += 1
    return {
        "sample": Path(sample_dir).name,
        "gemm_sites": len(plan),
        "rungs": dict(summary),
        "fused_chains": fused_chains,
        "plan": plan,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default=SUITE_DYNAMIC)
    arguments = parser.parse_args()
    reports = []
    for _suite, sample_dir in iter_sample_dirs(suites=(arguments.suite,)):
        report = analyze(sample_dir)
        if report is None:
            continue
        # The canonical per-dir seam artifact build_measure_manifest reads;
        # previously only run_dynamic_round.stage_plan wrote it, so a
        # standalone plan pass produced nothing the manifest could see.
        # Written only when the plan carries sites or chains (matching
        # stage_plan): a zero-site artifact would let the manifest queue
        # JITs for models with nothing planned.
        if report["gemm_sites"] or report.get("fused_chains"):
            write_json_atomic(sample_dir / PLAN_FILENAME, report)
        if report["gemm_sites"]:
            reports.append(report)
            print(f"{report['sample'][:55]:55s} sites={report['gemm_sites']:3d} rungs={report['rungs']}")
    # The suite aggregate is derived from the per-dir reports written above.
    out = OUT_ROOT / arguments.suite / "precision_plans.json"
    write_json_atomic(out, reports)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
