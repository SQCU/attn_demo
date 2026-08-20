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
executes.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict, deque
import json
import re
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from graph_congruence import operator_label  # noqa: E402
from gemm_pipeline_analysis import classify  # noqa: E402

SAMPLES = PROJECT_ROOT / "figures" / "vine_lowering" / "benchmark_samples"

ABSORBING_LABELS = {
    "F.layer_norm", "F.softmax", "method:softmax", "F.batch_norm",
    "F.group_norm", "method:mean", "F.gelu", "F.relu", "F.silu",
    "torch.sigmoid", "F.sigmoid", "torch.tanh",
}
ABSORBING_TIR = ("T_LayerNorm", "T_RmsNorm", "T_BatchNorm", "T_GroupNorm")
SENSITIVE_LABELS = {"method:sum", "torch.sum", "method:norm", "torch.linalg"}


def analyze(sample_dir: Path, absorb_horizon: int = 24) -> dict | None:
    pygraph_path = sample_dir / "callgraph.pygraph.json"
    if not pygraph_path.exists():
        return None
    pygraph = json.loads(pygraph_path.read_text())
    paired_path = sample_dir / "callgraph.paired.json"
    tir_by_node = defaultdict(list)
    if paired_path.exists():
        paired = json.loads(paired_path.read_text())
        for fragment in paired.get("fragments", []):
            for line in fragment.get("lines", {}).values():
                tys = [e.get("ty") for e in line.get("tir", []) if e.get("ty")]
                for node_id in line.get("py_nodes", []):
                    tir_by_node[node_id].extend(tys)
    nodes = {n["id"]: n for n in pygraph["nodes"]}
    succs = defaultdict(list)
    preds = defaultdict(list)
    for edge in pygraph["dataflow_edges"]:
        succs[edge["from"]].append(edge["to"])
        preds[edge["to"]].append(edge["from"])

    # Interprocedural continuation: a non-entry return continues at the
    # call sites of its function. Call sites are matched via the manifest
    # callee lists (caller -> callees) and the call node's head token.
    manifest_path = sample_dir / "callgraph.manifest.json"
    entry_functions = set()
    call_sites_of: dict[str, list[int]] = defaultdict(list)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        entry_functions = {e.split(":")[-1].split(".")[-1] for e in manifest.get("entries", [])}
        callers_of: dict[str, set[str]] = defaultdict(set)
        for record in manifest.get("functions", []):
            for callee in record.get("callees", []):
                callers_of[callee].add(record["key"])
        nodes_by_function: dict[str, list[int]] = defaultdict(list)
        for node_id, node in nodes.items():
            if node["kind"] in ("call", "leaf"):
                nodes_by_function[node.get("function") or ""].append(node_id)
        for callee_key, caller_keys in callers_of.items():
            simple = callee_key.split(":")[-1].split(".")[-1]
            for caller_key in caller_keys:
                for node_id in nodes_by_function.get(caller_key, ()):
                    text = (nodes[node_id].get("text") or "")
                    head = text.split("(")[0].rsplit(".", 1)[-1]
                    if head == simple or head == callee_key.split(":")[-1]:
                        call_sites_of[callee_key].append(node_id)

    def is_absorbing(node_id: int) -> bool:
        node = nodes[node_id]
        if operator_label(node) in ABSORBING_LABELS:
            return True
        if any(t.startswith(ABSORBING_TIR) for t in tir_by_node.get(node_id, ())):
            return True
        # Norm module calls: the T_LayerNorm/T_RmsNorm type sits on the
        # attribute read feeding the call, not on the call node itself.
        text = node.get("text") or ""
        if node["kind"] in ("call", "leaf") and "(" in text:
            return any(
                t.startswith(ABSORBING_TIR)
                for p in preds.get(node_id, ())
                for t in tir_by_node.get(p, ())
            )
        return False

    def is_sensitive(node_id: int) -> bool:
        node = nodes[node_id]
        if operator_label(node) in SENSITIVE_LABELS:
            return True
        return node["kind"] == "return"

    def output_absorbed(gemm_id: int) -> tuple[bool, str]:
        """BFS forward: every path hits an absorbing node before a sensitive one."""

        queue = deque((successor, 0) for successor in succs.get(gemm_id, ()))
        visited = set()
        unknown = [False]
        if not queue:
            return False, "no consumers visible"
        while queue:
            node_id, depth = queue.popleft()
            if node_id in visited or depth > absorb_horizon:
                continue
            visited.add(node_id)
            if is_absorbing(node_id):
                continue  # this path certified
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
                # Dataflow gap (receiver uses, emitter coverage): the path
                # is inconclusive, not refuted.
                unknown[0] = True
                continue
            for successor in consumers:
                queue.append((successor, depth + 1))
        if unknown[0]:
            return None, "inconclusive: dataflow gap on some path"
        return True, "all paths absorbed"

    LINEAR_TIR = ("T_Linear", "T_Conv1d", "T_Conv2d", "T_Conv3d", "T_NDLinear")

    def is_gemm_site(node_id: int, node) -> bool:
        kind = classify(node, tir_by_node.get(node_id, []))
        if kind == "norm":
            # Norm calls read typed weight members; the norm test must win
            # over predecessor-typed GEMM detection.
            return False
        if kind == "gemm":
            return True
        # A module call is a GEMM when its callee attribute (a predecessor
        # in dataflow) is typed as a Linear/Conv: the call node itself
        # carries the *output* type.
        text = node.get("text") or ""
        if node["kind"] in ("call", "leaf") and "(" in text and "norm" not in text.split("(")[0].lower():
            return any(
                t.startswith(LINEAR_TIR)
                for p in preds.get(node_id, ())
                for t in tir_by_node.get(p, ())
            )
        return False

    plan = []
    for node_id, node in nodes.items():
        if not is_gemm_site(node_id, node):
            continue
        weight_static = any(
            operator_label(nodes[p]) == "attribute" or (nodes[p].get("text") or "").startswith("self.")
            for p in preds.get(node_id, ())
        )
        absorbed, certificate = output_absorbed(node_id)
        if absorbed is None:
            plan.append({
                "site": f"{node.get('function')}@{(node.get('py') or {}).get('line')}",
                "statement": (node.get("text") or "")[:70],
                "rung": "bf16_unknown",
                "weight_static": weight_static,
                "certificate": certificate,
            })
            continue
        if absorbed and weight_static:
            rung, scale_plan = "nvfp4", "weight: static block-16 e4m3 scales; activation: epilogue block-16 witnesses; accum fp32"
        elif absorbed:
            rung, scale_plan = "fp8_e4m3", "rowwise dynamic scales; accum fp32"
        else:
            rung, scale_plan = "bf16", "none"
        plan.append({
            "site": f"{node.get('function')}@{(node.get('py') or {}).get('line')}",
            "statement": (node.get("text") or "")[:70],
            "rung": rung,
            "weight_static": weight_static,
            "certificate": certificate,
        })
    # Fused-region chains: a module-call GEMM whose single-consumer chain
    # (within the body) reaches an activation call -- the canonical
    # epilogue-fusible region the tile stage lowers as one kernel.
    ACTIVATION_TIR = ("T_GELU", "T_SiLU", "T_ReLU", "T_Hardswish", "T_QuickGELU")
    ACTIVATION_LABELS = {"F.gelu", "F.silu", "F.relu", "torch.sigmoid", "F.sigmoid"}

    def activation_name(node_id: int) -> str | None:
        node = nodes[node_id]
        label = operator_label(node)
        if label in ACTIVATION_LABELS:
            return label.split(".")[-1]
        for p in preds.get(node_id, ()):
            for t in tir_by_node.get(p, ()):
                for prefix in ACTIVATION_TIR:
                    if t.startswith(prefix):
                        return prefix[2:].lower()
        return None

    fused_chains = []
    for entry in plan:
        match = re.match(r"self\.([A-Za-z_][A-Za-z_0-9]*)\(", entry["statement"])
        if not match:
            continue
        # find the plan node id back from evidence: reparse via site line
        site_line = entry["site"].rsplit("@", 1)[-1]
        candidates = [
            nid for nid, n in nodes.items()
            if str((n.get("py") or {}).get("line")) == site_line
            and (n.get("text") or "").startswith(f"self.{match.group(1)}(")
        ]
        for gemm_id in candidates[:1]:
            current = gemm_id
            for _hop in range(4):
                consumers = succs.get(current, ())
                if len(consumers) != 1:
                    break
                current = consumers[0]
                act = activation_name(current)
                if act:
                    act_match = re.match(r"self\.([A-Za-z_][A-Za-z_0-9]*)\(", nodes[current].get("text") or "")
                    fused_chains.append({
                        "owner": entry["site"].split(":")[-1].split(".")[0],
                        "linear_attr": match.group(1),
                        "activation": act,
                        "activation_attr": act_match.group(1) if act_match else None,
                        "rung": entry["rung"],
                    })
                    break

    summary = defaultdict(int)
    for entry in plan:
        summary[entry["rung"]] += 1
    return {"sample": sample_dir.name, "gemm_sites": len(plan), "rungs": dict(summary), "fused_chains": fused_chains, "plan": plan}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="timm-dynamic")
    arguments = parser.parse_args()
    reports = []
    for sample_dir in sorted((SAMPLES / arguments.suite).iterdir()):
        if sample_dir.is_dir():
            report = analyze(sample_dir)
            if report and report["gemm_sites"]:
                reports.append(report)
                print(f"{report['sample'][:55]:55s} sites={report['gemm_sites']:3d} rungs={report['rungs']}")
    out = SAMPLES / arguments.suite / "precision_plans.json"
    out.write_text(json.dumps(reports, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
