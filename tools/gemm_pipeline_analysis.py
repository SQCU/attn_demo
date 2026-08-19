"""Pipeline analysis over the aligned pair: GEMM segments and fusion headroom.

For each sampled program's dataflow DAG, classify nodes into GEMM-class,
normalization-class, pointwise-class, and other — using *both* channels of
the pair: operator tokens where the Python text names the operation, and
Vine TIR types where it does not (a module call ``self.qkv(x)`` carries no
operator token, but its TIR type names the Linear). Then compute the
structures a GEMM-bound pipeline exposes:

* **epilogue chains** — maximal single-consumer pointwise/norm runs
  downstream of each GEMM (fusible into the GEMM epilogue; their total
  length is the fusion headroom Inductor's template epilogue can absorb);
* **prologue chains** — the mirror upstream;
* **horizontal groups** — GEMMs sharing a producer with no path between
  them (batchable: the q/k/v pattern);
* **headroom fraction** — chain ops / total ops: the static upper bound on
  what non-GEMM elimination can buy, to be compared against the measured
  kernel-time decomposition (gemm_fraction) and the measured mode deltas.

Joined against immutable dynamic rows; never triggers a JIT.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from graph_congruence import operator_label  # noqa: E402

SAMPLES = PROJECT_ROOT / "figures" / "vine_lowering" / "benchmark_samples"

GEMM_LABELS = {
    "op:matmul", "torch.matmul", "method:matmul", "torch.bmm", "torch.einsum",
    "F.linear", "F.conv2d", "F.scaled_dot_product_attention",
}
# Operator classes only: container module types (Attention, Mlp, ...)
# would contaminate every node in their bodies.
GEMM_TIR = ("T_Linear", "T_Conv1d", "T_Conv2d", "T_Conv3d", "T_ConvNormAct", "T_NDLinear")
NORM_LABELS = {"F.layer_norm", "F.batch_norm", "F.softmax", "method:softmax", "method:mean", "F.group_norm"}
NORM_TIR = ("T_LayerNorm", "T_BatchNorm", "T_GroupNorm", "T_RmsNorm")
POINTWISE_LABELS = {
    "op:add", "op:sub", "op:mul", "op:div", "op:pow", "F.gelu", "F.relu",
    "F.silu", "F.sigmoid", "torch.sigmoid", "torch.tanh", "method:add_",
    "method:mul_", "method:mul", "method:add", "method:clamp", "method:to",
    "method:reshape", "method:view", "method:permute", "method:transpose",
    "method:contiguous", "method:flatten", "method:chunk", "method:unbind",
}


def classify(node, tir_types: list[str]) -> str:
    label = operator_label(node)
    is_call = node["kind"] in ("call", "leaf") and "(" in (node.get("text") or "")
    if label in GEMM_LABELS or (is_call and any(t.startswith(GEMM_TIR) for t in tir_types)):
        return "gemm"
    if label in NORM_LABELS or any(t.startswith(NORM_TIR) for t in tir_types):
        return "norm"
    if label in POINTWISE_LABELS:
        return "pointwise"
    return "other"


def analyze(sample_dir: Path) -> dict | None:
    pygraph_path = sample_dir / "callgraph.pygraph.json"
    paired_path = sample_dir / "callgraph.paired.json"
    if not pygraph_path.exists():
        return None
    pygraph = json.loads(pygraph_path.read_text())
    tir_by_node = defaultdict(list)
    if paired_path.exists():
        paired = json.loads(paired_path.read_text())
        for fragment in paired.get("fragments", []):
            for line in fragment.get("lines", {}).values():
                tys = [e.get("ty") for e in line.get("tir", []) if e.get("ty")]
                for node_id in line.get("py_nodes", []):
                    tir_by_node[node_id].extend(tys)

    nodes = {n["id"]: n for n in pygraph["nodes"]}
    kind = {nid: classify(n, tir_by_node.get(nid, [])) for nid, n in nodes.items()}
    succs = defaultdict(list)
    preds = defaultdict(list)
    for edge in pygraph["dataflow_edges"]:
        succs[edge["from"]].append(edge["to"])
        preds[edge["to"]].append(edge["from"])

    gemms = [nid for nid, k in kind.items() if k == "gemm"]
    epilogue_ops = 0
    prologue_ops = 0
    chains = []
    for gemm in gemms:
        length = 0
        current = gemm
        while True:
            consumers = succs.get(current, [])
            if len(consumers) != 1:
                break
            nxt = consumers[0]
            if kind.get(nxt) not in ("pointwise", "norm"):
                break
            length += 1
            current = nxt
        if length:
            chains.append(length)
            epilogue_ops += length
        length = 0
        current = gemm
        while True:
            producers = preds.get(current, [])
            if len(producers) != 1:
                break
            prv = producers[0]
            if kind.get(prv) not in ("pointwise", "norm") or len(succs.get(prv, [])) != 1:
                break
            length += 1
            current = prv
        prologue_ops += length

    # horizontal groups: gemms sharing a producer, mutually unreachable
    by_producer = defaultdict(list)
    for gemm in gemms:
        for producer in preds.get(gemm, []):
            by_producer[producer].append(gemm)
    horizontal_groups = sum(1 for members in by_producer.values() if len(set(members)) >= 2)

    total = len(nodes)
    counts = defaultdict(int)
    for k in kind.values():
        counts[k] += 1
    return {
        "sample": sample_dir.name,
        "nodes": total,
        "gemm_ops": counts["gemm"],
        "norm_ops": counts["norm"],
        "pointwise_ops": counts["pointwise"],
        "epilogue_chain_ops": epilogue_ops,
        "prologue_chain_ops": prologue_ops,
        "mean_epilogue_chain": round(sum(chains) / len(chains), 2) if chains else 0,
        "horizontal_gemm_groups": horizontal_groups,
        "headroom_fraction": round((epilogue_ops + prologue_ops) / total, 3) if total else None,
        "pointwise_per_gemm": round((counts["pointwise"] + counts["norm"]) / counts["gemm"], 2) if counts["gemm"] else None,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="timm-dynamic")
    parser.add_argument("--out", type=Path, default=None)
    arguments = parser.parse_args()
    rows = []
    for sample_dir in sorted((SAMPLES / arguments.suite).iterdir()):
        if sample_dir.is_dir():
            row = analyze(sample_dir)
            if row:
                rows.append(row)
                print(json.dumps(row))
    out = arguments.out or SAMPLES / arguments.suite / "gemm_pipeline_analysis.json"
    out.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
