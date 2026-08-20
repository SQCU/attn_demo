"""Classify dataflow seams into the dependency-relation algebra.

Name-free strategy selection: each seam between tensor-producing ops is
classified by the *structure of its index relation*, from the pair's
operator labels, subscript syntax, and the Vine loop analysis — never by
recognizing an architecture. Classes and their strategy families:

  identity        -> zero-barrier persistent pipelining (measured 1.6-1.7x)
  bounded_shift   -> polyhedral skewing to tile-local
  low_rank        -> SMEM tree-reduce + persistent broadcast
  scan            -> Blelloch parallel scan (carried wire, affine update)
  bijection       -> fold into neighbor addressing (never materialize)
  sparse_gather   -> counted gather-reduce + one-time partition
  contraction     -> GEMM fragment retrieval

A fused-region proposal then composes strategies over a segment whose
classes are all locality-recoverable (everything except contraction and
unclassified), with contraction handled by fragment splice. Novel
architectures decompose into the same classes without being named.

The scan certificate is *semantic*: a loop the pair marks as carried
whose carried local is updated affinely (carry appears at most once, in
a top-level additive/multiplicative position) is scan-lowerable; the
final check is the a-posteriori associativity property test at splice
time, like every other validator.
"""

from __future__ import annotations

from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from graph_congruence import operator_label  # noqa: E402
from pair_analysis_common import PairGraph  # noqa: E402

SAMPLES = PROJECT_ROOT / "figures" / "vine_lowering" / "benchmark_samples"

IDENTITY_LABELS = {
    "op:add", "op:sub", "op:mul", "op:div", "op:pow", "F.gelu", "F.relu",
    "F.silu", "torch.sigmoid", "F.sigmoid", "torch.tanh", "method:add_",
    "method:mul_", "method:mul", "method:add", "method:clamp", "method:to",
    "torch.where", "method:masked_fill", "method:masked_fill_", "F.dropout", "method:float",
    "method:div_", "method:sub_", "method:sigmoid", "method:tanh",
    "method:exp", "method:abs", "method:neg", "method:relu", "method:gelu",
    "method:type_as", "method:clone", "method:detach", "method:half",
    "method:bfloat16", "method:sign", "method:reciprocal", "method:rsqrt",
    "method:sqrt", "method:log", "method:pow", "op:mod", "op:floordiv",
}
ALLOC_LABELS = {
    "method:new_empty", "method:new_full", "method:new_zeros",
    "method:new_ones", "torch.empty", "torch.zeros", "torch.ones",
    "torch.full", "torch.zeros_like", "torch.ones_like", "torch.empty_like",
    "torch.full_like", "method:zeros_like",
}
METADATA_TOKENS = ("shape", "dtype", "device", "ndim", "numel", "size", "stride", "is_cuda", "item", "dim")
HOST_HEADS = {
    "_assert", "isinstance", "len", "print", "getattr", "hasattr", "min",
    "max", "int", "float", "bool", "enumerate", "zip", "range", "tuple",
    "list", "sorted", "callable", "id", "type",
}
CONTROL_WRAPPERS = ("checkpoint", "checkpoint_seq", "torch.utils.checkpoint", "run_function")
COMPARISON = re.compile(r"(==|!=|<=|>=|<|>| is | in | and | or | not )")
LOW_RANK_LABELS = {
    "F.softmax", "method:softmax", "F.layer_norm", "F.batch_norm",
    "F.group_norm", "method:mean", "method:sum", "torch.sum", "method:amax",
    "method:var", "method:std", "F.adaptive_avg_pool2d", "method:norm",
}
BIJECTION_LABELS = {
    "method:permute", "method:transpose", "method:reshape", "method:view",
    "method:flatten", "method:contiguous", "method:chunk", "method:unbind",
    "torch.roll", "method:unfold", "method:squeeze", "method:unsqueeze",
}
CONTRACTION_LABELS = {
    "op:matmul", "torch.matmul", "method:matmul", "torch.bmm", "torch.einsum",
    "F.linear", "F.scaled_dot_product_attention",
}
BOUNDED_SHIFT_LABELS = {
    "F.conv2d", "F.conv1d", "F.conv3d", "F.avg_pool2d", "F.max_pool2d",
    "F.pad", "F.interpolate", "F.unfold",
}
SPARSE_LABELS = {
    "method:gather", "method:scatter_", "method:index_select",
    "method:index_add_", "torch.gather", "torch.scatter_add",
    "method:index_copy_", "torch.index_select", "method:take",
}


NOMINAL_CLASS = (
    (("Linear", "NDLinear"), "contraction"),
    (("Conv",), "bounded_shift"),
    (("LayerNorm", "BatchNorm", "GroupNorm", "RmsNorm", "RMSNorm", "Softmax"), "low_rank"),
    (("GELU", "QuickGELU", "SiLU", "ReLU", "Sigmoid", "Tanh", "Hardswish", "Identity", "Dropout", "DropPath"), "identity"),
)


def classify_node(node, tir_types: list[str], pred_tir: list[str], attribute_nominals=None) -> str:
    label = operator_label(node)
    text = (node.get("text") or "").strip()
    head = text.split("(")[0]
    # dispositions before class tests: metadata reads and bare SSA
    # mentions are not seams; allocators are capacity events.
    if label == "attribute" and head.rsplit(".", 1)[-1] in METADATA_TOKENS:
        return "not_a_seam"
    if "(" not in text and " " not in text and "[" not in text:
        return "not_a_seam"  # bare name/attr mention (SSA plumbing)
    if label in ALLOC_LABELS or head.rsplit(".", 1)[-1] in ("new_empty", "new_full", "new_zeros", "zeros_like", "empty_like", "full_like"):
        return "alloc"
    simple_head = head.rsplit(".", 1)[-1]
    if simple_head in HOST_HEADS:
        return "not_a_seam"  # host-side guard/introspection
    if any(w in head for w in CONTROL_WRAPPERS):
        return "inset_call_passthrough"  # control wrapper: seams live in the wrapped body
    if simple_head in ("item", "tolist"):
        return "not_a_seam"  # host sync: the roster's domain, not a tile seam
    if label == "subscript" and any(w in head for w in ("size", "stride", "shape", "num_", "dim", "padding", "ratio")):
        return "not_a_seam"  # config-tuple subscript, host metadata
    # Receiver-nominal typing from the manifest: "self.qkv(x)" classified by
    # the member's constructor class, exactly as the refinement inference does.
    if attribute_nominals and text.startswith("self.") and "(" in text:
        owner = (node.get("function") or "").split(":")[-1].split(".")[0]
        attribute = head[5:].split(".")[0].split("[")[0]
        nominal = attribute_nominals.get((owner, attribute))
        if nominal:
            for prefixes, cls in NOMINAL_CLASS:
                if any(nominal.startswith(p) for p in prefixes):
                    return cls
            return "inset_call_passthrough"  # module member of an in-set or composite class
    if COMPARISON.search(f" {text} ") and "(" not in text:
        # bare comparison/boolean: tensor-typed -> pointwise mask (identity);
        # otherwise host control flow.
        return "identity" if any(t.startswith("T_Tensor") for t in tir_types) else "not_a_seam"
    if label in CONTRACTION_LABELS:
        return "contraction"
    if label in LOW_RANK_LABELS:
        return "low_rank"
    if label in BOUNDED_SHIFT_LABELS:
        return "bounded_shift"
    if label in BIJECTION_LABELS:
        return "bijection"
    if label in SPARSE_LABELS:
        return "sparse_gather"
    if label in IDENTITY_LABELS:
        return "identity"
    all_types = list(tir_types) + list(pred_tir)
    if any(t.startswith(("T_Linear", "T_Conv"))
           for t in all_types) and node["kind"] in ("call", "leaf"):
        return "bounded_shift" if any(t.startswith("T_Conv") for t in all_types) else "contraction"
    if any(t.startswith(("T_LayerNorm", "T_BatchNorm", "T_GroupNorm", "T_RmsNorm", "T_Softmax")) for t in all_types):
        return "low_rank"
    if any(t.startswith(("T_GELU", "T_SiLU", "T_ReLU", "T_Sigmoid", "T_Hardswish", "T_Identity", "T_Dropout")) for t in all_types):
        return "identity"
    return "unclassified"


def carry_affine(update_source: str, carry_name: str) -> bool | None:
    """Is the carried local used affinely (deg <= 1, top-level +/* position)?

    Returns None when the update cannot be parsed in isolation.
    """

    try:
        tree = ast.parse(update_source.strip(), mode="exec")
    except SyntaxError:
        try:
            tree = ast.parse(update_source.strip(), mode="eval")
        except SyntaxError:
            return None
    occurrences = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == carry_name]
    if len(occurrences) != 1:
        return len(occurrences) == 0 or None
    # degree check: the carry must not be an argument of a nonlinear callable
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for argument in ast.walk(node):
                if isinstance(argument, ast.Name) and argument.id == carry_name:
                    return None  # inside a call: cannot certify affine statically
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Pow,)):
            for argument in ast.walk(node):
                if isinstance(argument, ast.Name) and argument.id == carry_name:
                    return False
    return True


def scan_certificates(pair: PairGraph) -> list[dict]:
    certificates = []
    SCALARISH = ("N32", "F32", "Bool", "()", "String")
    for loop in pair.paired.get("loops", []):
        carried_types = loop.get("carried_types") or {}
        carried = [
            local for local, ty in carried_types.items()
            if ty and ty.replace("Option[", "").startswith("T_") and "T_Any" not in ty
        ] or []
        if not carried or loop.get("iterations_independent"):
            continue
        text = loop.get("text") or ""
        for carry in carried:
            name = carry[2:] if carry.startswith("l_") else carry
            updates = [
                line for line in text.splitlines()
                if re.match(rf"\s*{re.escape(name)}\s*(=|\+=|\*=)", line)
            ]
            verdicts = [carry_affine(u.split("=", 1)[-1] if "=" in u else u, name) for u in updates]
            if updates and all(v is True for v in verdicts):
                certificates.append({
                    "function": loop.get("function"),
                    "carry": name,
                    "kind": loop.get("kind"),
                    "verdict": "scan_lowerable (affine carry; associativity to be property-tested at splice)",
                })
            elif updates:
                certificates.append({
                    "function": loop.get("function"),
                    "carry": name,
                    "kind": loop.get("kind"),
                    "verdict": "carried_nonaffine_or_unknown",
                })
    return certificates


def analyze(sample_dir: Path) -> dict | None:
    if not (sample_dir / "callgraph.pygraph.json").exists():
        return None
    pair = PairGraph(sample_dir)
    attribute_nominals = {}
    for class_key, attributes in pair.manifest.get("class_attribute_types", {}).items():
        owner = class_key.split(":")[-1]
        for attribute, nominal in attributes.items():
            attribute_nominals[(owner, attribute)] = nominal.split(":")[-1]
    counts: Counter = Counter()
    segment = []
    segments = []
    RECOVERABLE = {"identity", "bijection", "low_rank", "bounded_shift", "alloc"}
    ordered = sorted(
        (n for n in pair.nodes.values() if n["kind"] in ("leaf", "call")),
        key=lambda n: ((n.get("py") or {}).get("file") or "", (n.get("py") or {}).get("line") or 0),
    )
    TENSORISH = ("T_Tensor", "T_Linear", "T_Conv", "T_LayerNorm", "T_BatchNorm",
                 "T_GroupNorm", "T_RmsNorm", "T_GELU", "T_SiLU", "T_ReLU",
                 "T_Softmax", "T_Dropout", "T_Identity")
    audit = []
    for node in ordered:
        tir = pair.merged_tir(node["id"])
        pred = pair.pred_tir(node["id"])
        cls = classify_node(node, tir, pred, attribute_nominals)
        if cls == "not_a_seam":
            continue
        if cls == "unclassified":
            # in-set call nodes pass through to their callee's own seams
            head = (node.get("text") or "").split("(")[0]
            if node["kind"] == "call" and ("self." in head or head.replace("_", "").isalnum()):
                counts["inset_call_passthrough"] += 1
                continue
            # Tensor-typed denominator: only seams that provably carry
            # tensors stay in the census; the rest is host plumbing.
            if not any(t.startswith(TENSORISH) for t in tir + pred):
                continue
            audit.append({
                "function": (node.get("function") or "").split(":")[-1][:40],
                "text": (node.get("text") or "")[:60],
            })
        counts[cls] += 1
        if cls in RECOVERABLE or cls == "contraction":
            segment.append(cls)
        else:
            if len(segment) >= 4:
                segments.append(len(segment))
            segment = []
    if len(segment) >= 4:
        segments.append(len(segment))
    scans = scan_certificates(pair)
    total = sum(counts.values())
    return {
        "sample": sample_dir.name,
        "audit_unclassified_tensor": audit[:10],
        "audit_count": len(audit),
        "seams": total,
        "classes": dict(counts),
        "locality_recoverable_fraction": round(
            sum(v for k, v in counts.items() if k in RECOVERABLE) / total, 3
        ) if total else None,
        "macro_segments_ge4": len(segments),
        "longest_segment": max(segments) if segments else 0,
        "scan_certificates": [s for s in scans if "scan_lowerable" in s["verdict"]],
        "carried_nonaffine": sum(1 for s in scans if "nonaffine" in s["verdict"]),
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--suites", nargs="*", default=["timm-dynamic2", "timm-dynamic", "timm", "transformers"])
    parser.add_argument("--audit-budget", type=int, default=None,
                        help="fail (exit 1) if any program's audit residual exceeds this")
    arguments = parser.parse_args()
    rows = []
    for suite in arguments.suites:
        suite_dir = SAMPLES / suite
        if not suite_dir.exists():
            continue
        for sample_dir in sorted(suite_dir.iterdir()):
            if sample_dir.is_dir():
                row = analyze(sample_dir)
                if row and row["seams"]:
                    rows.append(row)
    aggregate: Counter = Counter()
    scan_hits = []
    for row in rows:
        for k, v in row["classes"].items():
            aggregate[k] += v
        scan_hits += row["scan_certificates"]
    total = sum(aggregate.values())
    print(f"{len(rows)} programs, {total} classified seams")
    for cls, count in aggregate.most_common():
        print(f"  {cls:15s} {count:6d}  ({count/total:.1%})")
    recoverable = sum(v for k, v in aggregate.items() if k in ("identity", "bijection", "low_rank", "bounded_shift", "alloc"))
    print(f"locality-recoverable: {recoverable/total:.1%}; contraction {aggregate['contraction']/total:.1%}; unclassified {aggregate['unclassified']/total:.1%}")
    print(f"programs with macro segments (>=4 recoverable seams): {sum(1 for r in rows if r['macro_segments_ge4'])} / {len(rows)}; longest segment {max((r['longest_segment'] for r in rows), default=0)}")
    audit_total = sum(r.get("audit_count", 0) for r in rows)
    print(f"coverage contract: classified={total - aggregate['unclassified']} audit_residual={audit_total} (enumerated per program)")
    print(f"scan certificates found (tensor carries only): {len(scan_hits)}")
    for s in scan_hits[:6]:
        print("  scan:", s["function"], "carry:", s["carry"])
    out = SAMPLES / "dependency_census.json"
    out.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"wrote {out}")
    if arguments.audit_budget is not None:
        violators = [(r["sample"], r["audit_count"]) for r in rows if r.get("audit_count", 0) > arguments.audit_budget]
        if violators:
            print(f"AUDIT BUDGET EXCEEDED ({arguments.audit_budget}): {violators[:10]}")
            raise SystemExit(1)
        print(f"audit budget ok (<= {arguments.audit_budget} per program)")


if __name__ == "__main__":
    main()
