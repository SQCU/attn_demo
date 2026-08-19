"""Index kernel fragments of the aligned program pair for retrieval-composition.

The TVSS relation (see ``docs/aligned-program-pair.md``) is used here as a
*matching* relation over a database of program fragments, not a proof
obligation: fragments whose signatures unify are composition candidates,
validated a posteriori (counted-prefix parity, benchmark, A/B) rather than
proven equivalent up front.

A **fragment** is a contiguous window of leaf calls inside one function
body (sliding windows over the function's leaf sequence, plus every
paired-loop body as a window).  Each fragment record carries:

* ``leaf_sequence`` — the ordered arity-normalized leaf names;
* ``tir_signature`` — Vine TIR types along the window (the type-system
  channel that makes the net wider than syntax matching);
* ``surfaces`` — boundary classes present (triton_launch, autograd, ...);
* ``defects`` — roster annotation classes intersecting the window (a
  fragment's discipline profile constrains what it can compose with);
* ``cut`` — dataflow edges crossing the window boundary: the *glue
  estimate* (the ``j`` in "j lines of glue for k fragments");
* ``perf_us`` — measured timing where the capture harness has it (sparse).

Two index forms are emitted:

1. exact lookup tables keyed by leaf-sequence hash and TIR-signature hash
   (composition by table hit);
2. a hashed bag-of-features vector (default 256-dim, L2-normalized) per
   fragment for cosine retrieval (composition by similarity).

Queries: ``--similar FRAGMENT_ID`` prints nearest fragments;
``--compose FUNCTION_SUBSTRING`` scans a function's windows and prints
candidate replacements from other functions with match grade, glue cost,
and perf when known.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from vine_bundle import load  # noqa: E402


def node_surface(text: str) -> str:
    """Boundary class of one leaf node from its source-expression text."""

    if "_kernel[" in text:
        return "triton_launch"
    if ".apply(" in text or text.endswith(".apply"):
        return "autograd_function"
    if "cute" in text.split(".")[0:1] or text.startswith("cute."):
        return "cute_compiled"
    if text.startswith("torch.ops."):
        return "aten_op"
    if "CUDAGraph" in text:
        return "cuda_graph"
    if text.startswith("torch."):
        return "torch_functional"
    if "_native" in text:
        return "native_module_method"
    return "python_plumbing"

DEFAULT_BUNDLE = (
    PROJECT_ROOT
    / "figures" / "vine_lowering" / "encoder_callgraph"
    / "encoder_callgraph_flow.bundle.tar.gz"
)
WINDOW_SIZES = (2, 3, 4, 6)
VECTOR_DIM = 256


def leaf_name(node) -> str:
    text = (node.get("text") or "").strip().split("(")[0]
    return text[:48]


def feature_hash(features: list[str], dim: int = VECTOR_DIM) -> list[float]:
    vector = [0.0] * dim
    for feature in features:
        digest = int(hashlib.md5(feature.encode()).hexdigest()[:8], 16)
        vector[digest % dim] += (1.0 if (digest >> 31) & 1 == 0 else -1.0)
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [round(v / norm, 5) for v in vector]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def build_index(bundle_path: Path) -> dict:
    bundle = load(bundle_path)
    pygraph = bundle.pygraph
    roster = bundle.roster
    paired = bundle.paired
    nodes = {n["id"]: n for n in pygraph["nodes"]}

    # TIR types per node (same join as the roster).
    tir_by_node: dict[int, list[str]] = defaultdict(list)
    for fragment in paired.get("fragments", []):
        for line in fragment.get("lines", {}).values():
            tys = [e.get("ty") for e in line.get("tir", []) if e.get("ty")]
            for node_id in line.get("py_nodes", []):
                for ty in tys:
                    if ty not in tir_by_node[node_id]:
                        tir_by_node[node_id].append(ty)

    # Defect classes per node id.
    defects_by_node: dict[int, set[str]] = defaultdict(set)
    for annotation in roster.get("annotations", []):
        for node_id in annotation.get("evidence_path", []):
            defects_by_node[node_id].add(annotation["defect"])

    # Dataflow degree maps for boundary cuts.
    out_edges = defaultdict(list)
    in_edges = defaultdict(list)
    for edge in pygraph["dataflow_edges"]:
        out_edges[edge["from"]].append(edge["to"])
        in_edges[edge["to"]].append(edge["from"])

    # Perf: function-level medians from the capture harness, if present.
    perf: dict[str, float] = {}
    capture_path = bundle_path.parent / "launch_capture_ws1_6s.json"
    if capture_path.exists():
        capture = json.loads(capture_path.read_text())
        for target, record in capture.get("targets", {}).items():
            perf[target.replace("src.", "").split(":")[-1]] = record["median_us"]

    # Leaf sequences per function, source-ordered.
    by_function: dict[str, list[dict]] = defaultdict(list)
    for node in pygraph["nodes"]:
        if node["kind"] == "leaf":
            by_function[node.get("function") or "?"].append(node)
    for sequence in by_function.values():
        sequence.sort(key=lambda n: (n["py"].get("line") or 0, n["py"].get("col") or 0))

    def window_record(function: str, window: list[dict], kind: str) -> dict:
        ids = {n["id"] for n in window}
        sequence = [leaf_name(n) for n in window]
        tir = [t for n in window for t in tir_by_node.get(n["id"], [])]
        surfaces = Counter(node_surface((n.get("text") or "")) for n in window)
        defect_classes = sorted({d for n in window for d in defects_by_node.get(n["id"], ())})
        cut_in = sum(1 for n in window for p in in_edges.get(n["id"], ()) if p not in ids)
        cut_out = sum(1 for n in window for c in out_edges.get(n["id"], ()) if c not in ids)
        features = (
            [f"leaf:{s}" for s in sequence]
            + [f"tir:{t}" for t in tir]
            + [f"defect:{d}" for d in defect_classes]
            + [f"surface:{s}" for s in surfaces]
        )
        lines = [n["py"].get("line") for n in window if n["py"].get("line")]
        short_function = function.split(":")[-1]
        return {
            "function": function,
            "kind": kind,
            "file": window[0]["py"].get("file"),
            "lines": [min(lines), max(lines)] if lines else None,
            "leaf_sequence": sequence,
            "sequence_key": hashlib.md5("|".join(sequence).encode()).hexdigest()[:12],
            "tir_signature": sorted(set(tir)),
            "tir_key": hashlib.md5("|".join(sorted(set(tir))).encode()).hexdigest()[:12],
            "surfaces": dict(surfaces),
            "defects": defect_classes,
            "cut": {"in": cut_in, "out": cut_out},
            "perf_us": perf.get(short_function),
            "perf_scope": "function" if short_function in perf else None,
            "vector": feature_hash(features),
        }

    fragments: list[dict] = []
    for function, sequence in by_function.items():
        interesting = [
            n for n in sequence
            if node_surface(n.get("text") or "") in (
                "triton_launch", "autograd_function", "cute_compiled",
                "aten_op", "torch_functional", "native_module_method",
            )
        ]
        for size in WINDOW_SIZES:
            for start in range(0, max(0, len(interesting) - size + 1)):
                fragments.append(window_record(function, interesting[start:start + size], f"window{size}"))
    for loop in paired.get("loops", []):
        node_ids = set()
        loop_node = loop.get("py_node")
        if loop_node is None:
            continue
        # loop body approximated by leaves in the same function within the loop's lines
        function = loop.get("function")
        members = [n for n in by_function.get(function, []) if n["py"].get("line") and loop.get("py", {}).get("line")]
        if members:
            fragments.append(window_record(function, members[:8], "loop_body"))

    by_sequence = defaultdict(list)
    by_tir = defaultdict(list)
    for index, fragment in enumerate(fragments):
        fragment["id"] = index
        by_sequence[fragment["sequence_key"]].append(index)
        by_tir[fragment["tir_key"]].append(index)

    return {
        "bundle": str(bundle_path),
        "fragments": fragments,
        "lookup": {
            "by_sequence": {k: v for k, v in by_sequence.items() if len(v) > 1},
            "by_tir": {k: v for k, v in by_tir.items() if len(v) > 1},
        },
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--similar", type=int, default=None)
    parser.add_argument("--compose", default=None)
    parser.add_argument("--top", type=int, default=6)
    arguments = parser.parse_args()
    out = arguments.out or arguments.bundle.parent / "fragment_index.json"
    if out.exists() and (arguments.similar is not None or arguments.compose):
        index = json.loads(out.read_text())
    else:
        index = build_index(arguments.bundle)
        out.write_text(json.dumps(index) + "\n")
        cross = sum(
            1 for ids in index["lookup"]["by_sequence"].values()
            if len({index["fragments"][i]["function"] for i in ids}) > 1
        )
        print(
            f"indexed {len(index['fragments'])} fragments; "
            f"{len(index['lookup']['by_sequence'])} repeated leaf-sequences "
            f"({cross} across distinct functions); "
            f"{len(index['lookup']['by_tir'])} repeated TIR signatures; wrote {out}"
        )

    fragments = index["fragments"]
    if arguments.similar is not None:
        anchor = fragments[arguments.similar]
        scored = sorted(
            (f for f in fragments if f["id"] != anchor["id"] and f["function"] != anchor["function"]),
            key=lambda f: -cosine(anchor["vector"], f["vector"]),
        )[: arguments.top]
        print(f"anchor {anchor['id']}: {anchor['function']} {anchor['leaf_sequence']}")
        for fragment in scored:
            print(
                f"  {cosine(anchor['vector'], fragment['vector']):.3f}  #{fragment['id']} "
                f"{fragment['function'].split(':')[-1]} {fragment['leaf_sequence']} "
                f"cut={fragment['cut']} perf={fragment['perf_us']}"
            )
    if arguments.compose:
        targets = [f for f in fragments if arguments.compose in f["function"]]
        print(f"{len(targets)} windows in functions matching '{arguments.compose}'")
        for target in targets[: arguments.top]:
            exact = [
                fragments[i] for i in index["lookup"]["by_sequence"].get(target["sequence_key"], [])
                if fragments[i]["function"] != target["function"]
            ]
            near = sorted(
                (f for f in fragments if f["function"] != target["function"]),
                key=lambda f: -cosine(target["vector"], f["vector"]),
            )[:2]
            print(f"window #{target['id']} {target['leaf_sequence']} cut={target['cut']}")
            for candidate in exact[:2]:
                print(f"  exact: #{candidate['id']} {candidate['function'].split(':')[-1]} perf={candidate['perf_us']} glue~{candidate['cut']['in']+candidate['cut']['out']}")
            for candidate in near:
                print(f"  near {cosine(target['vector'], candidate['vector']):.3f}: #{candidate['id']} {candidate['function'].split(':')[-1]} defects={candidate['defects']}")


if __name__ == "__main__":
    main()
