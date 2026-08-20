"""Queue graph-transform candidates from Vine-lowered type/structure data.

Two passes over the emitter's artifacts (``*.pygraph.json`` + ``*.paired.json``
from ``tools/emit_encoder_callgraph_vine.py`` / ``tools/pair_vine_pygraph.py``):

1. **Boundary classification** (the transitive-wrapping map): every pygraph
   leaf is classified by the native surface it ultimately wraps — Triton
   launch, autograd.Function apply, cute-compiled callable, CUDA graph,
   aten op, torch functional, or pure-Python plumbing.  The emitter already
   flattened ``py_wraps(dependency_wraps(native))`` chains into these leaf
   names, so the classification is a total function of the leaf vocabulary,
   not a best-effort unwrap at runtime.

2. **Discipline-defect detection** (the transform roster): typed structural
   patterns whose instances each carry a list of candidate graph transforms.
   The classes are the ones a compiled-training/export campaign surfaced
   dynamically, restated as static graph+type queries so the next program
   pays the discovery cost once, here:

   * ``scalar_structure_leak`` — a tensor-shape-derived Python scalar flows
     into a structural consumer (Triton grid/operand, allocation size,
     ``repeat_interleave``): data-structure-implicitly-as-control-flow.
   * ``capacity_count_conflation`` — the consumer equates a capacity with a
     logical count (``repeat_interleave(output_size=...)``, host capacity
     guards).
   * ``inplace_mutation_on_borrowed`` — in-place mutation of a borrowed
     container field (workspace arenas): the alias class that functionalized
     export refuses and version counters trip over.
   * ``host_sync_in_network`` — ``.item()``/``.tolist()`` inside network
     code: a device->host join that serializes and breaks capture.
   * ``cpp_keyword_kernel_param`` — Triton launch keyword arguments that are
     C++ reserved words (AOTInductor emits parameter names as C++
     identifiers).

Each annotation cites the Python site, the pygraph node ids of the evidence
path, and Vine-side types for any locals the paired graph knows
(``local_fanout``/``carried_types``), then names its candidate transforms.
Annotations are claims queued for rewrites, not rewrites.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict, deque
from pathlib import Path

from direct_style import write_json_atomic
from pair_analysis_common import PairGraph, artifact_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = PROJECT_ROOT / "figures" / "vine_lowering" / "encoder_callgraph"

CPP_KEYWORDS = {
    "public", "private", "protected", "register", "template", "typename",
    "new", "delete", "class", "operator", "this", "virtual", "friend",
    "union", "export", "mutable", "typedef", "signed", "unsigned", "auto",
    "extern", "inline", "short", "long", "char", "bool", "switch", "case",
    "default", "do", "goto", "enum", "struct", "static", "const",
    "volatile", "int", "float", "double", "void", "namespace", "using",
    "throw", "try", "catch",
}

TRANSFORMS = {
    "scalar_structure_leak": [
        "bind operands to capacity carriers (slab-extent inputs; scalar becomes a constant per capacity epoch)",
        "move the bound into the kernel as a device-count load (counted-prefix mask)",
        "constexpr-specialize on the arena capacity, not the observed extent",
    ],
    "capacity_count_conflation": [
        "counted_document_ids-style rewrite: searchsorted over device offsets, dead tail clamped",
        "in-kernel clamp by the smaller arena capacity; delete the host guard",
    ],
    "inplace_mutation_on_borrowed": [
        "functional twin under torch.compiler.is_compiling (fresh masked output)",
        "de-aliased slab inputs: pass each storage once, rebuild views in-graph (export/AOTI)",
        "clone at the publication boundary if the value is also an output",
    ],
    "host_sync_in_network": [
        "carry the count as a device tensor (counted terminal); sync only at the program boundary",
        "restructure the retry loop around a device predicate (capacity-growth replay)",
    ],
    "cpp_keyword_kernel_param": [
        "rename the Triton parameter (AOTInductor emits parameter names as C++ identifiers)",
    ],
}


def leaf_surface(name: str) -> str:
    """Classify one pygraph leaf by the native surface it wraps."""

    base = name.split("/")[0]
    if base.startswith("k_launch_"):
        return "triton_launch"
    if base.endswith("_apply") and base.startswith("k__"):
        return "autograd_function"
    if base.startswith("k_cute_"):
        return "cute_compiled"
    if base in ("k_compiled",):
        return "compiled_callable"
    if base in ("k_torch_cuda_CUDAGraph", "k_setattr_graph"):
        return "cuda_graph"
    if base.startswith("k_torch_ops_"):
        return "aten_op"
    if base.startswith("k_m__native") or "native" in base:
        return "native_module_method"
    if base.startswith("k_torch_") or base.startswith(("k_m_", "k_op_")):
        return "torch_functional" if base.startswith("k_torch_") else "python_plumbing"
    return "python_plumbing"


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--name", default="encoder_callgraph_flow")
    parser.add_argument("--max-hops", type=int, default=4)
    arguments = parser.parse_args()
    # One PairGraph load: type evidence (vine_evidence) reads the twin-
    # MERGED TIR map, so types attached to a call/leaf twin are never
    # missed, while the detection passes and evidence_path ids stay on the
    # RAW pygraph — roster node ids join downstream (fragment index,
    # fusion atomics) against raw pygraph ids.
    pair = PairGraph(arguments.dir, arguments.name)
    pygraph = pair.raw

    nodes = {node["id"]: node for node in pygraph["nodes"]}
    forward = defaultdict(list)  # producer -> [(consumer, value)]
    for edge in pygraph["dataflow_edges"]:
        forward[edge["from"]].append((edge["to"], edge.get("value")))

    def vine_evidence(path_ids) -> dict:
        evidence = {}
        for node_id in path_ids:
            # Twin-MERGED TIR evidence (deliberate adoption, same correction
            # class as the round-2492088144 blocker): types attached to either
            # call/leaf twin now appear in vine_tir; roster evidence hashes in
            # bundles change accordingly. Defect detection is unaffected.
            tys = pair.merged_tir(node_id)
            if tys:
                evidence[str(node_id)] = tys[:6]
        return evidence

    def node_label(node) -> str:
        text = node.get("text") or ""
        return text.split("\n")[0][:100]

    def site(node) -> str:
        py = node.get("py") or {}
        return f"{py.get('file', '?')}:{py.get('line', '?')}"

    annotations = []

    # -- pass 1: boundary classification ---------------------------------
    surfaces = defaultdict(list)
    for name in pygraph.get("leaves", []):
        surfaces[leaf_surface(name)].append(name)
    surface_summary = {kind: len(names) for kind, names in sorted(surfaces.items())}

    # -- pass 2: scalar_structure_leak / capacity_count_conflation --------
    # Leaf nodes carry source-expression text, so origins and consumers are
    # source-level patterns; the dataflow BFS supplies the connecting path.
    import re

    shape_origin = re.compile(r"\.shape\b|\.stride\(|\.numel\(\)|\blen\(|\.dim\(\)")
    launch_site = re.compile(r"_kernel\[")
    allocation = re.compile(r"torch\.(empty|zeros|ones|full|arange|empty_strided|eye)\(|new_(empty|zeros)\(")
    mutator = re.compile(r"\.(copy_|fill_|zero_|index_copy_|index_fill_|sub_|detach_|add_|mul_|scatter_|mark_dirty)\(")
    host_sync = re.compile(r"\.(item|tolist)\(\)")

    origin_nodes = []
    consumer_kind = {}
    for node in pygraph["nodes"]:
        text = node.get("text") or ""
        if node["kind"] == "leaf" and shape_origin.search(text):
            origin_nodes.append(node["id"])
        if launch_site.search(text):
            consumer_kind[node["id"]] = "triton_launch"
        elif "repeat_interleave" in text:
            consumer_kind[node["id"]] = "repeat_interleave"
        elif node["kind"] == "leaf" and allocation.search(text):
            consumer_kind[node["id"]] = "allocation"

    seen_sites = set()
    for origin in origin_nodes:
        queue = deque([(origin, [origin])])
        visited = {origin}
        while queue:
            current, path = queue.popleft()
            if len(path) > arguments.max_hops + 1:
                continue
            for consumer, _value in forward.get(current, ()):
                if consumer in visited:
                    continue
                visited.add(consumer)
                node = nodes.get(consumer)
                if node is None:
                    continue
                kind = consumer_kind.get(consumer)
                if kind is not None:
                    key = (site(node), kind)
                    if key not in seen_sites:
                        seen_sites.add(key)
                        text = node.get("text") or ""
                        defect = (
                            "capacity_count_conflation"
                            if kind == "repeat_interleave" and "output_size" in text
                            else "scalar_structure_leak"
                        )
                        annotations.append({
                            "defect": defect,
                            "consumer": kind,
                            "confidence": "path",
                            "function": node.get("function"),
                            "py": site(node),
                            "statement": node_label(node),
                            "origin": node_label(nodes[origin]),
                            "origin_py": site(nodes[origin]),
                            "evidence_path": path + [consumer],
                            "vine_tir": vine_evidence(path + [consumer]),
                            "transforms": TRANSFORMS[defect],
                        })
                else:
                    queue.append((consumer, path + [consumer]))

    # -- pass 2b: derived launch grids and narrowing slices ---------------
    # High-recall syntactic forms of the same defect: a Triton launch whose
    # grid expression is not a literal, and a leading-axis slice by a
    # scalar capacity/count local.  BFS-proven paths carry
    # confidence="path"; these carry confidence="pattern".
    derived_grid = re.compile(r"_kernel\[([^]]*)\]")
    narrowing_slice = re.compile(r"\[:\s*[A-Za-z_][A-Za-z_0-9.]*\s*[\],]")
    for node in pygraph["nodes"]:
        text = node.get("text") or ""
        match = derived_grid.search(text)
        if match and re.search(r"[A-Za-z_]", match.group(1)):
            key = (site(node), "triton_launch")
            if key not in seen_sites:
                seen_sites.add(key)
                annotations.append({
                    "defect": "scalar_structure_leak",
                    "consumer": "derived_grid",
                    "confidence": "pattern",
                    "function": node.get("function"),
                    "py": site(node),
                    "statement": node_label(node),
                    "evidence_path": [node["id"]],
                    "vine_tir": vine_evidence([node["id"]]),
                    "transforms": TRANSFORMS["scalar_structure_leak"],
                })
        if narrowing_slice.search(text):
            key = (site(node), "narrowing_slice")
            if key not in seen_sites:
                seen_sites.add(key)
                annotations.append({
                    "defect": "scalar_structure_leak",
                    "consumer": "narrowing_slice",
                    "confidence": "pattern",
                    "function": node.get("function"),
                    "py": site(node),
                    "statement": node_label(node),
                    "evidence_path": [node["id"]],
                    "vine_tir": vine_evidence([node["id"]]),
                    "transforms": TRANSFORMS["scalar_structure_leak"],
                })

    # -- pass 3: in-place mutation on borrowed containers -----------------
    for node in pygraph["nodes"]:
        text = node.get("text") or ""
        if node["kind"] != "leaf" or not mutator.search(text):
            continue
        key = (site(node), "mutation")
        if key in seen_sites:
            continue
        seen_sites.add(key)
        annotations.append({
            "defect": "inplace_mutation_on_borrowed",
            "consumer": mutator.search(text).group(1),
            "function": node.get("function"),
            "py": site(node),
            "statement": node_label(node),
            "evidence_path": [node["id"]],
            "vine_tir": vine_evidence([node["id"]]),
            "transforms": TRANSFORMS["inplace_mutation_on_borrowed"],
        })

    # -- pass 4: host syncs ----------------------------------------------
    for node in pygraph["nodes"]:
        text = node.get("text") or ""
        if node["kind"] != "leaf" or not host_sync.search(text):
            continue
        key = (site(node), "host_sync")
        if key in seen_sites:
            continue
        seen_sites.add(key)
        annotations.append({
            "defect": "host_sync_in_network",
            "consumer": host_sync.search(text).group(1),
            "function": node.get("function"),
            "py": site(node),
            "statement": node_label(node),
            "evidence_path": [node["id"]],
            "vine_tir": vine_evidence([node["id"]]),
            "transforms": TRANSFORMS["host_sync_in_network"],
        })

    # -- pass 5: C++ keyword kernel parameters ----------------------------
    keyword_argument = re.compile(r"[,(]\s*(" + "|".join(sorted(CPP_KEYWORDS)) + r")\s*[,=)]")
    for node in pygraph["nodes"]:
        text = node.get("text") or ""
        if not launch_site.search(text):
            continue
        match = keyword_argument.search(text)
        if not match:
            continue
        key = (site(node), f"cpp:{match.group(1)}")
        if key in seen_sites:
            continue
        seen_sites.add(key)
        annotations.append({
            "defect": "cpp_keyword_kernel_param",
            "consumer": match.group(1),
            "function": node.get("function"),
            "py": site(node),
            "statement": node_label(node),
            "evidence_path": [node["id"]],
            "vine_tir": vine_evidence([node["id"]]),
            "transforms": TRANSFORMS["cpp_keyword_kernel_param"],
        })

    by_defect = defaultdict(int)
    for annotation in annotations:
        by_defect[annotation["defect"]] += 1
    report = {
        "name": arguments.name,
        "leaf_surfaces": surface_summary,
        "counts": dict(sorted(by_defect.items())),
        "annotations": annotations,
    }
    out = artifact_path(arguments.dir, "transform_roster", arguments.name)
    write_json_atomic(out, report)
    print(f"leaf surfaces: {surface_summary}")
    print(f"roster counts: {dict(sorted(by_defect.items()))}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
