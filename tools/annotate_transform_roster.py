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
import json
from pathlib import Path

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

SHAPE_ORIGINS = (
    "k_getattr_shape", "k_m_stride", "k_m_numel", "k_len", "k_m_dim",
    "k_m_bit_length", "k_getattr_input_shape", "k_getattr_source_shape",
    "k_getattr_hidden_shape", "k_getattr_weight_shape",
)
HOST_SYNC = ("k_m_item", "k_m_tolist")
SCALAR_PLUMBING = (
    "k_op_getitem", "k_op_add", "k_op_sub", "k_op_mult", "k_op_floordiv",
    "k_op_div", "k_op_rshift", "k_op_lshift", "k_int", "k_min", "k_max",
    "k_triton_cdiv", "k_triton_next_power_of_2", "k_op_unpack", "k_tuple",
)
ALLOCATORS = (
    "k_torch_empty", "k_torch_zeros", "k_torch_ones", "k_torch_full",
    "k_torch_arange", "k_torch_empty_strided", "k_torch_eye",
    "k_m_new_empty", "k_m_new_zeros",
)
MUTATORS = (
    "k_m_copy_", "k_m_fill_", "k_m_zero_", "k_m_index_copy_",
    "k_m_index_fill_", "k_m_sub_", "k_m_detach_", "k_op_setitem",
    "k_m_mark_dirty",
)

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
    pygraph = json.loads((arguments.dir / f"{arguments.name}.pygraph.json").read_text())
    paired = json.loads((arguments.dir / f"{arguments.name}.paired.json").read_text())

    nodes = {node["id"]: node for node in pygraph["nodes"]}
    forward = defaultdict(list)  # producer -> [(consumer, value)]
    for edge in pygraph["dataflow_edges"]:
        forward[edge["from"]].append((edge["to"], edge.get("value")))

    types_by_function_local: dict[tuple[str, str], str] = {}
    for record in paired.get("local_fanout", []):
        types_by_function_local[(record["function"], record["local"])] = record["ty"]

    # Vine TIR types per Python node: fragments key vine lines back to the
    # pygraph node ids they lowered from, with the distilled TIR let-types.
    tir_types_by_node: dict[int, list[str]] = defaultdict(list)
    for fragment in paired.get("fragments", []):
        for line in fragment.get("lines", {}).values():
            tys = [entry.get("ty") for entry in line.get("tir", []) if entry.get("ty")]
            for node_id in line.get("py_nodes", []):
                for ty in tys:
                    if ty not in tir_types_by_node[node_id]:
                        tir_types_by_node[node_id].append(ty)

    def vine_evidence(path_ids) -> dict:
        evidence = {}
        for node_id in path_ids:
            tys = tir_types_by_node.get(node_id)
            if tys:
                evidence[str(node_id)] = tys[:6]
        return evidence

    def node_label(node) -> str:
        text = node.get("text") or ""
        return text.split("\n")[0][:100]

    def site(node) -> str:
        py = node.get("py") or {}
        return f"{py.get('file', '?')}:{py.get('line', '?')}"

    def vine_types_on_path(path_ids, values) -> dict:
        found = {}
        for node_id, value in zip(path_ids, values):
            node = nodes.get(node_id)
            if node is None or not value:
                continue
            for (function, local), ty in types_by_function_local.items():
                if local == value and node.get("function", "") in function.replace("::", ".").replace("m_", "").replace("f_", ""):
                    found[value] = ty
        return found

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
    out = arguments.dir / f"{arguments.name}.transform_roster.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"leaf surfaces: {surface_summary}")
    print(f"roster counts: {dict(sorted(by_defect.items()))}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
