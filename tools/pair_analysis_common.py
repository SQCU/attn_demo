"""Shared loader for aligned-pair analyses, with call/leaf twin merging.

The emitter represents one call expression as up to two nodes: a ``call``
node holding argument edges and a ``leaf`` twin holding the result edge
and most TIR type attachments. Every analysis that walks dataflow or reads
types must see them as ONE node, or evidence lands on the twin the
detector is not reading (the round-2492088144 blocker). This loader:

* groups nodes by exact source span (file, line, col, end_line, end_col),
* elects a canonical id per group,
* unions TIR types and in/out adjacency onto the canonical id,
* rewrites all edges to canonical ids.

Analyses built on this see a single node per expression with complete
types and complete adjacency.

This module is also the pair-analysis authority for the pieces every
stage previously re-spelled locally: the artifact filename layout, the
sample-directory walk, the fragment TIR join, the plan-site grammar, and
the shared label/feature vocabulary (operator_label, node_surface,
feature_hash, cosine — moved in from the stage modules that first grew
them).
"""

from __future__ import annotations

from collections import defaultdict
from functools import cached_property
import hashlib
import json
import math
from pathlib import Path
import re


# --- Artifact layout -------------------------------------------------------

# The sidecar scheme published by the emit/pair/roster/bundle stages; one
# table instead of the ~10 files that spelled "{name}.pygraph.json" by hand.
ARTIFACT_FILENAMES = {
    "vi": "{name}.vi",
    "manifest": "{name}.manifest.json",
    "pygraph": "{name}.pygraph.json",
    "paired": "{name}.paired.json",
    "lowering": "{name}.lowering.json",
    "transform_roster": "{name}.transform_roster.json",
    "fusion_annotations": "{name}.fusion_annotations.json",
    "bundle": "{name}.bundle.tar.gz",
}


def artifact_path(directory, kind: str, name: str = "callgraph") -> Path:
    """Path of one pair artifact in ``directory``.

    ``kind`` is one of ``vi``/``manifest``/``pygraph``/``paired``/
    ``lowering``/``transform_roster``/``fusion_annotations``/``bundle``;
    an unknown kind raises KeyError. ``name`` defaults to the benchmark
    samples' basename; the encoder flow passes its own.
    """

    return Path(directory) / ARTIFACT_FILENAMES[kind].format(name=name)


def iter_sample_dirs(suites=None):
    """Yield ``(suite_name, sample_dir)`` for every sampled program.

    The root is sample_benchmark_callgraphs.OUT_ROOT — the ledger
    authority for what was actually drawn — so every analysis walks the
    same population instead of re-declaring the samples root. ``suites``
    optionally restricts to the given suite names.
    """

    # Bare sibling import (flat-deploy safe), kept inside the function so
    # stage modules that import pair_analysis_common at top level cannot
    # form an import cycle with the sampler.
    from sample_benchmark_callgraphs import OUT_ROOT

    for suite_dir in sorted(OUT_ROOT.iterdir()):
        if not suite_dir.is_dir():
            continue
        if suites is not None and suite_dir.name not in suites:
            continue
        for sample_dir in sorted(suite_dir.iterdir()):
            if sample_dir.is_dir():
                yield suite_dir.name, sample_dir


# --- Plan-site grammar -----------------------------------------------------

# The plan's owner/attr addressing contract: the ONE compiled
# "self.<attr>(" receiver regex (previously apply_precision_plan.SELF_ATTR
# plus three inline copies in infer_numeric_refinements and a string-sliced
# re-implementation in dependency_classifier).
SELF_ATTR = re.compile(r"self\.([A-Za-z_][A-Za-z_0-9]*)\(")


def site_owner(site: str) -> str:
    """Owner class simple name from a plan site ("pkg.mod:Class.method" -> "Class")."""

    # Resolved divergence: run_dynamic_round projected instance classes with
    # rsplit(".", 1)[0] (keeping nested-class prefixes); the live plan-filter
    # path uses split(".")[0], adopted here.
    return site.split(":")[-1].split(".")[0]


# --- Raw pair loading and the fragment TIR join ----------------------------

def load_pair_raw(sample_dir, name: str = "callgraph"):
    """Load ``(pygraph, paired)`` with raw node ids — no twin merging.

    For GVN-style analyses that need the emitter's original ids; anything
    reading types or dataflow evidence should construct PairGraph instead,
    which merges call/leaf twins. ``paired`` is ``{}`` when the sidecar is
    absent, matching PairGraph's own loading.
    """

    sample_dir = Path(sample_dir)
    pygraph = json.loads(artifact_path(sample_dir, "pygraph", name).read_text())
    paired_path = artifact_path(sample_dir, "paired", name)
    paired = json.loads(paired_path.read_text()) if paired_path.exists() else {}
    return pygraph, paired


def tir_by_node(paired, dedup: bool = True):
    """Join ``paired`` fragments into ``{node_id: [TIR types]}``.

    The one implementation of the fragments -> lines -> tir/py_nodes join
    that five analyses re-spelled ad hoc. Resolved divergence: the ad-hoc
    copies split between dedup-on-insert (index_kernel_fragments,
    annotate_transform_roster) and raw extend (the others, including
    PairGraph's pre-merge join); ``dedup`` parameterizes that, defaulting
    to the deduplicated view in insertion order (never sorted — the live
    refinement path reads insertion order).
    """

    joined: dict[int, list[str]] = defaultdict(list)
    for fragment in paired.get("fragments", []):
        for line in fragment.get("lines", {}).values():
            types = [e.get("ty") for e in line.get("tir", []) if e.get("ty")]
            for node_id in line.get("py_nodes", []):
                if dedup:
                    bucket = joined[node_id]
                    for ty in types:
                        if ty not in bucket:
                            bucket.append(ty)
                else:
                    joined[node_id].extend(types)
    return joined


# --- Manifest joins --------------------------------------------------------

def function_key_map(manifest) -> dict:
    """Exact ``{vine_path: python_key}`` table from the manifest.

    The emit stage publishes the vine<->python correspondence exactly in
    ``manifest["functions"]`` records ``{key, vine}``; joins go through
    this table instead of string surgery. Vine paths here are the bare
    "m_module::f_name" form; fragment function paths carry a leading
    "#<name>" segment, which callers strip (``path.split("::", 1)[1]``)
    before lookup.
    """

    return {
        record["vine"]: record["key"]
        for record in manifest.get("functions", [])
        if record.get("vine") and record.get("key")
    }


# --- Shared analysis vocabulary (moved in from stage modules) ---------------
# operator_label (and the token tables it gates) copied from
# graph_congruence; node_surface, feature_hash, cosine copied from
# index_kernel_fragments. The stage modules import these from here so the
# label vocabulary cannot drift per stage.

CALL_TOKEN = re.compile(r"^(torch\.[A-Za-z_.]+|F\.[A-Za-z_]+|math\.[A-Za-z_]+|nn\.[A-Za-z_.]+)")
METHOD_TOKEN = re.compile(r"\.([A-Za-z_][A-Za-z_0-9]*)\($")
OPERATORS = (
    (" @ ", "op:matmul"), (" ** ", "op:pow"), (" // ", "op:floordiv"),
    (" + ", "op:add"), (" - ", "op:sub"), (" * ", "op:mul"), (" / ", "op:div"),
    (" == ", "op:eq"), (" != ", "op:ne"), (" < ", "op:lt"), (" > ", "op:gt"),
    (" & ", "op:and"), (" | ", "op:or"), (" % ", "op:mod"),
)


def operator_label(node) -> str:
    """Semantic operation token for one node; identifier-blind."""

    text = (node.get("text") or "").strip()
    if "_kernel[" in text:
        return "triton_launch"
    if ".apply(" in text:
        return "autograd_apply"
    match = CALL_TOKEN.match(text)
    if match:
        return match.group(1)
    head = text.split("(")[0]
    match = METHOD_TOKEN.search(head + "(")
    if match:
        return f"method:{match.group(1)}"
    for token, name in OPERATORS:
        if token in text:
            return name
    if text and text[0].isdigit():
        return "literal"
    if "[" in text and text.endswith("]"):
        return "subscript"
    if "." in text and "(" not in text:
        return "attribute"
    return f"kind:{node['kind']}"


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


VECTOR_DIM = 256


def feature_hash(features: list[str], dim: int = VECTOR_DIM) -> list[float]:
    vector = [0.0] * dim
    for feature in features:
        digest = int(hashlib.md5(feature.encode()).hexdigest()[:8], 16)
        vector[digest % dim] += (1.0 if (digest >> 31) & 1 == 0 else -1.0)
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [round(v / norm, 5) for v in vector]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# --- The merged-pair loader ------------------------------------------------

class PairGraph:
    def __init__(self, sample_dir: Path, name: str = "callgraph") -> None:
        self.sample_dir = Path(sample_dir)
        pygraph = json.loads(artifact_path(self.sample_dir, "pygraph", name).read_text())
        paired_path = artifact_path(self.sample_dir, "paired", name)
        paired = json.loads(paired_path.read_text()) if paired_path.exists() else {}
        manifest_path = artifact_path(self.sample_dir, "manifest", name)
        self.manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        self.paired = paired

        # Raw (un-deduplicated) join; twin merging below dedups per group.
        raw_tir = tir_by_node(paired, dedup=False)

        # Twin groups by exact source span.
        by_span: dict[tuple, list[dict]] = defaultdict(list)
        for node in pygraph["nodes"]:
            py = node.get("py") or {}
            span = (py.get("file"), py.get("line"), py.get("col"), py.get("end_line"), py.get("end_col"))
            by_span[span].append(node)
        self.canonical: dict[int, int] = {}
        self.nodes: dict[int, dict] = {}
        self.tir: dict[int, list[str]] = {}
        for span, group in by_span.items():
            if span[0] is None:
                for node in group:
                    self.canonical[node["id"]] = node["id"]
                    self.nodes[node["id"]] = node
                    self.tir[node["id"]] = list(dict.fromkeys(raw_tir.get(node["id"], [])))
                continue
            # Prefer the leaf twin as canonical (it carries result edges);
            # fall back to the first node.
            leader = next((n for n in group if n["kind"] == "leaf"), group[0])
            merged_types: list[str] = []
            for node in group:
                for ty in raw_tir.get(node["id"], []):
                    if ty not in merged_types:
                        merged_types.append(ty)
            for node in group:
                self.canonical[node["id"]] = leader["id"]
            self.nodes[leader["id"]] = leader
            self.tir[leader["id"]] = merged_types

        self.succs: dict[int, list[int]] = defaultdict(list)
        self.preds: dict[int, list[int]] = defaultdict(list)
        for edge in pygraph["dataflow_edges"]:
            source = self.canonical.get(edge["from"], edge["from"])
            target = self.canonical.get(edge["to"], edge["to"])
            if source == target:
                continue
            if target not in self.succs[source]:
                self.succs[source].append(target)
            if source not in self.preds[target]:
                self.preds[target].append(source)
        # Branch-join (phi) dataflow completion: the emitter's last-def
        # tracking is linear over source order, so a name defined in an
        # if-branch loses ALL its consumers to the else-branch's
        # redefinition — the join point has no phi. Approximation: a def
        # with no outgoing edges for its name inherits the LATER-line
        # consumers of the other defs of that name in the same function.
        # Safe direction: extra pseudo-paths make absorption walks MORE
        # conservative (all-paths-must-absorb), never falsely certify.
        # (600 of 624 bf16_unknown rungs traced to this missing edge class.)
        defs_by_name: dict[tuple, list] = defaultdict(list)
        for edge in pygraph["dataflow_edges"]:
            source = self.canonical.get(edge["from"], edge["from"])
            if source in self.nodes:
                fn = self.nodes[source].get("function")
                defs_by_name[(fn, edge["value"])].append(source)
        assign_names: dict[tuple, list] = defaultdict(list)
        for node_id, node in self.nodes.items():
            if node["kind"] != "assign":
                continue
            text = node.get("text") or ""
            name = text.split("=")[0].strip()
            if name.isidentifier():
                assign_names[(node.get("function"), name)].append(node_id)
        for key, assigns in assign_names.items():
            defs_with_edges = set(defs_by_name.get(key, ()))
            dead = [a for a in assigns if a not in defs_with_edges and not self.succs.get(a)]
            if not dead:
                continue
            live_consumers = []
            for live in defs_with_edges:
                for consumer in self.succs.get(live, ()):
                    line = (self.nodes.get(consumer, {}).get("py") or {}).get("line") or 0
                    live_consumers.append((line, consumer))
            for dead_def in dead:
                dead_line = (self.nodes[dead_def].get("py") or {}).get("line") or 0
                for line, consumer in live_consumers:
                    if line > dead_line and consumer not in self.succs[dead_def]:
                        self.succs[dead_def].append(consumer)
                        self.preds[consumer].append(dead_def)

        # Expression-containment dataflow completion: name-based edges
        # cannot see consumption INSIDE an expression — chained calls
        # (self.fc(x).sigmoid()), nested calls (self.drop(self.fc(x))),
        # returned expressions — because the value never binds a name.
        # The unnamed consumer is the SMALLEST node whose source span
        # strictly contains the producer's span in the same function.
        # 624 bf16_unknown rungs (the corpus's largest certification
        # loss) traced to exactly this missing edge class.
        by_scope: dict[tuple, list] = defaultdict(list)
        for node_id, node in self.nodes.items():
            py = node.get("py") or {}
            if py.get("file") is None or py.get("line") is None:
                continue
            start = (py["line"], py.get("col") or 0)
            end = (py.get("end_line") or py["line"], py.get("end_col") or 0)
            by_scope[(py["file"], node.get("function"))].append((start, end, node_id))
        for spans in by_scope.values():
            for start, end, node_id in spans:
                if self.nodes[node_id]["kind"] not in ("call", "leaf"):
                    continue  # only VALUES need an unnamed-consumer edge
                container, container_size = None, None
                for other_start, other_end, other_id in spans:
                    if other_id == node_id:
                        continue
                    if self.nodes[other_id]["kind"] in ("if", "for", "while", "with", "try", "function"):
                        continue  # block constructs contain their bodies; that is scope, not consumption
                    if other_start <= start and end <= other_end and (other_start, other_end) != (start, end):
                        size = (other_end[0] - other_start[0], other_end[1] - other_start[1])
                        if container is None or size < container_size:
                            container, container_size = other_id, size
                if container is not None and container not in self.succs[node_id]:
                    self.succs[node_id].append(container)
                    self.preds[container].append(node_id)
        self.raw = pygraph

    @cached_property
    def attribute_nominals(self) -> dict[tuple[str, str], str]:
        """(owner, attr) -> nominal class from manifest class_attribute_types.

        The type evidence for method-call receivers ("self.fc1(x)")
        without relying on TIR attachment to any particular twin; built
        once on first access from self.manifest.
        """

        nominals: dict[tuple[str, str], str] = {}
        for class_key, attributes in self.manifest.get("class_attribute_types", {}).items():
            owner = class_key.split(":")[-1]
            for attribute, nominal in attributes.items():
                nominals[(owner, attribute)] = nominal.split(":")[-1]
        return nominals

    def merged_tir(self, node_id: int) -> list[str]:
        return self.tir.get(self.canonical.get(node_id, node_id), [])

    def pred_tir(self, node_id: int) -> list[str]:
        canonical = self.canonical.get(node_id, node_id)
        return [t for p in self.preds.get(canonical, ()) for t in self.tir.get(p, ())]
