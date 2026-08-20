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
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path


class PairGraph:
    def __init__(self, sample_dir: Path, name: str = "callgraph") -> None:
        self.sample_dir = Path(sample_dir)
        pygraph = json.loads((self.sample_dir / f"{name}.pygraph.json").read_text())
        paired_path = self.sample_dir / f"{name}.paired.json"
        paired = json.loads(paired_path.read_text()) if paired_path.exists() else {}
        manifest_path = self.sample_dir / f"{name}.manifest.json"
        self.manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        self.paired = paired

        raw_tir: dict[int, list[str]] = defaultdict(list)
        for fragment in paired.get("fragments", []):
            for line in fragment.get("lines", {}).values():
                types = [e.get("ty") for e in line.get("tir", []) if e.get("ty")]
                for node_id in line.get("py_nodes", []):
                    raw_tir[node_id].extend(types)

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
        self.raw = pygraph

    def merged_tir(self, node_id: int) -> list[str]:
        return self.tir.get(self.canonical.get(node_id, node_id), [])

    def pred_tir(self, node_id: int) -> list[str]:
        canonical = self.canonical.get(node_id, node_id)
        return [t for p in self.preds.get(canonical, ()) for t in self.tir.get(p, ())]
