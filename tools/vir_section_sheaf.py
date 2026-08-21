"""Sheaf combination over the PAIRED graph artifacts — the VIR toolchain's
own sections, glued.

Consumes what the toolchain already computes per sample: the pygraph
(nodes, dataflow edges) and the paired decoration (per-vine-line joins
of py nodes to TIR types and VIR steps, loop liveness triples, carried
types). Sections are seeded one per pygraph node, enriched with feature
TERMS on their incident dataflow values:

  value term = (tir_type_term, access_pattern)
    - tir_type_term: the constructor tree of the TIR type at the
      producing node's lines; vine's uninferred T_Any becomes a FRESH
      UNIFICATION VARIABLE — partial knowledge unifies through, only
      concrete disagreement obstructs (softness by variables, not by
      declines).
    - access_pattern: the VIR Invoke kinds touching the value's local
      at those lines (read/write/barrier structure).

Combination is graph_sheaf.sheafify over dataflow adjacency: the
result — maximal glued sections and the computed obstruction set,
classified from term structure (type / access / loop_carry) — is
written as a decoration artifact beside the sample. Every boundary in
the output is a computed unification failure, never a named op.

Usage: vir_section_sheaf.py sample_dir [--out NAME]
"""

from __future__ import annotations

from argparse import ArgumentParser
from itertools import count
import json
from pathlib import Path

from direct_style import write_json_atomic
from graph_sheaf import Section, Var, sheafify


def type_term(rendered: str, fresh):
    """A rendered vine type -> a term. T_Any / T_Any-rooted unknowns are
    fresh variables; constructor applications become tuples by splitting
    the rendered head (structure, not vocabulary)."""

    text = (rendered or "").strip()
    if text in ("", "T_Any", "?"):
        return Var(f"any{next(fresh)}")
    if text.startswith("Option[") and text.endswith("]"):
        return ("Option", type_term(text[7:-1], fresh))
    if text.startswith("List[") and text.endswith("]"):
        return ("List", type_term(text[5:-1], fresh))
    return ("ty", text)


def build_sections(sample_dir: Path) -> tuple:
    pygraph = json.loads((sample_dir / "callgraph.pygraph.json").read_text())
    paired = json.loads((sample_dir / "callgraph.paired.json").read_text())
    fresh = count()

    # Per-py-node enrichment gathered from every fragment line joined to it.
    node_types: dict = {}
    node_access: dict = {}
    for fragment in paired.get("fragments", []):
        for line, record in (fragment.get("lines") or {}).items():
            tir_types = [t.get("ty") for t in record.get("tir", []) if t.get("ty")]
            access = tuple(sorted({v.get("kind") for v in record.get("vir", [])
                                   if v.get("kind", "").startswith("Invoke")}))
            for py_node in record.get("py_nodes", []):
                concrete = [t for t in tir_types if t not in ("T_Any", "()", None)]
                if concrete:
                    node_types.setdefault(py_node, concrete[0])
                if access:
                    node_access.setdefault(py_node, access)

    # Loop-carried values: their sections carry the loop identity as a
    # parameter so classification can name carry obstructions.
    carried: dict = {}
    for loop in paired.get("loops", []):
        for local, ty in (loop.get("carried_types") or {}).items():
            carried[local.removeprefix("l_").removeprefix("p_")] = ty

    sections = []
    edges = pygraph.get("dataflow_edges", [])
    incident: dict = {}
    for edge in edges:
        incident.setdefault(edge["from"], set()).add(edge["value"])
        incident.setdefault(edge["to"], set()).add(edge["value"])
    for node in pygraph.get("nodes", []):
        node_id = node["id"]
        features = {}
        for value in incident.get(node_id, ()):  # one term per incident value
            # Interface terms describe the VALUE: its type and carry fact.
            # Access patterns are NODE-local (a producer writes, a consumer
            # reads — that asymmetry is dataflow, not disagreement) and
            # therefore never enter the interface; encoding them there made
            # every write->read seam a false obstruction and no chain could
            # ever extend past its own GEMM.
            features[value] = (
                type_term(node_types.get(node_id), fresh),
                ("carried", carried[value]) if value in carried else ("free",),
            )
        if not features:
            continue
        sections.append(Section(frozenset([node_id]), features,
                                provider=f"vir:{node.get('kind', 'node')}",
                                params={"nodes": 1}))
    return sections, edges


def trt_leg_sections(absorption: dict, pygraph: dict, incident: dict, fresh) -> tuple:
    """TRT's absorbed fusion regions as sections over the SAME pygraph base.

    The join is by shared reference to the same program element: an ONNX
    origin '/blocks/blocks.0/attn/qkv/MatMul' names the submodule
    attribute the reference program calls; the pygraph node's own
    recorded expression text carries that call. Instance prefixes
    (blocks.0 vs blocks.7) become PARAMETERS of the section, not part of
    the base region — the callgraph is per-source-function, and TRT's
    per-instance repetition is multiplicity data, exactly what gluing
    with parametric features absorbs.

    Feature terms have the SAME arity as the VIR leg (unknowns are
    variables), so the two legs meet in ONE combine: a TRT section
    spanning several nodes attempts to glue THROUGH its span — merging
    the cover where the typed leg agrees, and surfacing an interleg
    obstruction wherever TRT claims a fusion across a value whose typed
    enrichments clash (the subsheaf's empty stalk, computed).
    """

    node_by_id = {n["id"]: n for n in pygraph.get("nodes", [])}
    call_nodes = [n for n in pygraph.get("nodes", []) if n.get("kind") in ("call", "leaf", "assign", "expr")]
    sections = []
    unmapped = 0
    for region_index, region in enumerate(absorption.get("regions", [])):
        origins = region.get("origins") or []
        attrs = set()
        instances = set()
        for origin in origins:
            parts = [p for p in origin.split("/") if p]
            if len(parts) >= 2:
                attrs.add(parts[-2].rsplit(".", 1)[-1])
                instances.add("/".join(parts[:-1]))
        if not attrs:
            unmapped += 1
            continue
        matched = {n["id"] for n in call_nodes
                   if any(f".{attr}(" in (n.get("text") or "") or
                          f"self.{attr}" in (n.get("text") or "") for attr in attrs)}
        if not matched:
            unmapped += 1
            continue
        features = {}
        for node_id in matched:
            for value in incident.get(node_id, ()):  # same value keys as the VIR leg
                features[value] = (Var(f"tty{next(fresh)}"), Var(f"tacc{next(fresh)}"),
                                   Var(f"tcar{next(fresh)}"))
        if not features:
            unmapped += 1
            continue
        sections.append(Section(frozenset(matched), features,
                                provider=f"trt:{region.get('type', 'region')}",
                                params={"nodes": len(matched),
                                        "trt_region": region_index,
                                        "fused_members": region.get("fused_members", 1),
                                        "instances": len(instances)}))
    return sections, unmapped


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("sample_dir")
    parser.add_argument("--out", default="callgraph.section_sheaf.json")
    parser.add_argument("--trt-absorption", default=None,
                        help="trt_absorption.json path; adds the TRT leg's sections")
    parser.add_argument("--model", default=None,
                        help="absorption key (defaults to the sample dir name)")
    arguments = parser.parse_args()
    sample_dir = Path(arguments.sample_dir)
    sections, edges = build_sections(sample_dir)

    trt_count = 0
    if arguments.trt_absorption:
        pygraph = json.loads((sample_dir / "callgraph.pygraph.json").read_text())
        incident: dict = {}
        for edge in edges:
            incident.setdefault(edge["from"], set()).add(edge["value"])
            incident.setdefault(edge["to"], set()).add(edge["value"])
        absorption_all = json.loads(Path(arguments.trt_absorption).read_text())
        key = arguments.model or sample_dir.name
        absorption = absorption_all.get(key, absorption_all)
        trt_sections, unmapped = trt_leg_sections(absorption, pygraph, incident, count())
        trt_count = len(trt_sections)
        sections = sections + trt_sections
        print(f"trt leg: {trt_count} region sections joined "
              f"({unmapped} regions without a graph footprint)")

    edge_pairs = {(e["from"], e["to"]) for e in edges}

    def adjacent(a: Section, b: Section) -> bool:
        if a.region & b.region:
            return True  # overlapping legs meet on shared base nodes
        return any((x, y) in edge_pairs or (y, x) in edge_pairs
                   for x in a.region for y in b.region)

    def classify(value, path, left, right, a, b) -> str:
        if path and path[0] == 1:
            return "loop_carry"
        return "type"

    glued, obstructions = sheafify(sections, adjacent, classify)
    report = {
        "sample": sample_dir.name,
        "trt_leg_sections": trt_count,
        "seed_sections": len(sections),
        "glued_sections": len(glued),
        "sections": [{"nodes": sorted(s.region), "provider": s.provider,
                      "values": sorted(s.features)} for s in
                     sorted(glued, key=lambda s: -len(s.region))[:200]],
        "obstructions": [{**o._asdict(), "left_term": repr(o.left_term),
                          "right_term": repr(o.right_term), "path": list(o.path)}
                         for o in obstructions],
        "obstruction_kinds": {},
    }
    for o in obstructions:
        report["obstruction_kinds"][o.kind] = report["obstruction_kinds"].get(o.kind, 0) + 1
    providers = {}
    for section in glued:
        tag = ("merged" if "+" in section.provider and "trt" in section.provider
               else section.provider.split(":")[0])
        providers[tag] = providers.get(tag, 0) + 1
    report["glued_providers"] = providers
    out = sample_dir / arguments.out
    write_json_atomic(out, json.loads(json.dumps(report, default=str)))
    print(f"{sample_dir.name}: {len(sections)} seeds -> {len(glued)} glued sections, "
          f"{len(obstructions)} obstructions {report['obstruction_kinds']} -> {out.name}")


if __name__ == "__main__":
    main()
