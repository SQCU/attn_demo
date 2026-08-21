"""Emit glued sheaf sections as derived kernels — the morphin step.

Each unobstructed macrokernel section in a sheaf plan carries TRT's
ONNX origin paths. This emitter lifts the section back onto OUR typed
graph (torch.export FX, matched through nn_module_stack module paths),
takes the contiguous interval it spans, replays the interval's REAL ops
as a closure (lowering_segments.segment_callable — the section defines
its own semantics), traces it through torch's decompositions, and
synthesizes ONE kernel via the existing derivation pipeline. Declines
are named per section (reductions inside the interval, unmapped ops,
missing metas) — the residue is the work list, never a silence.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from direct_style import attempt, error_string, write_json_atomic
from lowering_segments import segment_callable
from lowering_semantics import trace_contraction_program
from tile_synthesis import synthesize_program_kernel


def onnx_path_to_module(path: str) -> str:
    """'/blocks/blocks.0/attn/qkv/MatMul' -> 'blocks.0.attn.qkv'."""

    segments = [s for s in path.split("/") if s][:-1]
    kept: list = []
    for segment in segments:
        if kept and segment.startswith(kept[-1] + "."):
            kept[-1] = segment  # ModuleList scope repeats: 'blocks' then 'blocks.0'
        else:
            kept.append(segment)
    return ".".join(kept)


def onnx_op_kind(path: str) -> str:
    op = path.split("/")[-1]
    return re.sub(r"_\d+$", "", op).lower()


# Contraction anchors: a chunk owns exactly one (v1 traces exactly one
# contraction). Seams BETWEEN anchors inside a glued unit are the
# resident-state morphisms — realized here as kernel boundaries and
# counted by name, never silently.
CONTRACTION_KINDS = {
    "linear", "matmul", "mm", "addmm", "bmm", "conv2d",
    "scaled_dot_product_attention",
}


def node_kind(node) -> str:
    target = node.target
    kind = (str(target.overloadpacket).split(".")[-1]
            if hasattr(target, "overloadpacket")
            else getattr(target, "__name__", str(target)))
    return kind.lower()


# Structural breaks: cross-tile reductions and concatenations end an
# epilogue — they are anchors of their own kind (the segment grammar's
# fact), not fusable pointwise. A chunk built around one declines by
# name; the neighboring contractions emit clean.
STRUCTURAL_BREAKS = {
    "layer_norm", "native_layer_norm", "group_norm", "native_group_norm",
    "batch_norm", "_native_batch_norm_legit_no_training", "softmax",
    "_softmax", "cat", "mean", "sum", "var", "var_mean",
}


def split_at_contractions(nodes) -> list:
    """Chunks each owning ONE contraction; pointwise between anchors is
    the LEFT anchor's epilogue (epilogue fusion is the proven direction).
    Structural-break nodes (reductions, cat) close the running chunk and
    seed their own — never smuggled into a contraction's epilogue."""

    chunks = []
    current = []
    seen_anchor = False
    has_struct = False
    for node in nodes:
        kind = node_kind(node) if node.op == "call_function" else ""
        if kind in CONTRACTION_KINDS and (seen_anchor or has_struct):
            if current:
                chunks.append(current)
            current, seen_anchor, has_struct = [node], True, False
            continue
        if kind in CONTRACTION_KINDS:
            seen_anchor = True
        elif kind in STRUCTURAL_BREAKS and seen_anchor:
            if current:
                chunks.append(current)
            current, seen_anchor, has_struct = [node], False, True
            continue
        elif kind in STRUCTURAL_BREAKS:
            has_struct = True
        current.append(node)
    if current:
        chunks.append(current)
    return chunks


def fx_index(gm) -> list:
    """[(node, module_path, kind)] for call nodes, in graph order."""

    rows = []
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        stack = node.meta.get("nn_module_stack") or {}
        # Values are (qualified_name, module_type); the KEY is a mangled id.
        module_path = list(stack.values())[-1][0] if stack else ""
        target = node.target
        kind = (str(target.overloadpacket).split(".")[-1]
                if hasattr(target, "overloadpacket")
                else getattr(target, "__name__", str(target)))
        rows.append((node, module_path, kind.lower()))
    return rows


def section_interval(section: dict, index: list) -> tuple:
    """Map a glued section's origins to the contiguous FX interval."""

    wanted = set()
    for origin in section.get("nodes", [None])[1] + section.get("nodes", [None, [], []])[2] \
            if isinstance(section.get("nodes"), list) and len(section.get("nodes", [])) == 3 else []:
        pass  # summarized plans carry [count, head, tail]; origins preferred
    origins = section.get("origins") or []
    if not origins:
        return None, "section_without_origins (summarized plan — re-glue with full origins)"
    targets = {(onnx_path_to_module(o), onnx_op_kind(o)) for o in origins}
    modules = {m for m, _k in targets}
    positions = [i for i, (_n, module_path, _kind) in enumerate(index)
                 if any(module_path == m or module_path.startswith(m + ".") or m.startswith(module_path + ".")
                        for m in modules) and module_path]
    if not positions:
        return None, f"fx_unmatched: modules {sorted(modules)[:3]}"
    lo, hi = min(positions), max(positions)
    return [index[i][0] for i in range(lo, hi + 1)], None


def emit_sections(model_name: str, sheaf_plan_path: Path, evidence, min_width: int = 3) -> dict:
    import timm

    model = timm.create_model(model_name, pretrained=False).eval()
    size = model.default_cfg["input_size"]
    example = torch.randn(2, *size)
    exported = torch.export.export(model, (example,))
    gm = exported.graph_module
    index = fx_index(gm)
    metas = {n.name: n.meta.get("val") for n in gm.graph.nodes
             if n.meta.get("val") is not None and hasattr(n.meta.get("val"), "shape")}

    plan = json.loads(sheaf_plan_path.read_text())
    ledger = []
    for section in plan.get("macrokernels", []):
        width = section.get("sections", 0)
        if width < min_width:
            continue
        record = {"width": width, "providers": section.get("providers")}
        nodes, reason = section_interval(section, index)
        if nodes is None:
            record["outcome"] = "declined"
            record["reason"] = reason
            ledger.append(record)
            continue
        record["fx_span"] = [nodes[0].name, nodes[-1].name, len(nodes)]
        chunks = split_at_contractions(nodes)
        record["contractions"] = len(chunks)
        record["k_seams_realized_as_boundaries"] = max(0, len(chunks) - 1)
        chunk_rows = []
        for chunk in chunks:
            anchor = next((node_kind(n) for n in chunk
                           if n.op == "call_function" and node_kind(n) in CONTRACTION_KINDS),
                          None)
            if anchor is None:
                anchor = next((f"structural:{node_kind(n)}" for n in chunk
                               if n.op == "call_function" and node_kind(n) in STRUCTURAL_BREAKS),
                              "pointwise_only")
            row = {"anchor": anchor, "nodes": len(chunk)}
            if anchor == "conv2d":
                # A conv chunk HAS a contraction — what v1 lacks is the
                # implicit-GEMM tile schema (im2col facts). Say that,
                # not "no contraction".
                row["reason"] = ("conv_schema_unavailable: conv2d needs the "
                                 "implicit-GEMM tile schema (im2col shape facts)")
                chunk_rows.append(row)
                continue
            replay, external, seg_err = segment_callable(chunk, gm.graph)
            if seg_err is not None:
                row["reason"] = f"segment: {seg_err}"
                chunk_rows.append(row)
                continue
            fakes = []
            missing = None
            for ext in external:
                val = metas.get(ext.name)
                if val is None:
                    missing = ext.name
                    break
                fakes.append(torch.zeros(tuple(val.shape), dtype=val.dtype))
            if missing:
                row["reason"] = f"external_without_meta: {missing}"
                chunk_rows.append(row)
                continue
            program, trace_reason = trace_contraction_program(replay, tuple(fakes))
            if program is None:
                row["reason"] = f"trace: {trace_reason}"
                chunk_rows.append(row)
                continue
            source, sig, synth_reason = synthesize_program_kernel(program, evidence)
            if source is None:
                row["reason"] = f"synthesis: {synth_reason}"
            else:
                row["sig"] = sig
                kernel_path = evidence.kernel_dir / f"k_{sig}.py"
                kernel_path.parent.mkdir(parents=True, exist_ok=True)
                kernel_path.write_text(source)
                row["kernel"] = str(kernel_path)
            chunk_rows.append(row)
        record["chunks"] = chunk_rows
        emitted_chunks = [c for c in chunk_rows if "sig" in c]
        record["outcome"] = "emitted" if emitted_chunks else "declined"
        if not emitted_chunks:
            record["reason"] = "; ".join(sorted({c.get("reason", "?") for c in chunk_rows}))[:200]
        ledger.append(record)
    emitted = [r for r in ledger if r.get("outcome") == "emitted"]
    kernels = sorted({c["sig"] for r in ledger for c in r.get("chunks", []) if "sig" in c})
    return {"model": model_name, "sections_considered": len(ledger),
            "emitted": len(emitted), "kernels": kernels,
            "k_seams_realized_as_boundaries": sum(r.get("k_seams_realized_as_boundaries", 0)
                                                  for r in ledger),
            "ledger": ledger}
