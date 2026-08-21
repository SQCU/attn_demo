"""Emit glued sheaf sections as derived kernels — the morphin step.

Each unobstructed macrokernel section in a sheaf plan carries TRT's
ONNX origin paths. This emitter lifts the section back onto OUR typed
graph (torch.export FX, matched through nn_module_stack module paths),
takes the contiguous interval it spans, replays the interval's REAL ops
as a closure (lowering_segments.segment_callable — the section defines
its own semantics), traces it through torch's decompositions, and
synthesizes ONE kernel via the existing derivation pipeline. A
contraction-free chunk whose only structure is last-axis reduction
(structural:layer_norm) routes through the row-reduce derivation
(trace_rowreduce_program + synthesize_rowreduce_kernel) instead of
declining. Declines are named per section (non-row reductions inside
the interval, unmapped ops, missing metas, unproven reduction
intrinsics) — the residue is the work list, never a silence.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from direct_style import attempt, error_string, write_json_atomic
from lowering_segments import segment_callable
from lowering_semantics import trace_contraction_program, trace_rowreduce_program
from tile_synthesis import (
    publish_kernel,
    synthesize_program_kernel,
    synthesize_rowreduce_kernel,
)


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


def emit_sections(model_name: str, sheaf_plan_path: Path, evidence, min_width: int = 3,
                  batch: int = 2, dtype: str = "float32") -> dict:
    import timm

    model = timm.create_model(model_name, pretrained=False).eval()
    if dtype != "float32":
        # The planned rung: traces carry the lowered dtype so derived
        # kernels load/mma at it (fp32 traces produced CUDA-core fp32
        # mma — 240x off tensor-core rate; the plans say bf16).
        model = model.to(getattr(torch, dtype))
    size = model.default_cfg["input_size"]
    example = torch.randn(batch, *size, dtype=model.patch_embed.proj.weight.dtype
                          if hasattr(model, "patch_embed") else getattr(torch, dtype))
    exported = torch.export.export(model, (example,))
    gm = exported.graph_module
    index = fx_index(gm)
    metas = {n.name: n.meta.get("val") for n in gm.graph.nodes
             if n.meta.get("val") is not None and hasattr(n.meta.get("val"), "shape")}

    plan = json.loads(sheaf_plan_path.read_text())
    # Placeholder identity: exported-program signature binds placeholder
    # names to parameter/buffer FQNs — the dataflow record uses it so a
    # wrapper can be built from the ledger alone.
    input_specs = {}
    for spec in exported.graph_signature.input_specs:
        arg_name = getattr(spec.arg, "name", None)
        if arg_name is not None:
            input_specs[arg_name] = {"kind": str(spec.kind).split(".")[-1].lower(),
                                     "target": spec.target}

    ledger = []
    claimed: dict = {}  # anchor-node name -> sig/reason of first claimant
    for section in plan.get("macrokernels", []):
        width = section.get("sections", 0)
        record = {"width": width, "providers": section.get("providers")}
        if width < min_width:
            # A sub-width section is a RECORDED exclusion, never a silent
            # drop (the manifest builder's census law applies here too).
            record["outcome"] = "excluded"
            record["reason"] = f"below_min_width: {width} < {min_width}"
            ledger.append(record)
            continue
        nodes, reason = section_interval(section, index)
        if nodes is None:
            record["outcome"] = "declined"
            record["reason"] = reason
            ledger.append(record)
            continue
        record["fx_span"] = [nodes[0].name, nodes[-1].name, len(nodes)]
        chunks = split_at_contractions(nodes)
        chunk_rows = []
        for chunk in chunks:
            anchor_node = next((n for n in chunk
                                if n.op == "call_function" and node_kind(n) in CONTRACTION_KINDS),
                               None)
            anchor = node_kind(anchor_node) if anchor_node is not None else next(
                (f"structural:{node_kind(n)}" for n in chunk
                 if n.op == "call_function" and node_kind(n) in STRUCTURAL_BREAKS),
                "pointwise_only")
            row = {"anchor": anchor, "nodes": len(chunk)}
            if anchor_node is not None:
                row["anchor_node"] = anchor_node.name
                prior = claimed.get(anchor_node.name)
                if prior is not None:
                    # Overlapping section intervals reach the same FX site;
                    # the site emits ONCE — later arrivals reference the
                    # first claim instead of inflating the count.
                    row["outcome"] = "duplicate"
                    row["duplicate_of"] = prior
                    chunk_rows.append(row)
                    continue
            if anchor == "conv2d":
                # A conv chunk HAS a contraction — what v1 lacks is the
                # implicit-GEMM tile schema (im2col facts). Say that,
                # not "no contraction".
                row["reason"] = ("conv_schema_unavailable: conv2d needs the "
                                 "implicit-GEMM tile schema (im2col shape facts)")
                claimed[anchor_node.name] = row["reason"]
                chunk_rows.append(row)
                continue
            if anchor == "scaled_dot_product_attention":
                # The true gap is the 3D tile-load evidence, not the
                # multiple-contraction surface symptom.
                row["reason"] = ("intrinsic_unavailable: tile_load_3d "
                                 "(sdpa core awaits the 3D tile-load probe)")
                claimed[anchor_node.name] = row["reason"]
                chunk_rows.append(row)
                continue
            replay, external, seg_err = segment_callable(chunk, gm.graph)
            if seg_err is not None:
                row["reason"] = f"segment: {seg_err}"
                chunk_rows.append(row)
                continue
            fakes = []
            missing = None
            externals_record = []
            for ext in external:
                val = metas.get(ext.name)
                if val is None:
                    missing = ext.name
                    break
                spec = input_specs.get(ext.name, {})
                externals_record.append({
                    "name": ext.name,
                    "kind": spec.get("kind", "activation"),
                    "fqn": spec.get("target"),
                    "shape": list(val.shape),
                    "dtype": str(val.dtype).replace("torch.", "")})
                fakes.append(torch.zeros(tuple(val.shape), dtype=val.dtype))
            if missing:
                row["reason"] = f"external_without_meta: {missing}"
                chunk_rows.append(row)
                continue
            program, trace_reason = trace_contraction_program(replay, tuple(fakes))
            if program is None and str(trace_reason).startswith("no_contraction"):
                # Contraction-free chunk (structural:layer_norm and other
                # pointwise+row-reduction intervals): the row-reduce
                # derivation path owns it. Its own named declines replace
                # the old blanket no_contraction decline.
                program, trace_reason = trace_rowreduce_program(replay, tuple(fakes))
            if program is None:
                row["reason"] = f"trace: {trace_reason}"
                if anchor_node is not None:
                    claimed[anchor_node.name] = row["reason"]
                chunk_rows.append(row)
                continue
            if program.get("kind") == "rowreduce":
                source, sig, synth_reason = synthesize_rowreduce_kernel(program, evidence)
            else:
                source, sig, synth_reason = synthesize_program_kernel(program, evidence)
            if source is None:
                row["reason"] = f"synthesis: {synth_reason}"
                if anchor_node is not None:
                    claimed[anchor_node.name] = row["reason"]
            else:
                row["sig"] = sig
                # Dataflow record: ordered externals correspond 1:1 with
                # the kernel payload's placeholders; outputs carry the
                # traced meta the wrapper must reproduce.
                row["externals"] = externals_record
                row["outputs"] = [{"name": n, **program.get("output_meta", {}).get(n, {})}
                                  for n in program.get("outputs", [program.get("output")])]
                kernel_path, publish_err = publish_kernel(source, sig, evidence.kernel_dir)
                if publish_err is not None:
                    row.pop("sig")
                    row["reason"] = f"publish: {publish_err}"
                else:
                    row["kernel"] = str(kernel_path)
                if anchor_node is not None:
                    claimed[anchor_node.name] = sig
            chunk_rows.append(row)
        live_rows = [c for c in chunk_rows if c.get("outcome") != "duplicate"]
        record["chunks"] = chunk_rows
        record["contractions"] = len(live_rows)
        record["k_seams_realized_as_boundaries"] = max(0, len(live_rows) - 1)
        emitted_chunks = [c for c in chunk_rows if "sig" in c]
        duplicate_chunks = [c for c in chunk_rows if c.get("outcome") == "duplicate"]
        if emitted_chunks:
            record["outcome"] = "emitted"
        elif duplicate_chunks and len(duplicate_chunks) == len(chunk_rows):
            record["outcome"] = "subsumed"
        else:
            record["outcome"] = "declined"
            record["reason"] = "; ".join(sorted({c.get("reason", "?") for c in chunk_rows
                                                 if "reason" in c}))[:200]
        ledger.append(record)
    emitted = [r for r in ledger if r.get("outcome") == "emitted"]
    kernels = sorted({c["sig"] for r in ledger for c in r.get("chunks", []) if "sig" in c})
    all_chunks = [c for r in ledger for c in r.get("chunks", [])]
    return {"model": model_name, "example_batch": int(example.shape[0]),
            "example_dtype": str(example.dtype).replace("torch.", ""),
            "traced_dtype": "fp32_export_meta (TRT leg was fp16 — recorded, not reconciled)",
            "sections_considered": len(ledger),
            "emitted": len(emitted),
            "excluded": sum(1 for r in ledger if r.get("outcome") == "excluded"),
            "subsumed": sum(1 for r in ledger if r.get("outcome") == "subsumed"),
            "kernels": kernels,
            "sites_emitted": sum(1 for c in all_chunks if "sig" in c),
            "sites_duplicate": sum(1 for c in all_chunks if c.get("outcome") == "duplicate"),
            "k_seams_realized_as_boundaries": sum(r.get("k_seams_realized_as_boundaries", 0)
                                                  for r in ledger),
            "ledger": ledger}


def main() -> None:
    from argparse import ArgumentParser

    from lowering_evidence import load_evidence

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", help="timm model name the sheaf plan was glued for")
    parser.add_argument("sheaf_plan", help="glued plan JSON (lowering_sheaf.glue output with origins)")
    parser.add_argument("out_ledger", help="output path for the emission ledger JSON")
    parser.add_argument("--probe-dump", default="figures/vine_lowering/tile_intrinsic_probe.json")
    parser.add_argument("--kernel-dir", default="figures/vine_lowering/tile_kernels")
    parser.add_argument("--batch", type=int, default=2,
                        help="example batch for export/trace; alias tails and collapse "
                             "contracts are shape-bound, so emit at the measurement batch")
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"),
                        help="cast model+example before export so traces carry the planned rung")
    parser.add_argument("--device-name", default=None,
                        help="expected device identity for the evidence loader; "
                             "default reads the dump's own recorded device")
    arguments = parser.parse_args()
    device_name = arguments.device_name
    if device_name is None:
        device_name = json.loads(Path(arguments.probe_dump).read_text()).get("device")
    evidence, evidence_error = load_evidence(Path(arguments.probe_dump),
                                             Path(arguments.kernel_dir), device_name)
    if evidence_error is not None:
        print(f"evidence refused: {evidence_error}")
        raise SystemExit(2)
    result = emit_sections(arguments.model, Path(arguments.sheaf_plan), evidence,
                           batch=arguments.batch, dtype=arguments.dtype)
    from direct_style import write_json_atomic
    write_json_atomic(arguments.out_ledger, result)
    print(f"{result['model']}: {result['emitted']} emitted / {result['excluded']} excluded / "
          f"{result['subsumed']} subsumed of {result['sections_considered']} sections; "
          f"{result['sites_emitted']} sites -> {len(result['kernels'])} kernels "
          f"({result['sites_duplicate']} duplicate site refs) -> {arguments.out_ledger}")


if __name__ == "__main__":
    main()
