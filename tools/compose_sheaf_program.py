"""Compose program' — the transform, executed, captured, timed.

This is the pass the reports were standing in for: every claimed site
in an emission ledger is REPLACED by its derived section kernel; the
unclaimed residue runs as the exported graph's own ops; the whole
composite is captured as ONE CUDA graph and timed by replay. That is
standing item 1's smallest real increment — the cudagraph redescribed
as a set of persistent device kernels (ours) composed along the sheaf
sections' boundaries, with host Python surviving only in the capture
harness, never in the replay.

Method: one pass over the exported FX graph builds an execution plan —
residue nodes replay their own targets; a claimed chunk executes once,
at its last node, through emitted_section_runtime.bind with parameter/
buffer externals BAKED at bind time (dtype, B-orientation, views), so
the captured graph carries no per-call weight transposes. Parity is
measured eager-vs-composite and again on the captured replay; timing
is CUDA-event over warmed replays. Every failure is a named row.

Usage: compose_sheaf_program.py emission_ledger.json out_report.json
       [--batch 8] [--device cuda] [--replays 200]
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
import time
from pathlib import Path

import torch

from direct_style import attempt, error_string, write_json_atomic
from emit_sheaf_sections import CONTRACTION_KINDS, fx_index, node_kind, split_at_contractions
from emitted_section_runtime import bind
from lowering_segments import segment_callable


def claimed_chunks(ledger: dict, index) -> tuple:
    """[(site_row, chunk_nodes)] for every non-duplicate emitted site."""

    names = [n.name for n, _m, _k in index]
    sites = []
    for record in ledger["ledger"]:
        span = record.get("fx_span")
        chunks_meta = [c for c in record.get("chunks", []) if "sig" in c]
        if not span or not chunks_meta:
            continue
        if span[0] not in names or span[1] not in names:
            return None, f"span_not_in_export: {span[0]}..{span[1]}"
        nodes = [n for n, _m, _k in index[names.index(span[0]):names.index(span[1]) + 1]]
        by_anchor = {}
        for chunk in split_at_contractions(nodes):
            anchor = next((n.name for n in chunk
                           if n.op == "call_function" and node_kind(n) in CONTRACTION_KINDS), None)
            if anchor is not None:
                by_anchor[anchor] = chunk
        for chunk_meta in chunks_meta:
            chunk = by_anchor.get(chunk_meta.get("anchor_node"))
            if chunk is None:
                return None, f"anchor_not_rebuilt: {chunk_meta.get('anchor_node')}"
            sites.append((chunk_meta, chunk))
    return sites, None


def build_plan(gm, exported, example, ledger: dict, kernel_root: Path, device: str) -> tuple:
    """(plan, input_values, error). plan = ordered steps; each step is
    ("node", node) or ("section", call, external_nodes, boundary_names)."""

    index = fx_index(gm)
    sites, sites_error = claimed_chunks(ledger, index)
    if sites_error is not None:
        return None, None, sites_error

    state = dict(exported.state_dict)
    constants = getattr(exported, "constants", {}) or {}
    param_kind = {}
    for spec in exported.graph_signature.input_specs:
        arg = getattr(spec.arg, "name", None)
        if arg is not None:
            param_kind[arg] = (str(spec.kind).split(".")[-1].lower(), spec.target)

    input_values = {}
    for node in gm.graph.nodes:
        if node.op != "placeholder":
            continue
        kind, target = param_kind.get(node.name, ("user_input", None))
        if kind == "user_input":
            input_values[node.name] = example.to(device)
        elif target in state:
            input_values[node.name] = state[target].to(device)
        elif target in constants:
            input_values[node.name] = constants[target].to(device)
        else:
            return None, None, f"unresolvable_input: {node.name} -> {target}"

    section_of = {}   # node name -> site index
    section_steps = {}
    for site_id, (chunk_meta, chunk) in enumerate(sites):
        in_chunk = set(chunk)
        boundary = [n.name for n in chunk if any(u not in in_chunk for u in n.users)]
        if not boundary:
            boundary = [chunk[-1].name]
        _replay, external, seg_error = segment_callable(chunk, gm.graph)
        if seg_error is not None:
            return None, None, f"segment: {seg_error}"
        kernel_path = Path(chunk_meta["kernel"])
        if not kernel_path.is_absolute() and not kernel_path.exists():
            kernel_path = kernel_root / kernel_path
        baked, live_external = {}, []
        recorded = {e["name"]: e for e in chunk_meta.get("externals", [])}
        # Placeholder order == external order (the emission trace's fact).
        from emitted_section_runtime import _signature_of
        payload = (_signature_of(kernel_path) or {}).get("program", {})
        placeholders = payload.get("placeholders", [])
        if len(placeholders) != len(external):
            return None, None, (f"external_arity_drift: {chunk_meta.get('anchor_node')} "
                                f"{len(placeholders)} placeholders vs {len(external)} externals")
        for placeholder, ext in zip(placeholders, external):
            kind = recorded.get(ext.name, {}).get("kind", "activation")
            if kind in ("parameter", "buffer") and ext.name in input_values:
                baked[placeholder] = input_values[ext.name]
            else:
                live_external.append(ext)
        call, bind_error = bind(kernel_path, device, baked=baked)
        if bind_error is not None:
            return None, None, f"bind: {chunk_meta.get('anchor_node')}: {bind_error}"
        last = chunk[-1].name
        section_steps[last] = (call, live_external, boundary, chunk_meta)
        for n in chunk:
            section_of[n.name] = last

    plan = []
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            continue
        owner = section_of.get(node.name)
        if owner is None:
            plan.append(("node", node))
        elif owner == node.name:
            plan.append(("section",) + section_steps[node.name])
    return plan, input_values, None


def fuse_residue(plan, gm) -> tuple:
    """Consecutive residue nodes become ONE inductor-compiled segment.

    The sections stay ours; the glue between them is exactly the kind of
    pointwise/norm chain inductor fuses well — leaving it as N eager
    kernels was the measured gap (all-eager captured 4.645ms vs composed
    4.604ms: the sections match cuBLAS; the residue dominates). Each
    segment is a small GraphModule over its external inputs, compiled
    once; a segment that fails to build or compile stays as its eager
    nodes with a named reason — softness, never a hole."""

    fused_plan = []
    notes = []
    run = []

    def flush():
        if not run:
            return
        nodes = [step[1] for step in run]
        if len(nodes) < 2 or any(n.op != "call_function" for n in nodes):
            fused_plan.extend(run)
            run.clear()
            return
        in_run = set(nodes)
        graph = torch.fx.Graph()
        env_map = {}
        external = []
        for node in nodes:
            for arg in node.all_input_nodes:
                if arg not in in_run and arg not in external:
                    external.append(arg)
        for arg in external:
            env_map[arg] = graph.placeholder(arg.name)
        segment_error = None
        for node in nodes:
            copied, copy_error = attempt(lambda n=node: graph.node_copy(n, lambda a: env_map[a]))
            if copy_error is not None:
                segment_error = f"node_copy[{node.name}]: {copy_error}"
                break
            env_map[node] = copied
        if segment_error is not None:
            notes.append(segment_error)
            fused_plan.extend(run)
            run.clear()
            return
        boundary = [n for n in nodes if any(u not in in_run for u in n.users)]
        if not boundary:
            boundary = [nodes[-1]]
        graph.output(tuple(env_map[n] for n in boundary))
        module, build_error = attempt(lambda: torch.fx.GraphModule(torch.nn.Module(), graph))
        if build_error is not None:
            notes.append(f"graph_module: {build_error}")
            fused_plan.extend(run)
            run.clear()
            return
        compiled = torch.compile(module)
        fused_plan.append(("fused", compiled, external, [n.name for n in boundary]))
        run.clear()

    for step in plan:
        if step[0] == "node" and step[1].op == "call_function":
            run.append(step)
        else:
            flush()
            fused_plan.append(step)
    flush()
    return fused_plan, notes


def run_plan(plan, input_values, output_node) -> tuple:
    env = dict(input_values)
    for step in plan:
        if step[0] == "node":
            node = step[1]
            args = torch.fx.node.map_arg(node.args, lambda n: env[n.name])
            kwargs = torch.fx.node.map_arg(node.kwargs, lambda n: env[n.name])
            if node.op == "call_function":
                env[node.name] = node.target(*args, **kwargs)
            elif node.op == "call_method":
                env[node.name] = getattr(args[0], node.target)(*args[1:], **kwargs)
            elif node.op == "get_attr":
                return None, f"unexpected_get_attr: {node.name}"
            elif node.op == "output":
                result = torch.fx.node.map_arg(node.args[0], lambda n: env[n.name])
                return result, None
        elif step[0] == "fused":
            _tag, compiled, external, boundary = step
            values = [env[e.name] for e in external]
            outputs, fused_error = attempt(lambda: compiled(*values))
            if fused_error is not None:
                return None, f"fused_segment[{boundary[0]}]: {fused_error}"
            for name, value in zip(boundary, outputs):
                env[name] = value
        else:
            _tag, call, live_external, boundary, meta = step
            values = [env[e.name] for e in live_external]
            outputs, call_error = call(*values)
            if call_error is not None:
                return None, f"section_call[{meta.get('anchor_node')}]: {call_error}"
            if len(outputs) != len(boundary):
                return None, (f"boundary_arity[{meta.get('anchor_node')}]: "
                              f"{len(outputs)} outputs for {len(boundary)} boundary values")
            for name, value in zip(boundary, outputs):
                env[name] = value
    return None, "no_output_node"


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("emission_ledger")
    parser.add_argument("out_report")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--replays", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    import timm

    ledger = json.loads(Path(arguments.emission_ledger).read_text())
    kernel_root = next((a for a in Path(arguments.emission_ledger).resolve().parents
                        if (a / "figures").exists()), Path("."))
    model_name = ledger["model"]
    report = {"model": model_name, "batch": arguments.batch, "seed": arguments.seed,
              "sites_composed": None, "rows": {}}

    torch.manual_seed(arguments.seed)
    model = timm.create_model(model_name, pretrained=False).eval()
    ledger_dtype = ledger.get("example_dtype", "float32")
    if ledger_dtype != "float32":
        model = model.to(getattr(torch, ledger_dtype))
    model = model.to(arguments.device)
    report["dtype"] = ledger_dtype
    example = torch.randn(arguments.batch, *model.default_cfg["input_size"],
                          device=arguments.device, dtype=getattr(torch, ledger_dtype))
    exported, export_error = attempt(lambda: torch.export.export(
        model, (example,)))
    if export_error is not None:
        report["error"] = f"export: {export_error}"
        write_json_atomic(arguments.out_report, report)
        print(report["error"])
        return
    gm = exported.graph_module
    report["device"] = torch.cuda.get_device_name(0)

    plan, input_values, plan_error = build_plan(gm, exported, example, ledger,
                                                kernel_root, arguments.device)
    if plan_error is not None:
        report["error"] = f"plan: {plan_error}"
        write_json_atomic(arguments.out_report, report)
        print(report["error"])
        return
    plan, fuse_notes = fuse_residue(plan, gm)
    report["sites_composed"] = sum(1 for s in plan if s[0] == "section")
    report["residue_nodes"] = sum(1 for s in plan if s[0] == "node")
    report["fused_segments"] = sum(1 for s in plan if s[0] == "fused")
    if fuse_notes:
        report["fuse_notes"] = fuse_notes
    output_node = next(n for n in gm.graph.nodes if n.op == "output")

    def eager_and_compose():
        with torch.inference_mode():
            reference = model(example)
            composite, inner_error = run_plan(plan, input_values, output_node)
        return reference, composite, inner_error

    packed, raised = attempt(eager_and_compose)
    if raised is not None:
        report["error"] = f"compose_run_raised: {raised}"
        write_json_atomic(arguments.out_report, report)
        print(report["error"])
        return
    reference, composite, run_error = packed
    if run_error is not None:
        report["error"] = f"compose_run: {run_error}"
        write_json_atomic(arguments.out_report, report)
        print(report["error"])
        return
    flat_ref = reference if isinstance(reference, torch.Tensor) else reference[0]
    flat_got = composite[0] if isinstance(composite, (tuple, list)) else composite
    difference = (flat_got.float() - flat_ref.float()).abs()
    report["rows"]["eager_parity"] = {
        "max_abs": float(difference.max()),
        "max_rel": float((difference / flat_ref.float().abs().clamp_min(1e-6)).max())}

    # Capture: warmups on a side stream (cuTile JIT + allocator), then one
    # graph. Static input already lives in input_values (device tensors).
    def once():
        result, error = run_plan(plan, input_values, output_node)
        return result, error

    def warm():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        error = None
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                _warm, error = once()
        torch.cuda.current_stream().wait_stream(stream)
        return error

    warm_error, warm_raised = attempt(warm)
    if warm_raised is not None:
        warm_error = warm_raised
    if warm_error is not None:
        report["error"] = f"warmup: {warm_error}"
        write_json_atomic(arguments.out_report, report)
        print(report["error"])
        return

    graph = torch.cuda.CUDAGraph()
    static_out = [None]

    def capture():
        with torch.cuda.graph(graph), torch.inference_mode():
            result, error = once()
            static_out[0] = result
            return error

    capture_error, capture_raised = attempt(capture)
    if capture_raised is not None or capture_error is not None:
        report["error"] = f"capture: {capture_raised or capture_error}"
        write_json_atomic(arguments.out_report, report)
        print(report["error"])
        return
    graph.replay()
    torch.cuda.synchronize()
    replay_out = static_out[0][0] if isinstance(static_out[0], (tuple, list)) else static_out[0]
    replay_difference = (replay_out.float() - flat_ref.float()).abs()
    report["rows"]["replay_parity"] = {
        "max_abs": float(replay_difference.max()),
        "max_rel": float((replay_difference / flat_ref.float().abs().clamp_min(1e-6)).max())}

    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(arguments.replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    report["rows"]["composed_replay_ms"] = round(start.elapsed_time(end) / arguments.replays, 4)

    def host_loop():
        wall = time.perf_counter()
        with torch.inference_mode():
            for _ in range(20):
                once()
        torch.cuda.synchronize()
        return round((time.perf_counter() - wall) / 20 * 1000, 4)

    host_ms, host_raised = attempt(host_loop)
    report["rows"]["host_driven_ms"] = host_ms if host_raised is None else f"error: {host_raised}"

    write_json_atomic(arguments.out_report, report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, default=str))
    print(json.dumps(report["rows"], indent=1))


if __name__ == "__main__":
    main()
