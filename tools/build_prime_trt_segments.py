"""Build TRT engines for program's non-constructed regions — the absorbed
compiler's kernels, called by program' as sections of the same cover.

Everything parses transitively: regions our translation rules construct
become derived tile kernels; every OTHER region is handed to TRT as a
region — exported, built, and linked into the emitted program as an
engine call. The maximal residue run IS the merge (all contiguous
non-ours nodes fuse into one TRT region); intersections with our
sections are the cover's boundaries. No reference ops survive in
program' where an absorbed kernel exists.

Runs on the GPU host. Writes engines + a manifest the program emitter
consumes.

Usage: build_prime_trt_segments.py emission_ledger.json out_dir
"""

from __future__ import annotations

from argparse import ArgumentParser
import io
import json
from pathlib import Path

import torch

from compose_sheaf_program import claimed_chunks
from direct_style import attempt, error_string, write_json_atomic
from emit_sheaf_sections import fx_index
from trt_native import build_engine


def residue_segments(gm, sites) -> list:
    """Maximal runs of call nodes outside every claimed chunk."""

    in_chunk = {n.name for _m, c in sites for n in c}
    segments, run = [], []
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.name not in in_chunk:
            run.append(node)
        else:
            if run:
                segments.append(run)
                run = []
    if run:
        segments.append(run)
    return segments


def capture_env(gm, exported, example, needed: set) -> tuple:
    state = dict(exported.state_dict)
    constants = getattr(exported, "constants", {}) or {}
    args = []
    for spec in exported.graph_signature.input_specs:
        kind = str(spec.kind).split(".")[-1].lower()
        if kind == "user_input":
            args.append(example)
        elif spec.target in state:
            args.append(state[spec.target].to(example.device))
        elif spec.target in constants:
            args.append(constants[spec.target].to(example.device))
        else:
            return None, f"unresolvable_input: {spec.target}"
    captured = {}

    class Keep(torch.fx.Interpreter):
        def run_node(self, node):
            value = super().run_node(node)
            if node.name in needed:
                captured[node.name] = value
            return value

    _, error = attempt(lambda: Keep(gm).run(*args))
    return (captured, None) if error is None else (None, error)


def segment_module(segment, gm) -> tuple:
    """(module, external_nodes, boundary_names, error)."""

    in_segment = set(segment)
    external = []
    for node in segment:
        for arg in node.all_input_nodes:
            if arg not in in_segment and arg not in external:
                external.append(arg)
    boundary = [n for n in segment if any(u not in in_segment for u in n.users)] or [segment[-1]]
    graph = torch.fx.Graph()
    env = {}
    for arg in external:
        env[arg] = graph.placeholder(arg.name)
    for node in segment:
        copied, copy_error = attempt(lambda n=node: graph.node_copy(n, lambda a: env[a]))
        if copy_error is not None:
            return None, None, None, f"node_copy[{node.name}]: {copy_error}"
        env[node] = copied
    graph.output(tuple(env[n] for n in boundary))
    module, build_error = attempt(lambda: torch.fx.GraphModule(torch.nn.Module(), graph))
    if build_error is not None:
        return None, None, None, f"graph_module: {build_error}"
    return module, external, [n.name for n in boundary], None


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("emission_ledger")
    parser.add_argument("out_dir")
    arguments = parser.parse_args()

    import timm

    ledger = json.loads(Path(arguments.emission_ledger).read_text())
    model_name = ledger["model"]
    dtype = ledger.get("example_dtype", "float32")
    torch.manual_seed(0)
    model = timm.create_model(model_name, pretrained=False).eval()
    if dtype != "float32":
        model = model.to(getattr(torch, dtype))
    model = model.cuda()
    example = torch.randn(ledger.get("example_batch", 2), *model.default_cfg["input_size"],
                          dtype=getattr(torch, dtype), device="cuda")
    exported, export_error = attempt(lambda: torch.export.export(model, (example,)))
    if export_error is not None:
        print(f"export: {export_error}")
        return
    gm = exported.graph_module
    index = fx_index(gm)
    sites, sites_error = claimed_chunks(ledger, index)
    if sites_error is not None:
        print(sites_error)
        return
    segments = residue_segments(gm, sites)
    needed = {a.name for seg in segments for n in seg for a in n.all_input_nodes}
    needed |= {n.name for seg in segments for n in seg}  # boundary shapes/dtypes
    env, env_error = capture_env(gm, exported, example, needed)
    if env_error is not None:
        print(env_error)
        return

    out_dir = Path(arguments.out_dir)
    engines_dir = out_dir / "engines" / model_name
    engines_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"model": model_name, "dtype": dtype, "segments": []}
    for seg_id, segment in enumerate(segments):
        record = {"id": seg_id, "nodes": len(segment),
                  "ops": sorted({str(n.target).split(".")[-2] if "." in str(n.target) else str(n.target)
                                 for n in segment})[:6]}
        module, external, boundary, seg_error = segment_module(segment, gm)
        if seg_error is not None:
            record["provider"] = f"unbuilt: {seg_error}"
            manifest["segments"].append(record)
            continue
        args = tuple(env[e.name] for e in external)
        buffer = io.BytesIO()
        input_names = [e.name for e in external]
        onnx_bytes, onnx_error = None, None
        try:
            torch.onnx.export(module, args, buffer, opset_version=18,
                              input_names=input_names, output_names=boundary, dynamo=False)
            onnx_bytes = buffer.getvalue()
        except Exception as legacy_error:
            try:
                program = torch.onnx.export(module, args, dynamo=True)
                buffer = io.BytesIO()
                program.save(buffer)
                onnx_bytes = buffer.getvalue()
            except Exception as dynamo_error:
                onnx_error = ("onnx: legacy=" + error_string(legacy_error, 100)
                              + " dynamo=" + error_string(dynamo_error, 100))
        if onnx_bytes is None:
            record["provider"] = f"unbuilt: {onnx_error}"
            manifest["segments"].append(record)
            continue
        engine, config, engine_error = build_engine(onnx_bytes)
        if engine is None:
            record["provider"] = f"unbuilt: {engine_error}"
            manifest["segments"].append(record)
            continue
        plan_path = engines_dir / f"seg_{seg_id}.plan"
        plan_path.write_bytes(engine.serialize())
        # I/O binding metadata straight from the built engine (the ONNX
        # names may be rewritten by the exporter; the ENGINE is authority).
        io_names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        import tensorrt as trt
        record.update({
            "provider": "trt",
            "plan": str(plan_path.relative_to(out_dir)),
            "externals": [e.name for e in external],
            "boundary": boundary,
            "engine_inputs": [n for n in io_names
                              if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT],
            "engine_outputs": [n for n in io_names
                               if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT],
            "output_shapes": [list(env[b].shape) if b in env else None for b in boundary],
            "output_dtypes": [str(env[b].dtype).replace("torch.", "") if b in env else None
                              for b in boundary],
            "config": config,
        })
        manifest["segments"].append(record)
        print(f"seg {seg_id}: {record['provider']} nodes={len(segment)} "
              f"in={len(external)} out={len(boundary)}")
    built = sum(1 for s in manifest["segments"] if s.get("provider") == "trt")
    write_json_atomic(out_dir / f"trt_segments_{model_name}.json", manifest)
    print(f"{built}/{len(manifest['segments'])} residue segments built as TRT engines "
          f"-> {out_dir / f'trt_segments_{model_name}.json'}")


if __name__ == "__main__":
    main()
