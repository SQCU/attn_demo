"""Emit program' — LITERALLY: a generated Python module on disk.

Step 4 of the task list is "emit program'". This emitter renders the
restructured program as SOURCE: every claimed site becomes a function
whose body spells out its derived tile-kernel launch (pad, grid,
launch, alias tail — no runtime library between the program and the
device); every other node of the reference program is rendered as the
torch op it already was. The module exposes ``build(model)`` which
binds the reference weights (orienting each kernel's B operand once)
and returns the program as a callable — importable, compilable,
capturable, measurable by the standard pipeline like any other program.

Usage: emit_program_prime.py emission_ledger.json out_dir
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from compose_sheaf_program import claimed_chunks
from direct_style import attempt
from emit_sheaf_sections import fx_index
from emitted_section_runtime import _signature_of
from lowering_segments import segment_callable

HEADER = '''"""program' — emitted by emit_program_prime; the restructured program AS SOURCE.

Derived tile kernels are launched inline; untransformed regions are the
reference program's own ops. ``build(model)`` binds weights and returns
the program as a callable.
"""

import importlib.util
from pathlib import Path

import cuda.tile as ct
import torch

TM, TN, TK = 128, 128, 64
_STORE = Path(__file__).resolve().parent.parent / "figures/vine_lowering/tile_kernels"


def _kernel(sig):
    path = _STORE / f"k_{sig}.py"
    spec = importlib.util.spec_from_file_location(f"k_{sig}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel
'''


def _render_arg(arg) -> str:
    if isinstance(arg, torch.fx.Node):
        return f"v_{arg.name}"
    if isinstance(arg, (list, tuple)):
        inner = ", ".join(_render_arg(a) for a in arg)
        return f"[{inner}]" if isinstance(arg, list) else f"({inner},)"
    if isinstance(arg, torch.dtype):
        return str(arg)
    if isinstance(arg, torch.device):
        return f"torch.device({str(arg)!r})"
    if isinstance(arg, torch.memory_format):
        return str(arg)
    if arg is None or isinstance(arg, (int, float, bool, str)):
        return repr(arg)
    return repr(arg)


def _render_target(target) -> str:
    text = str(target)
    if hasattr(target, "overloadpacket"):
        return f"torch.ops.{text}"
    module = getattr(target, "__module__", "")
    name = getattr(target, "__name__", text)
    return f"{module}.{name}" if module else name


def render_section_function(index: int, chunk_meta: dict, payload: dict) -> str:
    """One claimed site -> one emitted function with the launch inline."""

    placeholders = payload["placeholders"]
    a_root, b_root, _sides = payload["roles"]
    collapse = payload.get("wrapper_collapse", {})
    alias_tail = payload.get("alias_tail", [])
    outputs = payload.get("outputs", [])
    output_shapes = payload.get("output_shapes", [])
    recorded = {e["name"]: e for e in chunk_meta.get("externals", [])}
    external_names = [e["name"] for e in chunk_meta.get("externals", [])]
    live = [(ph, ext) for ph, ext in zip(placeholders, external_names)
            if recorded.get(ext, {}).get("kind", "activation") == "activation"]
    baked = [(ph, ext) for ph, ext in zip(placeholders, external_names)
             if recorded.get(ext, {}).get("kind") in ("parameter", "buffer")]

    lines = [f"def section_{index}(P, {', '.join('v_' + ext for _ph, ext in live)}):"]
    lines.append(f"    kernel = _KERNELS[{payload_sig(chunk_meta)!r}]")
    live_sides = []
    for ph, ext in live:
        var = f"v_{ext}"
        if ph == a_root:
            lines.append(f"    a = {var}.view(-1, {var}.shape[-1])" if ph in collapse
                         else f"    a = {var}")
        else:
            # Activation side operand (e.g. the residual element operand):
            # bound here, padded with A below.
            if ph in collapse:
                lines.append(f"    s_{ph} = {var}.view(-1, {var}.shape[-1])")
            else:
                lines.append(f"    s_{ph} = {var}.view(1, -1) if {var}.dim() == 1 else {var}")
            live_sides.append(ph)
    for ph, ext in baked:
        role = "b" if ph == b_root else f"s_{ph}"
        lines.append(f"    {role} = P[{(str(index) + ':' + ph)!r}]")
    lines += [
        "    rows = a.shape[0]",
        "    padded = (rows + TM - 1) // TM * TM",
        "    if padded != rows:",
        f"        buffer = _PAD.setdefault(({index}, 'a', padded), a.new_zeros((padded, a.shape[1])))",
        "        buffer[:rows].copy_(a)",
        "        a = buffer",
    ]
    for ph in live_sides:
        lines += [
            f"    if padded != rows and s_{ph}.dim() == 2 and s_{ph}.shape[0] == rows:",
            f"        buffer = _PAD.setdefault(({index}, {ph!r}, padded), s_{ph}.new_zeros((padded, s_{ph}.shape[1])))",
            f"        buffer[:rows].copy_(s_{ph})",
            f"        s_{ph} = buffer",
        ]
    lines += [
        "    n = b.shape[1]",
        "    out = torch.empty((padded, n), device=a.device, dtype=" +
        f"torch.{payload.get('out_dtype', 'bfloat16')})",
        "    args = []",
    ]
    for ph in placeholders:
        if ph == a_root:
            lines.append("    args.append(a)")
        elif ph == b_root:
            lines.append("    args.append(b)")
        else:
            lines.append(f"    args.append(s_{ph})")
    lines += [
        "    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,",
        "              tuple(args) + (out, TM, TN, TK))",
        "    result = out[:rows].contiguous()",
    ]
    if alias_tail:
        tail_vars = {}
        for step in alias_tail:
            args = step["args"]
            sizes = [int(v) for v in args[1]]
            strides = [int(v) for v in args[2]]
            offset = int(args[3]) if len(args) > 3 else 0
            tail_vars[step["name"]] = True
            lines.append(f"    t_{step['name']} = torch.as_strided(result, {sizes}, {strides}, {offset})")
        returns = []
        steps = payload["steps"]
        for name, shape in zip(outputs, output_shapes):
            root = name
            seen = set()
            while root in steps and steps[root].get("prim") == "identity" and root not in seen:
                seen.add(root)
                if f"t_{root}" in [f"t_{k}" for k in tail_vars]:
                    break
                root = steps[root]["from"]
            source = f"t_{root}" if root in tail_vars else "result"
            returns.append(f"{source}.reshape({list(shape)})" if shape else source)
        lines.append(f"    return {', '.join(returns)}")
    else:
        name, shape = (outputs[0], output_shapes[0]) if outputs else (None, None)
        lines.append(f"    return result.view({list(shape)})" if shape else "    return result")
    return "\n".join(lines)


def payload_sig(chunk_meta: dict) -> str:
    return chunk_meta["sig"]


def emit_program(ledger_path: Path, out_dir: Path) -> tuple:
    import timm

    ledger = json.loads(ledger_path.read_text())
    model_name = ledger["model"]
    dtype = ledger.get("example_dtype", "float32")
    torch.manual_seed(0)
    model = timm.create_model(model_name, pretrained=False).eval()
    if dtype != "float32":
        model = model.to(getattr(torch, dtype))
    example = torch.randn(ledger.get("example_batch", 2), *model.default_cfg["input_size"],
                          dtype=getattr(torch, dtype))
    exported, export_error = attempt(lambda: torch.export.export(model, (example,)))
    if export_error is not None:
        return None, f"export: {export_error}"
    gm = exported.graph_module
    index = fx_index(gm)
    kernel_root = next((a for a in ledger_path.resolve().parents if (a / "figures").exists()),
                       Path("."))
    sites, sites_error = claimed_chunks(ledger, index)
    if sites_error is not None:
        return None, sites_error

    section_functions, sigs = [], []
    site_of = {}      # last-node name -> site index
    chunk_nodes_of = {}
    payload_of = {}
    for site_id, (chunk_meta, chunk) in enumerate(sites):
        kernel_path = Path(chunk_meta["kernel"])
        if not kernel_path.is_absolute() and not kernel_path.exists():
            kernel_path = kernel_root / kernel_path
        payload = (_signature_of(kernel_path) or {}).get("program")
        if payload is None:
            return None, f"kernel_not_self_describing: {kernel_path}"
        section_functions.append(render_section_function(site_id, chunk_meta, payload))
        sigs.append(chunk_meta["sig"])
        site_of[chunk[-1].name] = site_id
        chunk_nodes_of[site_id] = chunk
        payload_of[site_id] = (chunk_meta, payload)

    # Forward body: reference ops verbatim; claimed chunks become calls.
    in_some_chunk = {n.name for _m, c in sites for n in c}
    param_kind = {}
    for spec in exported.graph_signature.input_specs:
        arg = getattr(spec.arg, "name", None)
        if arg is not None:
            param_kind[arg] = (str(spec.kind).split(".")[-1].lower(), spec.target)
    body = ["def forward(P, x):"]
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            kind, target = param_kind.get(node.name, ("user_input", None))
            body.append(f"    v_{node.name} = x" if kind == "user_input"
                        else f"    v_{node.name} = P[{target!r}]")
        elif node.op == "call_function":
            if node.name in in_some_chunk:
                site_id = site_of.get(node.name)
                if site_id is None:
                    continue  # interior node: consumed by its section call
                chunk_meta, payload = payload_of[site_id]
                chunk = chunk_nodes_of[site_id]
                in_chunk = set(chunk)
                boundary = [n.name for n in chunk if any(u not in in_chunk for u in n.users)] \
                    or [chunk[-1].name]
                _replay, external, _err = segment_callable(chunk, gm.graph)
                recorded = {e["name"]: e for e in chunk_meta.get("externals", [])}
                live = [e.name for e in external
                        if recorded.get(e.name, {}).get("kind", "activation") == "activation"]
                call = f"section_{site_id}(P, {', '.join('v_' + n for n in live)})"
                if len(boundary) == 1:
                    body.append(f"    v_{boundary[0]} = {call}")
                else:
                    body.append(f"    {', '.join('v_' + n for n in boundary)} = {call}")
            else:
                args = ", ".join(_render_arg(a) for a in node.args)
                kwargs = "".join(f", {k}={_render_arg(v)}" for k, v in node.kwargs.items())
                body.append(f"    v_{node.name} = {_render_target(node.target)}({args}{kwargs})")
        elif node.op == "output":
            result = node.args[0]
            names = [f"v_{r.name}" for r in (result if isinstance(result, (tuple, list)) else [result])
                     if hasattr(r, "name")]
            body.append(f"    return {names[0] if len(names) == 1 else ', '.join(names)}")

    # build(): bind weights, orient each kernel's B once, stash by site.
    bind = ["def build(model, device=\"cuda\"):",
            "    state = dict(model.state_dict())",
            "    P = {}",
            "    for k, v in state.items():",
            "        P[k] = v.to(device)"]
    for site_id, (chunk_meta, payload) in payload_of.items():
        a_root, b_root, _sides = payload["roles"]
        recorded = {e["name"]: e for e in chunk_meta.get("externals", [])}
        externals = [e["name"] for e in chunk_meta.get("externals", [])]
        for ph, ext in zip(payload["placeholders"], externals):
            spec = recorded.get(ext, {})
            if spec.get("kind") not in ("parameter", "buffer"):
                continue
            fqn = spec.get("fqn")
            dt = dict(zip(payload["placeholders"], payload["dtypes"])).get(ph, "bfloat16")
            expr = f"state[{fqn!r}].to(device, torch.{dt})"
            if ph == b_root and payload.get("bake_transpose_b"):
                expr += ".t().contiguous()"
            elif len(spec.get("shape", [])) == 1:
                expr += ".view(1, -1)"
            bind.append(f"    P[{(str(site_id) + ':' + ph)!r}] = {expr}")
    bind.append("    return lambda x: forward(P, x)")

    kernels_line = "_KERNELS = {" + ", ".join(f"{s!r}: _kernel({s!r})" for s in sorted(set(sigs))) + "}"
    source = "\n\n".join([HEADER, kernels_line, "_PAD = {}"]
                         + section_functions + ["\n".join(body), "\n".join(bind)]) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "__init__.py").touch()
    out_path = out_dir / f"prime_{model_name}.py"
    out_path.write_text(source)
    return out_path, None


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("emission_ledger")
    parser.add_argument("out_dir")
    arguments = parser.parse_args()
    path, error = emit_program(Path(arguments.emission_ledger), Path(arguments.out_dir))
    print(error if error else f"program' emitted -> {path}")


if __name__ == "__main__":
    main()
