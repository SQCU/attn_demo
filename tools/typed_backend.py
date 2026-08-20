"""A torch.compile backend: plan-driven typed rewrites, then Inductor.

``typed_backend(plan)`` returns a backend usable as
``torch.compile(model, backend=typed_backend(plan))`` — the apples-to-
apples comparison target against ``backend="inductor"``: identical entry
API, identical capture; the difference is a graph-rewrite pass driven by
the inferred precision/fusion plan before Inductor compiles the rest.

Rewrites (all conditional on the plan's certified sites, matched by the
FX node's stack trace file+line):

* ``F.linear`` at an ``fp8_e4m3``/``nvfp4``-certified site → weights
  pre-quantized once into rowwise-scaled e4m3 buffers on the GraphModule;
  the node becomes ``typed_lowering::fp8_linear`` (dynamic rowwise
  activation scales, fp32 accumulation).
* ``matmul``/``@`` at a certified site → ``typed_lowering::fp8_matmul``
  (dynamic scales both sides).
* ``F.linear`` whose sole consumer is a GELU at a chain-certified site →
  ``typed_lowering::linear_gelu`` (single cuTile region kernel: GEMM +
  bias + tanh-GELU epilogue), consuming the GELU node.

Custom ops are registered with fake impls so both dynamo and Inductor
treat them as opaque, shape-correct calls. Sites that fail eligibility
(dims not tile-divisible, missing weights) are skipped and counted;
the returned backend records what it rewrote in ``backend.report``.
"""

from __future__ import annotations

import operator
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from cutile_kernels import FP8_MAX, TM, TN, TK  # single authority
from inductor_counterfactual import BF16_RIDGE_FLOPS_PER_BYTE

# Baked constants (quantized weights, scales, transposed weights) live in a
# process registry referenced by index: dynamo-produced GraphModules reject
# post-hoc attributes ("not found in param_name_to_source"), a registry op
# does not touch the module at all.
CONSTANTS: list[torch.Tensor] = []


def reset_constants() -> None:
    """Release baked constants. Callers must have invalidated every compiled
    graph holding fetch_const indices (torch._dynamo.reset) first."""

    CONSTANTS.clear()

_REGISTERED = False
_CUTILE = None


def _ensure_ops() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    @torch.library.custom_op("typed_lowering::fp8_linear", mutates_args=())
    def fp8_linear(x: torch.Tensor, w8: torch.Tensor, wscale: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        amax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-6).float()
        scale = amax / FP8_MAX
        quant = (flat / scale.to(flat.dtype)).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            quant, w8.t(), scale_a=scale, scale_b=wscale.t(),
            out_dtype=x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
        )
        if bias is not None:
            out = out + bias
        return out.reshape(*shape[:-1], w8.shape[0]).to(x.dtype)

    @fp8_linear.register_fake
    def _(x, w8, wscale, bias):
        return x.new_empty(*x.shape[:-1], w8.shape[0])

    @torch.library.custom_op("typed_lowering::fp8_matmul", mutates_args=())
    def fp8_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a2 = a.reshape(-1, a.shape[-1])
        b2 = b.reshape(-1, b.shape[-1]) if b.dim() > 2 else b
        # batched fall-back: only 2D contractions take the fp8 path
        if a.dim() != 2 or b.dim() != 2:
            return a @ b
        sa = (a2.abs().amax(dim=1, keepdim=True).clamp(min=1e-6).float() / FP8_MAX)
        sb = (b.abs().amax(dim=0, keepdim=True).clamp(min=1e-6).float() / FP8_MAX)
        qa = (a2 / sa.to(a.dtype)).to(torch.float8_e4m3fn)
        qb = (b / sb.to(b.dtype)).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(qa, qb, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        return out.to(a.dtype)

    @fp8_matmul.register_fake
    def _(a, b):
        return a.new_empty(*a.shape[:-1], b.shape[-1])

    @torch.library.custom_op("typed_lowering::linear_gelu", mutates_args=())
    def linear_gelu(x: torch.Tensor, weight_t: torch.Tensor, bias2d: torch.Tensor) -> torch.Tensor:
        global _CUTILE
        if _CUTILE is None:
            import cuda.tile as ct
            from cutile_kernels import gemm_bias_gelu

            _CUTILE = (ct, gemm_bias_gelu)
        ct, kernel = _CUTILE
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).to(torch.bfloat16)
        rows = flat.shape[0]
        padded = (rows + TM - 1) // TM * TM
        if padded != rows:
            buffer = flat.new_zeros((padded, flat.shape[1]))
            buffer[:rows] = flat
            flat = buffer
        out_features = weight_t.shape[1]
        out = torch.empty((padded, out_features), device=flat.device, dtype=torch.bfloat16)
        grid = (padded // TM, out_features // TN, 1)
        ct.launch(torch.cuda.current_stream(), grid, kernel, (flat, weight_t, bias2d, out, TM, TN, TK))
        return out[:rows].reshape(*shape[:-1], out_features).to(x.dtype)

    @linear_gelu.register_fake
    def _(x, weight_t, bias2d):
        return x.new_empty(*x.shape[:-1], weight_t.shape[1])

    @torch.library.custom_op("typed_lowering::fetch_const", mutates_args=())
    def fetch_const(index: int) -> torch.Tensor:
        return CONSTANTS[index]

    @fetch_const.register_fake
    def _(index):
        real = CONSTANTS[index]
        return torch.empty(real.shape, dtype=real.dtype, device=real.device)


def _target_name(node) -> str:
    return getattr(node.target, "__name__", str(node.target))


def _site_index(plan: dict):
    fp8_sites, chain_sites = set(), set()

    def location(site: str):
        function, _, line = site.rpartition("@")
        module = function.split(":")[0]
        return (module.replace(".", "/") + ".py", line)

    for entry in plan.get("plan", []):
        if entry.get("rung") in ("fp8_e4m3", "nvfp4"):
            fp8_sites.add(location(entry["site"]))
    for chain in plan.get("fused_chains", []):
        if chain.get("activation") in ("gelu", "quickgelu") and "site" in chain:
            chain_sites.add(location(chain["site"]))
    return fp8_sites, chain_sites


def _node_location(node) -> tuple[str, str] | None:
    trace = node.meta.get("stack_trace") or ""
    matches = re.findall(r'File "([^"]+)", line (\d+)', trace)
    return [(Path(f).as_posix(), l) for f, l in matches] if matches else None


def _matches(node, sites) -> bool:
    locations = _node_location(node)
    if not locations:
        return False
    for file_path, line in locations:
        for site_file, site_line in sites:
            if file_path.endswith(site_file) and line == site_line:
                return True
    return False


def _resolve_tensor(gm, node, placeholder_values):
    """Real tensor behind a get_attr or placeholder node, else None."""

    if node is None:
        return None
    if getattr(node, "op", None) == "get_attr":
        try:
            return gm.get_parameter(node.target)
        except AttributeError:
            try:
                return gm.get_buffer(node.target)
            except AttributeError:
                return getattr(gm, node.target, None)
    if getattr(node, "op", None) == "placeholder":
        value = placeholder_values.get(node.name)
        if value is not None and type(value).__name__ != "FakeTensor":
            return value
    return None


def rewrite_graph(gm: torch.fx.GraphModule, example_inputs, plan: dict, use_cutile: bool = True):
    """Plan-driven FX rewrite: pure function of its arguments.

    Returns ``(compiled_callable, report)`` — the report is part of the
    return value (direct style), not a side effect. ``_ensure_ops()``
    must have run; ``make_typed_backend`` handles that.
    """

    fp8_sites, chain_sites = _site_index(plan)
    report = {"fp8_linear": 0, "fp8_matmul": 0, "linear_gelu": 0, "skipped": 0}
    if True:
        graph = gm.graph
        placeholders = [n for n in graph.nodes if n.op == "placeholder"]
        placeholder_values = {
            n.name: v for n, v in zip(placeholders, example_inputs)
            if isinstance(v, torch.Tensor)
        }
        def add_constant(tensor: torch.Tensor) -> int:
            CONSTANTS.append(tensor)
            return len(CONSTANTS) - 1

        for node in list(graph.nodes):
            if node.op != "call_function":
                continue
            name = _target_name(node)
            if name == "linear":
                weight = _resolve_tensor(gm, node.args[1] if len(node.args) > 1 else node.kwargs.get("weight"), placeholder_values)
                bias_node = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
                bias = _resolve_tensor(gm, bias_node, placeholder_values) if bias_node is not None else None
                if weight is None:
                    if _matches(node, fp8_sites) or _matches(node, chain_sites):
                        report["skipped"] += 1
                    continue
                users = list(node.users)
                chain_hit = (
                    use_cutile
                    and _matches(node, chain_sites)
                    and len(users) == 1
                    and users[0].op == "call_function"
                    and _target_name(users[0]) == "gelu"
                    and weight.shape[1] % TK == 0
                    and weight.shape[0] % TN == 0
                    and bias is not None
                )
                if chain_hit:
                    gelu_node = users[0]
                    wt = add_constant(weight.detach().t().contiguous().to(torch.bfloat16).cuda())
                    b2 = add_constant(bias.detach().reshape(1, -1).contiguous().to(torch.bfloat16).cuda())
                    with graph.inserting_before(node):
                        wt_node = graph.call_function(torch.ops.typed_lowering.fetch_const.default, (wt,))
                        b2_node = graph.call_function(torch.ops.typed_lowering.fetch_const.default, (b2,))
                        fused = graph.call_function(
                            torch.ops.typed_lowering.linear_gelu.default,
                            (node.args[0], wt_node, b2_node),
                        )
                    gelu_node.replace_all_uses_with(fused)
                    graph.erase_node(gelu_node)
                    graph.erase_node(node)
                    report["linear_gelu"] += 1
                    continue
                def _ai_gate() -> bool:
                    # Shape-based arithmetic-intensity gate: fp8 halves
                    # compute; it can only pay where the GEMM is
                    # compute-bound with margin (AI > 2x bf16 ridge).
                    meta = node.args[0].meta.get("example_value", None) if hasattr(node.args[0], "meta") else None
                    if meta is None or not hasattr(meta, "shape"):
                        return False
                    m = 1
                    for d in meta.shape[:-1]:
                        m *= int(d)
                    k = int(weight.shape[1])
                    n = int(weight.shape[0])
                    intensity = (m * k * n) / max(m * k + k * n + m * n, 1)
                    return intensity > 2 * BF16_RIDGE_FLOPS_PER_BYTE

                fp8_site_hit = _matches(node, fp8_sites) and weight.shape[1] % 16 == 0 and weight.shape[0] % 16 == 0
                if fp8_site_hit and not _ai_gate():
                    report["skipped"] += 1  # authorized site vetoed by shape gate: recorded, not silent
                if fp8_site_hit and _ai_gate():
                    amax = weight.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-8).float()
                    scale = amax / FP8_MAX
                    w8 = add_constant((weight.detach() / scale).to(torch.float8_e4m3fn).cuda())
                    ws = add_constant(scale.cuda())
                    with graph.inserting_before(node):
                        w8_node = graph.call_function(torch.ops.typed_lowering.fetch_const.default, (w8,))
                        ws_node = graph.call_function(torch.ops.typed_lowering.fetch_const.default, (ws,))
                        replaced = graph.call_function(
                            torch.ops.typed_lowering.fp8_linear.default,
                            (node.args[0], w8_node, ws_node, bias_node),
                        )
                    node.replace_all_uses_with(replaced)
                    graph.erase_node(node)
                    report["fp8_linear"] += 1
                    continue
            elif name == "matmul" and _matches(node, fp8_sites):
                with graph.inserting_before(node):
                    replaced = graph.call_function(
                        torch.ops.typed_lowering.fp8_matmul.default,
                        (node.args[0], node.args[1]),
                    )
                node.replace_all_uses_with(replaced)
                graph.erase_node(node)
                report["fp8_matmul"] += 1
        graph.lint()
        gm.recompile()
        from torch._inductor.compile_fx import compile_fx

        return compile_fx(gm, example_inputs), report


def make_typed_backend(plan: dict, use_cutile: bool = True):
    """Adapt ``rewrite_graph`` to torch.compile's imposed backend boundary.

    torch.compile demands a callback ``(gm, example_inputs) -> callable``;
    this is the one thin adapter at that boundary. Returns
    ``(backend_fn, reports)`` — the reports list is the declared channel,
    one report appended per compiled graph (graph breaks yield several).
    Nothing is attached to the function object.
    """

    _ensure_ops()
    reports: list[dict] = []

    def backend(gm: torch.fx.GraphModule, example_inputs):
        compiled, report = rewrite_graph(gm, example_inputs, plan, use_cutile)
        reports.append(report)
        return compiled

    return backend, reports


def merged_report(reports: list[dict]) -> dict:
    """Sum rewrite counts across a model's compiled graphs."""

    merged = {"fp8_linear": 0, "fp8_matmul": 0, "linear_gelu": 0, "skipped": 0}
    for report in reports:
        for key, count in report.items():
            merged[key] = merged.get(key, 0) + count
    return merged
