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
treat them as opaque, shape-correct calls; their numerics delegate to
``cutile_kernels`` (the single format/kernel authority). Certified sites
that fail eligibility (unresolvable weights, dim misfits, AI-gate vetoes)
are counted in the report's ``skipped`` and named in ``skip_reasons``;
``make_typed_backend`` returns ``(backend, reports)`` — one report per
compiled graph — and ``merged_report(reports)`` sums them.
"""

from __future__ import annotations

from pathlib import Path

import torch

from cutile_kernels import (  # single authority for tile/format numerics
    FP8_ACT_EPS,
    FP8_MAX,
    FP8_RUNGS,
    cutile_linear_gelu_forward,
    tile_epilogue_forward,
    fp8_rowwise_forward,
    quantize_rowwise_fp8,
    tile_eligible,
)
from inductor_counterfactual import FILE_LINE, ai_pays, site_location
from tile_synthesis import classify_op, load_kernel, write_kernel

# AOT dump target for FX-time synthesized kernels (content-addressed; the
# region former pre-populates the same directory from static regions).
import os as _os
from pathlib import Path as _Path

KERNEL_DIR = _Path(_os.environ.get("TILE_KERNEL_DIR", "runs/tile_kernels"))

# Baked constants (quantized weights, scales, transposed weights) live in a
# process registry referenced by index: dynamo-produced GraphModules reject
# post-hoc attributes ("not found in param_name_to_source"), a registry op
# does not touch the module at all.
CONSTANTS: list[torch.Tensor] = []
EPILOGUE_KERNELS: list = []  # loaded synthesized @ct.kernel objects, indexed by rewrite


def reset_constants() -> None:
    """Release baked constants. Callers must have invalidated every compiled
    graph holding fetch_const indices (torch._dynamo.reset) first."""

    CONSTANTS.clear()
    EPILOGUE_KERNELS.clear()

_REGISTERED = False


def _ensure_ops() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    @torch.library.custom_op("typed_lowering::fp8_linear", mutates_args=())
    def fp8_linear(x: torch.Tensor, w8: torch.Tensor, wscale: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        return fp8_rowwise_forward(x, w8, wscale, bias)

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
        sa = (a2.abs().amax(dim=1, keepdim=True).clamp(min=FP8_ACT_EPS).float() / FP8_MAX)
        sb = (b.abs().amax(dim=0, keepdim=True).clamp(min=FP8_ACT_EPS).float() / FP8_MAX)
        qa = (a2 / sa.to(a.dtype)).to(torch.float8_e4m3fn)
        qb = (b / sb.to(b.dtype)).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(qa, qb, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        return out.to(a.dtype)

    @fp8_matmul.register_fake
    def _(a, b):
        return a.new_empty(*a.shape[:-1], b.shape[-1])

    @torch.library.custom_op("typed_lowering::linear_gelu", mutates_args=())
    def linear_gelu(x: torch.Tensor, weight_t: torch.Tensor, bias2d: torch.Tensor) -> torch.Tensor:
        return cutile_linear_gelu_forward(x, weight_t, bias2d)

    @linear_gelu.register_fake
    def _(x, weight_t, bias2d):
        return x.new_empty(*x.shape[:-1], weight_t.shape[1])

    @torch.library.custom_op("typed_lowering::tile_epilogue", mutates_args=())
    def tile_epilogue(x: torch.Tensor, weight_t: torch.Tensor, bias2d: torch.Tensor | None, kernel_index: int) -> torch.Tensor:
        return tile_epilogue_forward(x, weight_t, bias2d, EPILOGUE_KERNELS[kernel_index])

    @tile_epilogue.register_fake
    def _(x, weight_t, bias2d, kernel_index):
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
    for entry in plan.get("plan", []):
        if entry.get("rung") in FP8_RUNGS:
            fp8_sites.add(site_location(entry["site"]))
    for chain in plan.get("fused_chains", []):
        if chain.get("activation") in ("gelu", "quickgelu") and "site" in chain:
            chain_sites.add(site_location(chain["site"]))
    return fp8_sites, chain_sites


def _node_location(node) -> list[tuple[str, str]] | None:
    trace = node.meta.get("stack_trace") or ""
    matches = FILE_LINE.findall(trace)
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
    return value (direct style), not a side effect. Every certified site
    the pass declines is counted in ``report["skipped"]`` and named in
    ``report["skip_reasons"]``. ``_ensure_ops()`` must have run;
    ``make_typed_backend`` handles that.
    """

    fp8_sites, chain_sites = _site_index(plan)
    report = {"fp8_linear": 0, "fp8_matmul": 0, "tile_epilogue": 0, "skipped": 0, "skip_reasons": []}

    def skip(reason: str) -> None:
        report["skipped"] += 1
        report["skip_reasons"].append(reason)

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
            fp8_certified = _matches(node, fp8_sites)
            chain_certified = _matches(node, chain_sites)
            if weight is None:
                if fp8_certified or chain_certified:
                    skip(f"{node.name}: unresolvable weight")
                continue
            # Region formation at FX level: walk the maximal sole-consumer
            # POINTWISE chain (classified by tile_synthesis's total op map,
            # never an activation name list) and synthesize its epilogue
            # kernel. Rejections are named in skip_reasons — the FX-time
            # half of the region dump's reject-and-log contract.
            chain_ops: list[str] = []
            chain_nodes: list = []
            cursor = node
            while True:
                users = list(cursor.users)
                if len(users) != 1 or users[0].op not in ("call_function", "call_method"):
                    break
                candidate = users[0]
                key, _reason = classify_op(_target_name(candidate))
                if key is None:
                    break
                # Parameterized-pointwise guard: our expressions encode the
                # DEFAULT parameterization (leaky_relu slope 0.01, elu alpha
                # 1.0, ...). A call carrying extra positional args or
                # non-benign kwargs is a different function — stop the walk
                # rather than miscompile-and-rollback.
                extra_args = list(candidate.args[1:])
                kwargs = dict(candidate.kwargs)
                approximate = kwargs.pop("approximate", None)
                kwargs.pop("inplace", None)
                if extra_args or kwargs:
                    break
                if approximate == "tanh" and key == "gelu":
                    key = "gelu_tanh"
                elif approximate not in (None, "none"):
                    break
                cursor = candidate
                chain_ops.append(key)
                chain_nodes.append(cursor)
            if use_cutile and chain_certified:
                eligible = tile_eligible(int(weight.shape[1]), int(weight.shape[0]))
                if chain_ops and eligible:
                    kernel_path, sig, synth_error = write_kernel(
                        tuple(chain_ops), bias is not None, KERNEL_DIR
                    )
                    kernel, load_error = (None, synth_error)
                    if kernel_path is not None:
                        kernel, load_error = load_kernel(kernel_path)
                    if kernel is not None:
                        EPILOGUE_KERNELS.append(kernel)
                        kernel_index = len(EPILOGUE_KERNELS) - 1
                        wt = add_constant(weight.detach().t().contiguous().to(torch.bfloat16).cuda())
                        with graph.inserting_before(node):
                            wt_node = graph.call_function(torch.ops.typed_lowering.fetch_const.default, (wt,))
                            if bias is not None:
                                b2 = add_constant(bias.detach().reshape(1, -1).contiguous().to(torch.bfloat16).cuda())
                                b2_node = graph.call_function(torch.ops.typed_lowering.fetch_const.default, (b2,))
                            else:
                                b2_node = None
                            fused = graph.call_function(
                                torch.ops.typed_lowering.tile_epilogue.default,
                                (node.args[0], wt_node, b2_node, kernel_index),
                            )
                        terminal = chain_nodes[-1]
                        terminal.replace_all_uses_with(fused)
                        for dead in reversed(chain_nodes):
                            graph.erase_node(dead)
                        graph.erase_node(node)
                        report["tile_epilogue"] += 1
                        continue
                    skip(f"{node.name}: epilogue ({','.join(chain_ops)}) synthesis/load failed: {load_error}")
                elif not chain_ops:
                    consumer = list(node.users)
                    detail = _target_name(consumer[0]) if len(consumer) == 1 else f"{len(consumer)} consumers"
                    skip(f"{node.name}: chain site without a sole pointwise consumer ({detail})")
                elif not eligible:
                    skip(f"{node.name}: chain site tile-ineligible ({int(weight.shape[1])}x{int(weight.shape[0])})")
                else:
                    skip(f"{node.name}: dim misfit (in={int(weight.shape[1])}, out={int(weight.shape[0])} not tile-divisible)")
            if fp8_certified:
                if weight.shape[1] % 16 != 0 or weight.shape[0] % 16 != 0:
                    skip(f"{node.name}: dim misfit (weight {tuple(weight.shape)} not 16-aligned for _scaled_mm)")
                    continue
                # Shape-based arithmetic-intensity gate: fp8 halves compute;
                # it can only pay where the GEMM is compute-bound with margin
                # (inductor_counterfactual.ai_pays, RIDGE_MARGIN x bf16 ridge).
                meta = node.args[0].meta.get("example_value", None) if hasattr(node.args[0], "meta") else None
                if meta is None or not hasattr(meta, "shape"):
                    skip(f"{node.name}: no example_value shape for the AI gate")
                    continue
                m = 1
                for d in meta.shape[:-1]:
                    m *= int(d)
                k = int(weight.shape[1])
                n = int(weight.shape[0])
                if not ai_pays(m, k, n):
                    # authorized site vetoed by shape gate: recorded, not silent
                    skip(f"{node.name}: ai-gate veto (m={m}, k={k}, n={n} memory-bound)")
                    continue
                w8_tensor, scale = quantize_rowwise_fp8(weight)
                w8 = add_constant(w8_tensor.cuda())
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
    """Sum rewrite/skip counts and concatenate skip reasons across a
    model's compiled graphs."""

    merged = {"fp8_linear": 0, "fp8_matmul": 0, "tile_epilogue": 0, "skipped": 0, "skip_reasons": []}
    for report in reports:
        for key, count in report.items():
            merged[key] = merged.get(key, 0) + count
    return merged
