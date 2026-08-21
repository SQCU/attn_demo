"""A torch.compile backend: plan-driven typed rewrites, then Inductor.

``make_typed_backend(plan, evidence)`` returns a backend usable as
``torch.compile(model, backend=backend)`` — the apples-to-apples
comparison target against ``backend="inductor"``: identical entry API,
identical capture; the difference is a graph-rewrite pass driven by the
inferred precision/fusion plan before Inductor compiles the rest.

Architecture (the composition-census restructure):

* RECOGNIZERS, not spelling branches. A certified FX node is recognized
  into a ``ContractionSite`` value by ``recognize_linear`` /
  ``recognize_conv1x1`` / ``recognize_matmul2d`` — each returns a site
  or a named reason; the lowering ladder is written ONCE over the site
  value, so every gate and diagnostic applies to every spelling. A
  certified node that no recognizer accepts emits a decision record
  (outcome ``inapplicable``, reason ``no_recognizer``) instead of
  vanishing. ``recognize_matmul2d`` requires 2D operands at REWRITE
  time; the old silent runtime bf16 fallback inside the matmul op is
  deleted — a lowering either fires for all calls or declines with a
  recorded reason.
* Chains are DERIVED, not declared: the walk absorbs sole-consumer
  successors while ``lowering_semantics.trace_semantics`` (torch's own
  ``Tag.pointwise`` + decomposition tables, with the node's actual
  call-site constants folded in) classifies them pointwise. No alias
  maps, no parameterized-op guard; the chain boundary carries the op
  and reason that ended it.
* Decisions are RECORDS: every candidate mechanism (``vendor``,
  ``tile``, ``fp8``) is evaluated at every site; selection is
  first-applicable in ``PREFERENCE``; chosen, displaced, and declined
  alternatives ALL land in ``report["decisions"]`` as ``{site,
  plan_rung, kind, mechanism, outcome: fired|declined|inapplicable,
  reason_code, basis}`` records keyed by the certified plan SITE (never
  the graph-local node name). Reason codes follow the ``code: detail``
  grammar. Counters are DERIVED views (``derive_counters``), never
  primary state; ``merged_report`` concatenates decisions and
  re-derives.
* Evidence is a VALUE: ``lowering_evidence.load_evidence`` runs once at
  the harness boundary; the resulting ``Evidence`` is REQUIRED here
  (vendor rows, proven intrinsics, kernel store) and its identity is
  stamped into every report. Nothing in this module discovers files,
  reads env vars, or caches evidence.

Custom ops are registered with fake impls so both dynamo and Inductor
treat them as opaque, shape-correct calls; their numerics delegate to
``cutile_kernels`` (the single format/kernel authority). Three
layout-parameterized contraction ops — ``fp8_contract``,
``tile_contract``, ``vendor_contract``, layout 0='2d', 1='nchw1x1',
adapters inside the op impls — replace the old per-spelling op pairs;
``fp8_matmul`` keeps the dynamic-B two-operand path. Baked constants
live in the blessed ``CONSTANTS``/``EPILOGUE_KERNELS`` registries
(``reset_constants`` after ``torch._dynamo.reset``, exactly as before).
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch
from torch._inductor.compile_fx import compile_fx

from cutile_kernels import (  # single authority for tile/format numerics
    FP8_RUNGS,
    fp8_rowwise_forward,
    quantize_rowwise_act,
    quantize_rowwise_fp8,
    tile_eligible,
    tile_epilogue_forward,
)
from inductor_counterfactual import FILE_LINE, ai_pays, site_location
from lowering_evidence import VENDOR_FLAG, Evidence
from lowering_semantics import semantics_signature, trace_semantics
from tile_synthesis import load_kernel, write_kernel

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


def _add_constant(tensor: torch.Tensor) -> int:
    CONSTANTS.append(tensor)
    return len(CONSTANTS) - 1


# The two graph-side layouts a contraction site can arrive in; the int
# code is what the custom ops take (adapters live inside the op impls).
LAYOUT_CODE = {"2d": 0, "nchw1x1": 1, "patchify": 2}

# The declared lowering preference. Selection is first-applicable in this
# order; vendor/tile applicability already requires chain certification
# while fp8 requires fp8 certification, so fp8 remains the independent
# fallback when a chain candidate declines (the certifications are
# orthogonal). Displaced alternatives are recorded, never silent.
PREFERENCE = ("vendor", "tile", "fp8")


_REGISTERED = False


def _nchw_rows(x):
    """NCHW -> (rows, (n, h, w)): flatten a 1x1-conv input to GEMM rows."""

    n, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).reshape(-1, c), (n, h, w)


def _rows_nchw(rows, dims, n_features: int):
    """GEMM rows -> NCHW with ``n_features`` channels (contiguous)."""

    n, h, w = dims
    return rows.reshape(n, h, w, n_features).permute(0, 3, 1, 2).contiguous()


def _patch_rows(x, patch: int):
    """Space-to-depth: stride==kernel conv input -> GEMM rows. The
    bijection half of the algebra's patchify decomposition — a pure
    relabeling, never a windowed compute."""

    n, c, h, w = x.shape
    hp, wp = h // patch, w // patch
    rows = x.reshape(n, c, hp, patch, wp, patch).permute(0, 2, 4, 1, 3, 5).reshape(n * hp * wp, c * patch * patch)
    return rows, (n, hp, wp)


def _rows_patch(rows, dims, n_features: int):
    n, hp, wp = dims
    return rows.reshape(n, hp, wp, n_features).permute(0, 3, 1, 2).contiguous()


def _contract_fake(x, n_features: int, layout: int, patch: int = 0):
    """The ONE fake per layout axis (census: eight hand-copied fakes):
    rows keep leading dims and swap the last; nchw1x1 keeps N,H,W and
    swaps the channel count."""

    if layout == 1:
        return x.new_empty(x.shape[0], n_features, x.shape[2], x.shape[3])
    if layout == 2:
        return x.new_empty(x.shape[0], n_features, x.shape[2] // patch, x.shape[3] // patch)
    return x.new_empty(*x.shape[:-1], n_features)


def _ensure_ops() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    @torch.library.custom_op("typed_lowering::fp8_contract", mutates_args=())
    def fp8_contract(x: torch.Tensor, w8: torch.Tensor, wscale: torch.Tensor,
                     bias: torch.Tensor | None, layout: int, patch: int) -> torch.Tensor:
        if layout == 1:
            rows, dims = _nchw_rows(x)
            return _rows_nchw(fp8_rowwise_forward(rows, w8, wscale, bias), dims, w8.shape[0])
        if layout == 2:
            rows, dims = _patch_rows(x, patch)
            return _rows_patch(fp8_rowwise_forward(rows, w8, wscale, bias), dims, w8.shape[0])
        return fp8_rowwise_forward(x, w8, wscale, bias)

    @fp8_contract.register_fake
    def _(x, w8, wscale, bias, layout, patch):
        return _contract_fake(x, w8.shape[0], layout, patch)

    @torch.library.custom_op("typed_lowering::tile_contract", mutates_args=())
    def tile_contract(x: torch.Tensor, weight_t: torch.Tensor, bias2d: torch.Tensor | None,
                      kernel_index: int, layout: int, patch: int) -> torch.Tensor:
        if layout == 1:
            rows, dims = _nchw_rows(x)
            out = tile_epilogue_forward(rows, weight_t, bias2d, EPILOGUE_KERNELS[kernel_index])
            return _rows_nchw(out, dims, weight_t.shape[1])
        if layout == 2:
            rows, dims = _patch_rows(x, patch)
            out = tile_epilogue_forward(rows, weight_t, bias2d, EPILOGUE_KERNELS[kernel_index])
            return _rows_patch(out, dims, weight_t.shape[1])
        return tile_epilogue_forward(x, weight_t, bias2d, EPILOGUE_KERNELS[kernel_index])

    @tile_contract.register_fake
    def _(x, weight_t, bias2d, kernel_index, layout, patch):
        return _contract_fake(x, weight_t.shape[1], layout, patch)

    @torch.library.custom_op("typed_lowering::vendor_contract", mutates_args=())
    def vendor_contract(x: torch.Tensor, weight_t: torch.Tensor, bias: torch.Tensor,
                        use_gelu: bool, layout: int, patch: int) -> torch.Tensor:
        # The intersection choice: cuBLASLt's native GEMM epilogue
        # (vendor-grade mainloop AND closed seam) via torch._addmm_activation.
        # Custom ops are opaque to autocast: normalize dtypes like every
        # sibling rung (review CRITICAL: LayerNorm feeds fp32 under
        # autocast; the vendor kernel demands matching operand dtypes).
        if layout == 1:
            rows, dims = _nchw_rows(x)
            out = torch._addmm_activation(bias, rows.to(torch.bfloat16), weight_t, use_gelu=use_gelu)
            return _rows_nchw(out, dims, weight_t.shape[1]).to(x.dtype)
        if layout == 2:
            rows, dims = _patch_rows(x, patch)
            out = torch._addmm_activation(bias, rows.to(torch.bfloat16), weight_t, use_gelu=use_gelu)
            return _rows_patch(out, dims, weight_t.shape[1]).to(x.dtype)
        flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        out = torch._addmm_activation(bias, flat, weight_t, use_gelu=use_gelu)
        return out.reshape(*x.shape[:-1], weight_t.shape[1]).to(x.dtype)

    @vendor_contract.register_fake
    def _(x, weight_t, bias, use_gelu, layout, patch):
        return _contract_fake(x, weight_t.shape[1], layout, patch)

    @torch.library.custom_op("typed_lowering::fp8_matmul", mutates_args=())
    def fp8_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # recognize_matmul2d admits only 2D x 2D contractions at rewrite
        # time — there is deliberately NO runtime fallback here (census:
        # the old bf16 branch executed baseline on every batched matmul
        # while the report counted a fired fp8 rewrite).
        qa, sa = quantize_rowwise_act(a, dim=1)
        qb, sb = quantize_rowwise_act(b, dim=0)
        out = torch._scaled_mm(qa, qb, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        return out.to(a.dtype)

    @fp8_matmul.register_fake
    def _(a, b):
        return a.new_empty(*a.shape[:-1], b.shape[-1])

    @torch.library.custom_op("typed_lowering::fetch_const", mutates_args=())
    def fetch_const(index: int) -> torch.Tensor:
        return CONSTANTS[index]

    @fetch_const.register_fake
    def _(index):
        real = CONSTANTS[index]
        return torch.empty(real.shape, dtype=real.dtype, device=real.device)


def _target_name(node) -> str:
    return getattr(node.target, "__name__", str(node.target))


def _site_index(plan: dict) -> tuple:
    """``(fp8_index, chain_index)``: location -> ``{site, rung}``.

    Chains are certified by the counterfactual's seam economics; the
    CANDIDATE table decides the lowering (vendor / tile / named
    decline). The plan rung rides in the entry so every decision record
    derived from it carries ``plan_rung``.
    """

    fp8_index: dict = {}
    chain_index: dict = {}
    for entry in plan.get("plan", []):
        if entry.get("rung") in FP8_RUNGS and "site" in entry:
            fp8_index[site_location(entry["site"])] = {"site": entry["site"], "rung": entry.get("rung")}
    for chain in plan.get("fused_chains", []):
        if "site" in chain:
            chain_index[site_location(chain["site"])] = {"site": chain["site"], "rung": chain.get("rung")}
    return fp8_index, chain_index


def _node_location(node) -> list[tuple[str, str]] | None:
    trace = node.meta.get("stack_trace") or ""
    matches = FILE_LINE.findall(trace)
    return [(Path(f).as_posix(), l) for f, l in matches] if matches else None


def _match_entry(node, index: dict):
    """The plan entry (``{site, rung}``) whose certified location matches
    this node's stack trace, or None. Same suffix-file + exact-line
    relation as ``inductor_counterfactual._kernels_at`` (census: a
    shared ``site_matches`` authority belongs beside ``site_location``;
    cross-ownership, so the relation is kept verbatim here)."""

    locations = _node_location(node)
    if not locations:
        return None
    for file_path, line in locations:
        for (site_file, site_line), info in index.items():
            if file_path.endswith(site_file) and line == site_line:
                return info
    return None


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


def _example_shape(arg) -> tuple | None:
    """The example_value shape on an FX arg, as ints, or None."""

    meta = getattr(arg, "meta", None)
    if not isinstance(meta, dict):
        return None
    value = meta.get("example_value")
    if value is None or not hasattr(value, "shape"):
        return None
    return tuple(int(d) for d in value.shape)


def _pair(value) -> tuple:
    if isinstance(value, (tuple, list)):
        return tuple(int(v) for v in value)
    return (int(value), int(value))


class ContractionSite(NamedTuple):
    """A recognized contraction, normalized out of its FX spelling.

    ``weight2d`` is the static ``(n, k)`` operand (None marks a
    dynamic-B matmul); ``m`` is the recognizer-computed row count from
    example_value (None when shape evidence is missing — kept distinct
    from an economic veto); ``layout`` is '2d' or 'nchw1x1'.
    """

    node: object
    x_arg: object
    weight2d: object
    bias: object
    bias_node: object
    m: object
    k: int
    n: int
    layout: str
    fp8_certified: bool
    chain_certified: bool
    patch: int = 0     # patchify layout: stride==kernel space-to-depth size
    b: int = 1         # batched layout: leading batch extent


def recognize_linear(gm, node, placeholder_values, fp8_certified, chain_certified):
    """``(site, None)`` | ``(None, reason)`` | ``(None, None)`` = not this spelling."""

    if _target_name(node) != "linear":
        return None, None
    weight = _resolve_tensor(gm, node.args[1] if len(node.args) > 1 else node.kwargs.get("weight"), placeholder_values)
    if weight is None:
        return None, "unresolvable_weight"
    bias_node = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
    bias = _resolve_tensor(gm, bias_node, placeholder_values) if bias_node is not None else None
    shape = _example_shape(node.args[0]) if node.args else None
    m = None
    if shape is not None:
        m = 1
        for dim in shape[:-1]:
            m *= dim
    return ContractionSite(
        node=node, x_arg=node.args[0], weight2d=weight, bias=bias, bias_node=bias_node,
        m=m, k=int(weight.shape[1]), n=int(weight.shape[0]), layout="2d",
        fp8_certified=fp8_certified, chain_certified=chain_certified,
    ), None


def recognize_conv1x1(gm, node, placeholder_values, fp8_certified, chain_certified):
    """A 1x1 / stride-1 / pad-0 / dilation-1 / groups-1 conv IS a GEMM by
    dependency relation (NHWC-flatten, contract over channels). Unlocks
    the convnet population whose authorized sites the linear-only
    matcher walked past (round 3967109433: regnety, 81 instances, 0
    firings)."""

    if _target_name(node) != "conv2d":
        return None, None
    weight = _resolve_tensor(gm, node.args[1] if len(node.args) > 1 else node.kwargs.get("weight"), placeholder_values)
    if weight is None:
        return None, "unresolvable_weight"
    bias_node = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
    bias = _resolve_tensor(gm, bias_node, placeholder_values) if bias_node is not None else None
    stride = _pair(node.args[3]) if len(node.args) > 3 else _pair(node.kwargs.get("stride", 1))
    padding = node.args[4] if len(node.args) > 4 else node.kwargs.get("padding", 0)
    dilation = _pair(node.args[5]) if len(node.args) > 5 else _pair(node.kwargs.get("dilation", 1))
    groups = int(node.args[6]) if len(node.args) > 6 else int(node.kwargs.get("groups", 1))
    is_gemm = (
        tuple(weight.shape[2:]) == (1, 1)
        and stride == (1, 1)
        and (padding in (0, "valid") or _pair(padding) == (0, 0))
        and dilation == (1, 1)
        and groups == 1
    )
    kernel_hw = tuple(weight.shape[2:])
    is_patchify = (
        not is_gemm
        and kernel_hw[0] == kernel_hw[1]
        and stride == kernel_hw
        and (padding in (0, "valid") or _pair(padding) == (0, 0))
        and dilation == (1, 1)
        and groups == 1
    )
    if not is_gemm and not is_patchify:
        return None, (f"not_pure_contraction: k={kernel_hw} "
                      f"s={stride} g={groups}")
    out_channels, in_channels = int(weight.shape[0]), int(weight.shape[1])
    shape = _example_shape(node.args[0]) if node.args else None
    if is_patchify:
        # stride==kernel conv = bijection (space-to-depth) ∘ contraction:
        # the algebra's patchify decomposition — every ViT's front door.
        patch = kernel_hw[0]
        k_dim = in_channels * patch * patch
        m = (shape[0] * (shape[2] // patch) * (shape[3] // patch)
             if shape is not None and len(shape) == 4 else None)
        return ContractionSite(
            node=node, x_arg=node.args[0],
            weight2d=weight.detach().reshape(out_channels, k_dim),
            bias=bias, bias_node=bias_node, m=m, k=k_dim, n=out_channels,
            layout="patchify", fp8_certified=fp8_certified, chain_certified=chain_certified,
            patch=patch,
        ), None
    m = shape[0] * shape[2] * shape[3] if shape is not None and len(shape) == 4 else None
    return ContractionSite(
        node=node, x_arg=node.args[0],
        weight2d=weight.detach().reshape(out_channels, in_channels),
        bias=bias, bias_node=bias_node, m=m, k=in_channels, n=out_channels,
        layout="nchw1x1", fp8_certified=fp8_certified, chain_certified=chain_certified,
    ), None


def recognize_matmul2d(gm, node, placeholder_values, fp8_certified, chain_certified):
    """Matmul REQUIRES 2D both operands, verified from example_value at
    rewrite time — the batched (attention) case is a NAMED decline here,
    never a silent runtime bf16 fallback counted as a firing."""

    if _target_name(node) != "matmul":
        return None, None
    if len(node.args) < 2:
        return None, "matmul_malformed: fewer than 2 args"
    a_shape = _example_shape(node.args[0])
    b_shape = _example_shape(node.args[1])
    if a_shape is None or b_shape is None:
        return None, "matmul_shape_unknown: no example_value on operands"
    if len(a_shape) == len(b_shape) and len(a_shape) in (3, 4) and a_shape[:-2] == b_shape[:-2]:
        # Batched contraction (q@k^T / attn@v): RECOGNIZED as a site so the
        # candidate table counts it — the O(L^2 d) attention surface, 88
        # certified sites. Lowering requires batched-fp8 device evidence
        # (probe: ct fp8 tile loads / vendor scaled bmm); until it lands,
        # every candidate declines with a NAMED reason instead of the old
        # unrecognized dead-end.
        batch = 1
        for extent in a_shape[:-2]:
            batch *= int(extent)
        return ContractionSite(
            node=node, x_arg=node.args[0], weight2d=None, bias=None, bias_node=None,
            m=int(a_shape[-2]), k=int(a_shape[-1]), n=int(b_shape[-1]), layout="batched",
            fp8_certified=fp8_certified, chain_certified=chain_certified, b=batch,
        ), None
    if len(a_shape) != 2 or len(b_shape) != 2:
        return None, f"matmul_not_2d: a_dims={len(a_shape)} b_dims={len(b_shape)}"
    return ContractionSite(
        node=node, x_arg=node.args[0], weight2d=None, bias=None, bias_node=None,
        m=a_shape[0], k=a_shape[1], n=b_shape[1], layout="2d",
        fp8_certified=fp8_certified, chain_certified=chain_certified,
    ), None


RECOGNIZERS = (
    ("linear", recognize_linear),
    ("conv1x1", recognize_conv1x1),
    ("matmul2d", recognize_matmul2d),
)


RESHAPE_ALIASES = {"reshape", "view", "flatten", "contiguous", "unsqueeze", "squeeze"}


def _walk_pointwise_chain(seed) -> tuple:
    """``(traced_chain, chain_nodes, boundary)``: absorb sole-consumer
    successors while ``trace_semantics`` classifies them pointwise
    (torch's own tags + decompositions, the node's actual non-tensor
    args/kwargs traced in — constants are semantics, not guards).
    ``boundary`` names the op and reason that ended the chain, so an
    intrinsic gap or a non-pointwise stop aggregates in decision
    records instead of vanishing."""

    traced_chain: list = []
    chain_nodes: list = []
    cursor = seed
    while True:
        users = list(cursor.users)
        if len(users) != 1:
            return traced_chain, chain_nodes, {"op": None, "reason": f"no_sole_consumer: {len(users)} consumers"}
        candidate = users[0]
        name = _target_name(candidate)
        if candidate.op not in ("call_function", "call_method"):
            return traced_chain, chain_nodes, {"op": name, "reason": f"consumer_not_callable: {candidate.op}"}
        if not candidate.args or candidate.args[0] is not cursor:
            return traced_chain, chain_nodes, {"op": name, "reason": "chain_input_not_first_arg"}
        if name in RESHAPE_ALIASES:
            # Shape FACT, not computation: absorb the alias into the erased
            # run (zero traced prims); _splice restores the terminal shape
            # with one free graph-level reshape that Inductor folds. This
            # extends certified runs through the ubiquitous x.reshape/
            # flatten between epilogue and downstream (segment wiring v1).
            cursor = candidate
            chain_nodes.append(candidate)
            continue
        extra_args = list(candidate.args[1:])
        kwargs = dict(candidate.kwargs)
        # Execution detail, not semantics: a sole-consumer chain makes the
        # in-place spelling equivalent to the functional one it traces as.
        kwargs.pop("inplace", None)
        if any(isinstance(value, torch.fx.Node) for value in extra_args + list(kwargs.values())):
            return traced_chain, chain_nodes, {"op": name, "reason": "multi_input_pointwise"}
        if candidate.op == "call_method":
            target = getattr(torch.Tensor, candidate.target, None)
            if target is None:
                return traced_chain, chain_nodes, {"op": name, "reason": f"method_unresolvable: {candidate.target}"}
        else:
            target = candidate.target
        traced, reason = trace_semantics(target, tuple(extra_args), kwargs)
        if traced is None:
            return traced_chain, chain_nodes, {"op": name, "reason": reason}
        if not isinstance(traced.get("output"), str):
            # Defensive boundary: constant-folded output (clone/_to_copy
            # class in lowering_semantics) would miscompile if synthesized.
            return traced_chain, chain_nodes, {"op": name, "reason": "constant_output_semantics"}
        cursor = candidate
        traced_chain.append(traced)
        chain_nodes.append(candidate)


def _vendor_references() -> dict:
    """sig -> ``(op_name, use_gelu)``: the vendor-expressible semantics.

    ``VENDOR_FLAG`` (lowering_evidence) declares torch._addmm_activation's
    API surface exactly once; each surface op is traced through the SAME
    ``trace_semantics`` pipeline the chain walk uses, so a chain element
    maps to the vendor epilogue iff its traced MEANING matches — no name
    aliasing, no spelling sensitivity. (``trace_semantics`` does not
    surface the core-aten top op name the spec described, so matching is
    by semantics signature — strictly stronger.) The tanh-approximate
    gelu traces to its own primitive sequence and is mapped to the
    vendor gelu epilogue explicitly: same core-aten op, same probe row.
    """

    references: dict = {}
    for op_name, use_gelu in VENDOR_FLAG.items():
        target = getattr(torch.nn.functional, op_name, None)
        if target is None:
            continue
        variants = [((), {})]
        if op_name == "gelu":
            variants.append(((), {"approximate": "tanh"}))
        for args, kwargs in variants:
            traced, _reason = trace_semantics(target, args, kwargs)
            if traced is not None and isinstance(traced.get("output"), str):
                references[semantics_signature([traced], False)] = (op_name, use_gelu)
    return references


def _splice(graph, site: ContractionSite, op, const_tensors, extra_args, chain_nodes):
    """The ONE splice executor: bake constants into the registry, insert
    fetch_const nodes + the op call before the contraction node, replace
    the terminal's uses, erase consumed nodes in reverse order. Arg
    shape: ``op(x, *const_fetches, *extra_args)``."""

    node = site.node
    with graph.inserting_before(node):
        const_nodes = [
            graph.call_function(torch.ops.typed_lowering.fetch_const.default, (_add_constant(t),))
            for t in const_tensors
        ]
        fused = graph.call_function(op, (site.x_arg, *const_nodes, *extra_args))
    terminal = chain_nodes[-1] if chain_nodes else node
    terminal_value = terminal.meta.get("example_value", None)
    result = fused
    if terminal_value is not None and hasattr(terminal_value, "shape"):
        # Absorbed reshape-class aliases changed the logical shape: restore
        # it with one graph-level reshape (free — Inductor folds views).
        shape = [int(d) for d in terminal_value.shape]
        with graph.inserting_before(node):
            result = graph.call_function(torch.reshape, (fused, tuple(shape)))
    terminal.replace_all_uses_with(result)
    for dead in reversed(chain_nodes):
        graph.erase_node(dead)
    graph.erase_node(node)


def _candidate(mechanism, entry, applicable=False, outcome=None, reason_code=None,
               basis=None, build=None):
    return {"mechanism": mechanism, "entry": entry, "applicable": applicable,
            "outcome": outcome, "reason_code": reason_code,
            "basis": basis or {}, "build": build}


def _batched_guard(mechanism, site, entry):
    """Batched contractions are RECOGNIZED (the candidate table counts the
    O(L^2 d) attention surface) but no lowering exists until the batched
    device evidence lands (probe: ct fp8 tile loads / vendor scaled bmm)."""

    if site.layout == "batched":
        return _candidate(mechanism, entry, outcome="declined",
                          reason_code="batched_lowering_pending",
                          basis={"b": site.b, "m": site.m, "k": site.k, "n": site.n})
    return None


def _candidate_vendor(site: ContractionSite, chain_entry, traced_chain, chain_nodes,
                      boundary, evidence: Evidence, use_cutile, vendor_refs, device):
    """Single-element chain whose one traced op maps into VENDOR_FLAG and
    whose probe row is admitted in ``evidence.vendor``; bias required
    (torch._addmm_activation takes a mandatory bias operand)."""

    guarded = _batched_guard("vendor", site, chain_entry)
    if guarded is not None:
        return guarded

    if chain_entry is None:
        return _candidate("vendor", None)
    if not use_cutile:
        return _candidate("vendor", chain_entry, outcome="declined", reason_code="disabled_by_config")
    if site.weight2d is None:
        return _candidate("vendor", chain_entry, outcome="inapplicable",
                          reason_code="dynamic_weight_unsupported")
    if not traced_chain:
        return _candidate("vendor", chain_entry, outcome="declined", reason_code="chain_empty",
                          basis={"boundary": boundary})
    if len(traced_chain) != 1:
        return _candidate("vendor", chain_entry, outcome="declined", reason_code="multi_op_chain",
                          basis={"chain_len": len(traced_chain)})
    if site.bias is None:
        return _candidate("vendor", chain_entry, outcome="declined", reason_code="no_bias")
    sig = semantics_signature([traced_chain[0]], False)
    reference = vendor_refs.get(sig)
    if reference is None:
        return _candidate("vendor", chain_entry, outcome="declined", reason_code="op_unmappable",
                          basis={"sig": sig})
    op_name, use_gelu = reference
    row = evidence.vendor.get(op_name)
    if row is None:
        return _candidate("vendor", chain_entry, outcome="declined", reason_code="vendor_unproven",
                          basis={"op": op_name})
    basis = {"op": op_name, "use_gelu": use_gelu, "speed_ratio": row.get("speed_ratio")}

    def build(graph):
        wt = site.weight2d.detach().t().contiguous().to(torch.bfloat16).to(device)
        bv = site.bias.detach().contiguous().to(torch.bfloat16).to(device)
        _splice(graph, site, torch.ops.typed_lowering.vendor_contract.default,
                [wt, bv], [use_gelu, LAYOUT_CODE[site.layout], site.patch], chain_nodes)
        return None

    return _candidate("vendor", chain_entry, applicable=True, basis=basis, build=build)


def _candidate_tile(site: ContractionSite, chain_entry, traced_chain, chain_nodes,
                    boundary, evidence: Evidence, use_cutile, device):
    """Any nonempty traced chain over tile-eligible dims whose kernel
    synthesizes and loads. Synthesis runs at EVALUATION time so a
    displaced tile candidate is a recorded fact, not a never-run
    comparison; the kernel registers into EPILOGUE_KERNELS only when the
    candidate actually builds."""

    guarded = _batched_guard("tile", site, chain_entry)
    if guarded is not None:
        return guarded

    if chain_entry is None:
        return _candidate("tile", None)
    if not use_cutile:
        return _candidate("tile", chain_entry, outcome="declined", reason_code="disabled_by_config")
    if site.weight2d is None:
        return _candidate("tile", chain_entry, outcome="inapplicable",
                          reason_code="dynamic_weight_unsupported")
    if not traced_chain:
        return _candidate("tile", chain_entry, outcome="declined", reason_code="chain_empty",
                          basis={"boundary": boundary})
    if not tile_eligible(site.k, site.n):
        return _candidate("tile", chain_entry, outcome="declined", reason_code="tile_ineligible",
                          basis={"k": site.k, "n": site.n})
    path, sig, synth_reason = write_kernel(list(traced_chain), site.bias is not None, evidence)
    if path is None:
        return _candidate("tile", chain_entry, outcome="declined", reason_code="synthesis_failed",
                          basis={"detail": synth_reason})
    kernel, load_error = load_kernel(path)
    if kernel is None:
        return _candidate("tile", chain_entry, outcome="declined", reason_code="kernel_load_failed",
                          basis={"detail": load_error, "path": str(path)})
    basis = {"sig": sig, "path": str(path), "chain_len": len(traced_chain)}

    def build(graph):
        EPILOGUE_KERNELS.append(kernel)
        kernel_index = len(EPILOGUE_KERNELS) - 1
        wt = site.weight2d.detach().t().contiguous().to(torch.bfloat16).to(device)
        const_tensors = [wt]
        if site.bias is not None:
            const_tensors.append(site.bias.detach().reshape(1, -1).contiguous().to(torch.bfloat16).to(device))
            extra_args = [kernel_index, LAYOUT_CODE[site.layout], site.patch]
        else:
            extra_args = [None, kernel_index, LAYOUT_CODE[site.layout], site.patch]
        _splice(graph, site, torch.ops.typed_lowering.tile_contract.default,
                const_tensors, extra_args, chain_nodes)
        return {"kernel_index": kernel_index}

    return _candidate("tile", chain_entry, applicable=True, basis=basis, build=build)


def _candidate_fp8(site: ContractionSite, fp8_entry, device):
    """fp8-certified contraction: 16-alignment (named on failure), then
    the arithmetic-intensity gate over the recognizer-computed (m, k, n)
    — ``m is None`` (shape evidence missing) stays DISTINCT from an
    economic veto. Same gate set for every recognizer kind."""

    guarded = _batched_guard("fp8", site, fp8_entry)
    if guarded is not None:
        return guarded

    if fp8_entry is None:
        return _candidate("fp8", None)
    if site.k % 16 != 0 or site.n % 16 != 0:
        return _candidate("fp8", fp8_entry, outcome="declined", reason_code="not_16_aligned",
                          basis={"k": site.k, "n": site.n})
    if site.m is None:
        return _candidate("fp8", fp8_entry, outcome="declined", reason_code="no_example_value",
                          basis={"k": site.k, "n": site.n})
    if not ai_pays(site.m, site.k, site.n):
        return _candidate("fp8", fp8_entry, outcome="declined", reason_code="ai_veto",
                          basis={"m": site.m, "k": site.k, "n": site.n})
    basis = {"m": site.m, "k": site.k, "n": site.n}

    if site.weight2d is None:
        def build(graph):
            _splice(graph, site, torch.ops.typed_lowering.fp8_matmul.default,
                    [], [site.node.args[1]], [])
            return None
    else:
        def build(graph):
            w8, scale = quantize_rowwise_fp8(site.weight2d)
            _splice(graph, site, torch.ops.typed_lowering.fp8_contract.default,
                    [w8.to(device), scale.to(device)],
                    [site.bias_node, LAYOUT_CODE[site.layout], site.patch], [])
            return None

    return _candidate("fp8", fp8_entry, applicable=True, basis=basis, build=build)


def rewrite_graph(gm: torch.fx.GraphModule, example_inputs, plan: dict,
                  evidence: Evidence, use_cutile: bool = True):
    """Plan-driven FX rewrite: pure function of its arguments (the probe
    evidence arrives as the ``evidence`` VALUE, never from scenery).

    Returns ``(compiled_callable, report)`` — the report is part of the
    return value (direct style), not a side effect. ``report`` =
    ``{"decisions": [...], "counters": derived, "evidence": identity,
    "kernel_dir": str}``; every certified site yields records for every
    mechanism, including declines and displacements. ``_ensure_ops()``
    must have run; ``make_typed_backend`` handles that.
    """

    fp8_index, chain_index = _site_index(plan)
    decisions: list[dict] = []

    graph = gm.graph
    placeholders = [n for n in graph.nodes if n.op == "placeholder"]
    placeholder_values = {
        n.name: v for n, v in zip(placeholders, example_inputs)
        if isinstance(v, torch.Tensor)
    }
    # Baked constants land where the compute runs — derived from the
    # example inputs (a value in hand), not ambient current-device state.
    device = next((v.device for v in example_inputs
                   if isinstance(v, torch.Tensor) and v.device.type == "cuda"),
                  torch.device("cuda"))
    vendor_refs = _vendor_references()

    def record(node, entry, kind, mechanism, outcome, reason_code=None, basis=None):
        decisions.append({
            "site": entry.get("site") if entry else None,
            "plan_rung": entry.get("rung") if entry else None,
            "kind": kind,
            "mechanism": mechanism,
            "outcome": outcome,
            "reason_code": reason_code,
            "basis": basis or {},
            "node": node.name,
        })

    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        fp8_entry = _match_entry(node, fp8_index)
        chain_entry = _match_entry(node, chain_index)
        if fp8_entry is None and chain_entry is None:
            continue

        site = None
        kind = None
        recog_reason = None
        for recog_kind, recognize in RECOGNIZERS:
            recognized, reason = recognize(gm, node, placeholder_values,
                                           fp8_entry is not None, chain_entry is not None)
            if recognized is None and reason is None:
                continue
            kind, site, recog_reason = recog_kind, recognized, reason
            break
        if kind is None:
            # Certified site outside every recognizer: the residual the
            # census found uncounted (conv1d/conv3d/NDLinear/einsum/...).
            for entry in (fp8_entry, chain_entry):
                if entry is not None:
                    record(node, entry, None, None, "inapplicable", "no_recognizer",
                           {"target": _target_name(node)})
            continue
        if site is None:
            for entry in (fp8_entry, chain_entry):
                if entry is not None:
                    record(node, entry, kind, None, "inapplicable", recog_reason,
                           {"target": _target_name(node)})
            continue

        traced_chain, chain_nodes, boundary = [], [], None
        if chain_entry is not None and site.weight2d is not None:
            traced_chain, chain_nodes, boundary = _walk_pointwise_chain(node)

        candidates = {
            "vendor": _candidate_vendor(site, chain_entry, traced_chain, chain_nodes,
                                        boundary, evidence, use_cutile, vendor_refs, device),
            "tile": _candidate_tile(site, chain_entry, traced_chain, chain_nodes,
                                    boundary, evidence, use_cutile, device),
            "fp8": _candidate_fp8(site, fp8_entry, device),
        }
        chosen = None
        for mechanism in PREFERENCE:
            if candidates[mechanism]["applicable"]:
                chosen = candidates[mechanism]
                break
        for mechanism in PREFERENCE:
            cand = candidates[mechanism]
            if cand["entry"] is None:
                continue  # no certified alternative of this class at this node
            if cand is chosen:
                built = cand["build"](graph)
                basis = dict(cand["basis"])
                if built:
                    basis.update(built)
                record(node, cand["entry"], kind, mechanism, "fired", None, basis)
            elif cand["applicable"]:
                record(node, cand["entry"], kind, mechanism, "declined", "displaced",
                       dict(cand["basis"], displaced_by=chosen["mechanism"]))
            else:
                record(node, cand["entry"], kind, mechanism,
                       cand["outcome"] or "inapplicable", cand["reason_code"], cand["basis"])

    graph.lint()
    gm.recompile()
    report = {
        "decisions": decisions,
        "counters": derive_counters(decisions),
        "evidence": dict(evidence.identity),
        "kernel_dir": str(evidence.kernel_dir),
    }
    return compile_fx(gm, example_inputs), report


def make_typed_backend(plan: dict, evidence: Evidence, use_cutile: bool = True):
    """Adapt ``rewrite_graph`` to torch.compile's imposed backend boundary.

    ``evidence`` is REQUIRED: the harness loads it exactly once
    (``lowering_evidence.load_evidence``) and refuses typed candidates
    without it — there is no ambient fallback below this boundary.
    Returns ``(backend_fn, reports)`` — the reports list is the declared
    channel, one report appended per compiled graph (graph breaks yield
    several). Nothing is attached to the function object.
    """

    _ensure_ops()
    reports: list[dict] = []

    def backend(gm: torch.fx.GraphModule, example_inputs):
        compiled, report = rewrite_graph(gm, example_inputs, plan, evidence, use_cutile)
        reports.append(report)
        return compiled

    return backend, reports


def derive_counters(decisions: list) -> dict:
    """Counters as a DERIVED view over decision records — never primary
    state, so a new mechanism/kind/outcome needs no key-list edit.

    Keys: outcome totals (``fired``/``declined``/``inapplicable``);
    ``<mechanism>:<kind>:<outcome>`` per record (mechanism ``none`` for
    recognizer-level records); ``rung_fired:<plan_rung>`` for fired
    records carrying a plan rung; ``reason:<code>`` — an UNTRUNCATED
    histogram over the ``code`` half of the ``code: detail`` grammar.
    """

    counters: dict = {}

    def bump(key: str) -> None:
        counters[key] = counters.get(key, 0) + 1

    for rec in decisions:
        outcome = rec.get("outcome") or "unknown"
        mechanism = rec.get("mechanism") or "none"
        kind = rec.get("kind") or "none"
        bump(outcome)
        bump(f"{mechanism}:{kind}:{outcome}")
        if outcome == "fired" and rec.get("plan_rung"):
            bump(f"rung_fired:{rec['plan_rung']}")
        if outcome != "fired" and rec.get("reason_code"):
            bump(f"reason:{str(rec['reason_code']).split(':', 1)[0]}")
    return counters


def merged_report(reports: list[dict]) -> dict:
    """Concatenate decision records across a model's compiled graphs and
    re-derive the counters (merging is list concatenation — no key
    template to keep in lockstep). The evidence identity and kernel
    store, identical for every graph compiled under one backend, ride
    along from the first report that carries them."""

    decisions: list = []
    merged: dict = {}
    for report in reports:
        decisions.extend(report.get("decisions", ()))
        for key in ("evidence", "kernel_dir"):
            if key not in merged and report.get(key) is not None:
                merged[key] = report[key]
    merged["decisions"] = decisions
    merged["counters"] = derive_counters(decisions)
    return merged
