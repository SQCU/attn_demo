"""Derived pointwise semantics: torch's own decompositions -> tile expressions.

The anti-lookup-table module. We do not author fragments: torch maintains
the total maps we need — ``torch.Tag.pointwise`` classifies the op class,
and ``torch._decomp.decomposition_table`` reduces every composite
pointwise op (with its ACTUAL call-site constants: leaky_relu's slope,
elu's alpha, gelu's approximate flag) to a ~20-op primitive surface.
We own exactly one table, PRIM_TILE, at the PRIMITIVE level, gated by
the device intrinsic probe. Everything composite derives, including ops
added to torch after this file was written.

``trace_semantics`` classifies AND extracts semantics in one move: a
graph whose every op is tagged pointwise is admissible; anything else is
a named rejection ("not_pointwise: aten._softmax"). ``codegen_tile``
emits straightline SSA tile code from the traced graph. The kernel
signature hashes the traced semantics, so content-addressing is by
MEANING, not by op-name spelling (fixes the shadow class where one
filename could hold two hosts' different bytes).
"""

from __future__ import annotations

import hashlib
import json

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch._decomp import core_aten_decompositions, decomposition_table

_CORE_DECOMP = core_aten_decompositions()

from direct_style import error_string

SEMANTICS_VERSION = 2  # v2: identity-prims propagate; bump REQUIRED on any PRIM_TILE expr change

# THE owned table: primitive -> (tile expression over SSA arg slots, intrinsics).
# {0},{1} are argument slots (SSA names or inlined scalar constants).
PRIM_TILE: dict[str, dict] = {
    "add": {"expr": "({0} + {1})"},
    "sub": {"expr": "({0} - {1})"},
    "mul": {"expr": "({0} * {1})"},
    "div": {"expr": "({0} / {1})"},
    "neg": {"expr": "(-{0})"},
    "abs": {"expr": "ct.abs({0})", "requires": ["abs"]},
    "exp": {"expr": "ct.exp({0})", "requires": ["exp"]},
    "expm1": {"expr": "(ct.exp({0}) - 1.0)", "requires": ["exp"]},
    "log": {"expr": "ct.log({0})", "requires": ["log"]},
    "log1p": {"expr": "ct.log(1.0 + {0})", "requires": ["log"]},
    "tanh": {"expr": "ct.tanh({0})", "requires": ["tanh"]},
    "erf": {"expr": "ct.erf({0})", "requires": ["erf"]},
    "sqrt": {"expr": "ct.sqrt({0})", "requires": ["sqrt"]},
    "minimum": {"expr": "ct.minimum({0}, {1})", "requires": ["minimum"]},
    "maximum": {"expr": "ct.maximum({0}, {1})", "requires": ["maximum"]},
    # Comparisons yield {0,1}-valued fp32 masks via where (probe: where_compare).
    "gt": {"expr": "ct.where({0} > {1}, 1.0 + 0.0 * {0}, 0.0 * {0})", "requires": ["where_compare"]},
    "ge": {"expr": "ct.where({0} > {1} - 1e-30, 1.0 + 0.0 * {0}, 0.0 * {0})", "requires": ["where_compare"]},
    "lt": {"expr": "ct.where({1} > {0}, 1.0 + 0.0 * {0}, 0.0 * {0})", "requires": ["where_compare"]},
    "le": {"expr": "ct.where({1} > {0} - 1e-30, 1.0 + 0.0 * {0}, 0.0 * {0})", "requires": ["where_compare"]},
    "ne": {"expr": "ct.where({0} > {1}, 1.0 + 0.0 * {0}, ct.where({1} > {0}, 1.0 + 0.0 * {0}, 0.0 * {0}))", "requires": ["where_compare"]},
    # Mask algebra on {0,1} masks.
    "bitwise_or": {"expr": "ct.maximum({0}, {1})", "requires": ["maximum"]},
    "bitwise_and": {"expr": "ct.minimum({0}, {1})", "requires": ["minimum"]},
    # where(mask, a, b) with mask as {0,1} fp32: blend arithmetically —
    # exact for exact masks, no branch intrinsics beyond the mask itself.
    "where": {"expr": "({0} * {1} + (1.0 - {0}) * {2})"},
    "clamp": {"expr": "ct.minimum(ct.maximum({0}, {1}), {2})", "requires": ["minimum", "maximum"]},
}

# Allocation prims some decomps emit for scalar constants; codegen folds
# them to inline scalars rather than rejecting the op.
_CONSTANT_PRIMS = {"full_like", "full", "empty_strided", "scalar_tensor"}
# Value-PRESERVING prims propagate their input's SSA identity (folding them
# to a constant 0.0 was a miscompile-shaped hole caught in review).
_IDENTITY_PRIMS = {"clone", "_to_copy", "copy", "contiguous", "detach", "alias", "view"}


def _prim_name(target) -> str:
    text = str(target)
    for prefix in ("aten.", "prims."):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text.split(".")[0]


def trace_semantics(callable_or_target, extra_args=(), extra_kwargs=None) -> tuple:
    """``(traced, None)`` or ``(None, reason)``.

    ``traced`` = {"prims": [(name, [arg slots])], "constants": {...}} — a
    straightline record of the op's scalar semantics with call-site
    constants folded in. Classification is total: every call_function in
    the decomposed graph must carry ``torch.Tag.pointwise`` (or be a
    foldable constant construction); anything else names itself in the
    rejection.
    """

    extra_kwargs = extra_kwargs or {}
    try:
        probe_input = torch.zeros(4, dtype=torch.float32)

        def wrapper(t):
            return callable_or_target(t, *extra_args, **extra_kwargs)

        # Stage 1 — CLASSIFY at core-aten depth, where torch.Tag.pointwise
        # lives: the total, upstream-maintained membership test for the
        # op class. (prims.* carry no tags; classifying there is wrong.)
        core = make_fx(wrapper, decomposition_table=_CORE_DECOMP, tracing_mode="fake")(probe_input)
        for node in core.graph.nodes:
            if node.op == "call_function":
                name = _prim_name(node.target)
                if name in _CONSTANT_PRIMS:
                    continue
                if torch.Tag.pointwise not in getattr(node.target, "tags", ()):
                    return None, f"not_pointwise: {node.target}"
        # Stage 2 — DECOMPOSE fully for codegen; the closed primitive set
        # is PRIM_TILE membership (safety came from stage 1).
        gm = make_fx(wrapper, decomposition_table=decomposition_table, tracing_mode="fake")(probe_input)
    except Exception as error:
        return None, f"untraceable: {error_string(error, 160)}"

    steps = []
    env: dict[str, object] = {}
    input_name = None
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            input_name = node.name
            env[node.name] = "x"
        elif node.op == "call_function":
            name = _prim_name(node.target)
            if name in _IDENTITY_PRIMS:
                source = node.args[0]
                env[node.name] = env.get(source.name, source.name) if hasattr(source, "name") else 0.0
                continue
            if name in _CONSTANT_PRIMS:
                # constant construction: fold fill value if recoverable
                value = None
                if name == "full_like" and len(node.args) > 1:
                    value = node.args[1]
                elif name == "full" and len(node.args) > 1:
                    value = node.args[1]
                env[node.name] = float(value) if isinstance(value, (int, float)) else 0.0
                continue
            if name not in PRIM_TILE:
                return None, f"primitive_unmapped: {name} (extend PRIM_TILE, not an op table)"
            slots = []
            for arg in node.args:
                if hasattr(arg, "op"):
                    slots.append(env.get(arg.name, arg.name))
                elif isinstance(arg, (int, float, bool)):
                    slots.append(float(arg))
                else:
                    slots.append(arg)
            steps.append({"prim": name, "args": slots, "out": node.name})
            env[node.name] = node.name
        elif node.op == "output":
            result = node.args[0]
            if isinstance(result, (tuple, list)):
                result = result[0]
            out_name = result.name if hasattr(result, "name") else None
            if out_name is None:
                return None, "opaque_output"
            return {"prims": steps, "output": env.get(out_name, out_name), "input": input_name}, None
    return None, "no_output_node"


def semantics_requires(traced: dict) -> set:
    required: set[str] = set()
    for step in traced["prims"]:
        required.update(PRIM_TILE[step["prim"]].get("requires", ()))
    return required


def codegen_tile(traced: dict, in_var: str = "x") -> tuple:
    """``(lines, out_var, requires)``: straightline SSA tile code."""

    lines = []
    rename = {"x": in_var}
    for index, step in enumerate(traced["prims"]):
        slots = []
        for slot in step["args"]:
            if isinstance(slot, float):
                slots.append(repr(slot))
            elif isinstance(slot, str):
                slots.append(rename.get(slot, slot))
            else:
                slots.append(repr(slot))
        var = f"v{index}"
        expr = PRIM_TILE[step["prim"]]["expr"].format(*slots)
        lines.append(f"    {var} = {expr}")
        rename[step["out"]] = var
    out = traced["output"]
    out_var = rename.get(out, in_var if out == "x" else out)
    return lines, out_var, semantics_requires(traced)


def semantics_signature(traced_list: list, bias: bool) -> str:
    """Content address by MEANING: the traced primitive sequences, not names."""

    payload = json.dumps({"v": SEMANTICS_VERSION, "bias": bias,
                          "chain": [t["prims"] for t in traced_list]}, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]
