"""Pointwise-epilogue synthesis: regions -> AOT-dumpable cuTile kernel sources.

The vocabulary below is a TOTAL map over the pointwise op CLASS, never a
per-benchmark pattern list: any op whose dependency relation is pointwise
either synthesizes (its tile expression is derivable from the intrinsics
our kernels already prove: arithmetic, ``ct.tanh``, ``ct.exp``) or is
rejected WITH A LOGGED REASON (``intrinsic_unavailable`` until the device
probe enables it). Rejection is a first-class, statistically reviewable
outcome — never a silent skip.

Synthesized kernels are content-addressed real source files (cuTile JIT
reads ``inspect.getsource``): ``k_<sig>.py`` under a kernel directory,
where ``sig`` hashes (bias, epilogue op sequence). The file IS the
cuTile-level IR dump: reviewable, re-parseable by our tools, and — per
the campaign's contract — the claim "cuTile can do something useful at
this boundary" doubles as a type annotation partner programs consume via
``tile_regions.json`` (see form_tile_regions).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from direct_style import error_string

VOCABULARY_VERSION = 1

# op key -> {"expr": template over {x}, "requires": intrinsics beyond arithmetic}
# Enabled set: expressible with arithmetic + tanh + exp (proven intrinsics).
POINTWISE_TILE: dict[str, dict] = {
    "identity": {"expr": "{x}"},
    "gelu": {  # tanh approximation of erf-GELU; parity gate arbitrates (documented)
        "expr": "0.5 * {x} * (1.0 + ct.tanh(0.7978845608 * ({x} + 0.044715 * {x} * {x} * {x})))",
        "requires": ["tanh"],
        "note": "tanh approx of erf gelu; max abs deviation ~3e-3, parity-gated",
    },
    "gelu_tanh": {
        "expr": "0.5 * {x} * (1.0 + ct.tanh(0.7978845608 * ({x} + 0.044715 * {x} * {x} * {x})))",
        "requires": ["tanh"],
    },
    "quick_gelu": {"expr": "{x} * (1.0 / (1.0 + ct.exp(-1.702 * {x})))", "requires": ["exp"]},
    "silu": {"expr": "{x} * (1.0 / (1.0 + ct.exp(-{x})))", "requires": ["exp"]},
    "swish": {"expr": "{x} * (1.0 / (1.0 + ct.exp(-{x})))", "requires": ["exp"]},
    "sigmoid": {"expr": "1.0 / (1.0 + ct.exp(-{x}))", "requires": ["exp"]},
    "tanh": {"expr": "ct.tanh({x})", "requires": ["tanh"]},
    "exp": {"expr": "ct.exp({x})", "requires": ["exp"]},
}

# Pointwise class members whose tile expressions need intrinsics not yet
# probed on the device toolchain (clamp/max/abs/log/erf/where). They are
# REJECTED WITH REASON, which the region dump logs for review; enabling
# them is a device-probe task, not a per-benchmark rewrite.
POINTWISE_PENDING: dict[str, str] = {
    "relu": "needs max/where intrinsic (unprobed)",
    "relu6": "needs clamp intrinsic (unprobed)",
    "hardswish": "needs clamp intrinsic (unprobed)",
    "hardsigmoid": "needs clamp intrinsic (unprobed)",
    "hardtanh": "needs clamp intrinsic (unprobed)",
    "leaky_relu": "needs where/max intrinsic (unprobed)",
    "elu": "needs where intrinsic (unprobed)",
    "mish": "needs log intrinsic for softplus (unprobed)",
    "softplus": "needs log intrinsic (unprobed)",
    "log_sigmoid": "needs log intrinsic (unprobed)",
    "abs": "needs abs intrinsic (unprobed)",
    "sqrt": "needs sqrt intrinsic (unprobed)",
    "rsqrt": "needs sqrt intrinsic (unprobed)",
    "erf": "needs erf intrinsic (exact gelu; tanh approx available as 'gelu')",
}

# Name normalization: dynamo/source-level spellings -> vocabulary keys.
OP_ALIASES = {
    "silu": "silu", "swish": "swish", "gelu": "gelu", "gelu_tanh": "gelu_tanh",
    "quick_gelu": "quick_gelu", "quickgelu": "quick_gelu", "sigmoid": "sigmoid",
    "tanh": "tanh", "exp": "exp", "identity": "identity",
    "relu": "relu", "relu6": "relu6", "relu_": "relu", "silu_": "silu",
    "hardswish": "hardswish", "hard_swish": "hardswish",
    "hardsigmoid": "hardsigmoid", "hard_sigmoid": "hardsigmoid",
    "hardtanh": "hardtanh", "leaky_relu": "leaky_relu", "elu": "elu",
    "mish": "mish", "softplus": "softplus", "erf": "erf",
}


def classify_op(name: str) -> tuple[str | None, str | None]:
    """``(vocabulary_key, None)`` when synthesizable, ``(None, reason)`` when not.

    Total on the pointwise class by construction: unknown names get the
    reason ``not_pointwise_or_unknown`` (the boundary of the region, or a
    vocabulary gap to review — either way, logged, never silent).
    """

    key = OP_ALIASES.get(name)
    if key is None:
        return None, f"not_pointwise_or_unknown: {name}"
    if key in POINTWISE_TILE:
        return key, None
    return None, f"intrinsic_unavailable: {POINTWISE_PENDING.get(key, key)}"


def epilogue_signature(ops: tuple, bias: bool) -> str:
    payload = json.dumps({"v": VOCABULARY_VERSION, "bias": bias, "ops": list(ops)})
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


def synthesize_kernel_source(ops: tuple, bias: bool) -> tuple:
    """``(source_text, None)`` or ``(None, reject_reason)`` — direct style.

    One ``@ct.kernel`` per file; the mma tile loop is the proven fixed
    part, the epilogue is compiled from the op sequence. No hand-written
    per-activation kernels anywhere downstream of this function.
    """

    exprs = []
    for op in ops:
        key, reason = classify_op(op)
        if key is None:
            return None, reason
        exprs.append(POINTWISE_TILE[key]["expr"])
    sig = epilogue_signature(ops, bias)
    lines = [
        '"""AOT-synthesized cuTile region kernel — generated by tile_synthesis; do not edit."""',
        "",
        "import cuda.tile as ct",
        "",
        f"SIGNATURE = {dict(sig=sig, bias=bias, ops=list(ops), vocabulary_version=VOCABULARY_VERSION)!r}",
        "",
        "",
        "@ct.kernel",
    ]
    if bias:
        lines.append("def kernel(A, B, Bias, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):")
    else:
        lines.append("def kernel(A, B, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):")
    lines += [
        "    bi = ct.bid(0)",
        "    bj = ct.bid(1)",
        "    acc = ct.zeros((tm, tn), dtype=ct.float32)",
        "    for k in range(ct.num_tiles(A, axis=1, shape=(tm, tk))):",
        "        a = ct.load(A, index=(bi, k), shape=(tm, tk))",
        "        b = ct.load(B, index=(k, bj), shape=(tk, tn))",
        "        acc = ct.mma(a, b, acc)",
    ]
    if bias:
        lines.append("    x = ct.astype(acc, ct.float32) + ct.astype(ct.load(Bias, index=(0, bj), shape=(1, tn)), ct.float32)")
    else:
        lines.append("    x = ct.astype(acc, ct.float32)")
    for expr in exprs:
        lines.append(f"    x = {expr.format(x='x')}")
    lines += [
        "    ct.store(C, index=(bi, bj), tile=ct.astype(x, ct.bfloat16))",
        "",
    ]
    return "\n".join(lines), None


def write_kernel(ops: tuple, bias: bool, out_dir: Path) -> tuple:
    """Content-addressed AOT dump: ``(path, sig, None)`` or ``(None, None, reason)``."""

    source, reason = synthesize_kernel_source(ops, bias)
    if source is None:
        return None, None, reason
    sig = epilogue_signature(ops, bias)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"k_{sig}.py"
    if not path.exists():  # content-addressed: same signature, same bytes
        path.write_text(source)
    return path, sig, None


def load_kernel(path: Path):
    """Import a synthesized kernel file; returns ``(kernel, None)`` or ``(None, error)``."""

    import importlib.util

    try:
        spec = importlib.util.spec_from_file_location(f"tile_kernel_{Path(path).stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.kernel, None
    except Exception as error:
        return None, error_string(error)
