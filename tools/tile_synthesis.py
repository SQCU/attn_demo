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

VOCABULARY_VERSION = 2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROBE_DUMP = PROJECT_ROOT / "figures" / "vine_lowering" / "tile_intrinsic_probe.json"


def _find_probe_dump() -> Path | None:
    """Locate the probe evidence in repo layout OR flattened deploy.

    Candidates, first hit wins: the canonical repo path, the module's own
    directory (flat deploy drops the dump beside the tools), and a
    figures/ subtree under the module directory (flat deploy running the
    probe with a relative --out).
    """

    module_dir = Path(__file__).resolve().parent
    candidates = [
        candidate for candidate in (
            PROBE_DUMP,
            module_dir / "tile_intrinsic_probe.json",
            module_dir / "figures" / "vine_lowering" / "tile_intrinsic_probe.json",
        ) if candidate.exists()
    ]
    if not candidates:
        return None
    # NEWEST evidence wins, not first-listed: a fixed candidate order let a
    # stale sibling copy shadow a fresh probe run (round 213619550: the
    # vendor rung silently resolved empty on the measure host).
    return max(candidates, key=lambda candidate: candidate.stat().st_mtime)

# Intrinsics proven by committed, device-measured kernels before any probe.
PROVEN_BASELINE = {"tanh", "exp"}

# op -> ordered ALTERNATIVES [(expr template over {x}, required intrinsics)].
# The resolver picks the first alternative whose requirements are proven by
# the device probe dump (plus the baseline). This is the mapper that makes
# rejection meaningful: an op is rejected ONLY while no alternative's
# intrinsics are device-proven, and the probe converts that state — the
# accepted set is open and grows with evidence, never a hand list.
POINTWISE_CANDIDATES: dict[str, list] = {
    "identity": [("{x}", set())],
    "gelu": [
        ("0.5 * {x} * (1.0 + ct.erf({x} * 0.7071067811865476))", {"erf"}),  # exact, preferred
        ("0.5 * {x} * (1.0 + ct.tanh(0.7978845608 * ({x} + 0.044715 * {x} * {x} * {x})))", {"tanh"}),
    ],
    "gelu_tanh": [("0.5 * {x} * (1.0 + ct.tanh(0.7978845608 * ({x} + 0.044715 * {x} * {x} * {x})))", {"tanh"})],
    "quick_gelu": [("{x} * (1.0 / (1.0 + ct.exp(-1.702 * {x})))", {"exp"})],
    "silu": [("{x} * (1.0 / (1.0 + ct.exp(-{x})))", {"exp"})],
    "swish": [("{x} * (1.0 / (1.0 + ct.exp(-{x})))", {"exp"})],
    "sigmoid": [("1.0 / (1.0 + ct.exp(-{x}))", {"exp"})],
    "tanh": [("ct.tanh({x})", {"tanh"})],
    "exp": [("ct.exp({x})", {"exp"})],
    "relu": [
        ("ct.maximum({x}, 0.0)", {"maximum"}),
        ("ct.where({x} > 0.0, {x}, 0.0 * {x})", {"where_compare"}),
    ],
    "relu6": [("ct.minimum(ct.maximum({x}, 0.0), 6.0)", {"maximum", "minimum"})],
    "hardtanh": [("ct.minimum(ct.maximum({x}, -1.0), 1.0)", {"maximum", "minimum"})],
    "hardsigmoid": [("ct.minimum(ct.maximum({x} + 3.0, 0.0), 6.0) * 0.16666666666666666", {"maximum", "minimum"})],
    "hardswish": [("{x} * ct.minimum(ct.maximum({x} + 3.0, 0.0), 6.0) * 0.16666666666666666", {"maximum", "minimum"})],
    "leaky_relu": [("ct.maximum({x}, 0.0) + 0.01 * ct.minimum({x}, 0.0)", {"maximum", "minimum"})],
    "abs": [("ct.abs({x})", {"abs"})],
    "sqrt": [("ct.sqrt({x})", {"sqrt"})],
    "erf": [("ct.erf({x})", {"erf"})],
    "softplus": [("ct.log(1.0 + ct.exp({x}))", {"log", "exp"})],
    "log_sigmoid": [("0.0 - ct.log(1.0 + ct.exp(-{x}))", {"log", "exp"})],
    "mish": [("{x} * ct.tanh(ct.log(1.0 + ct.exp({x})))", {"log", "exp", "tanh"})],
    "elu": [("ct.where({x} > 0.0, {x}, ct.exp({x}) - 1.0)", {"where_compare", "exp"})],
}

# Name normalization: dynamo/source-level spellings -> vocabulary keys.
OP_ALIASES = {
    "silu": "silu", "silu_": "silu", "swish": "swish", "gelu": "gelu",
    "gelu_tanh": "gelu_tanh", "quick_gelu": "quick_gelu", "quickgelu": "quick_gelu",
    "sigmoid": "sigmoid", "tanh": "tanh", "exp": "exp", "identity": "identity",
    "relu": "relu", "relu_": "relu", "relu6": "relu6",
    "hardswish": "hardswish", "hard_swish": "hardswish",
    "hardsigmoid": "hardsigmoid", "hard_sigmoid": "hardsigmoid",
    "hardtanh": "hardtanh", "leaky_relu": "leaky_relu", "elu": "elu",
    "mish": "mish", "softplus": "softplus", "log_sigmoid": "log_sigmoid",
    "abs": "abs", "sqrt": "sqrt", "erf": "erf",
}

_RESOLVED_CACHE: dict = {}


def proven_intrinsics(probe: dict | None = None) -> set:
    """Baseline plus every intrinsic the device probe dump proves."""

    proven = set(PROVEN_BASELINE)
    if probe is None:
        found = _find_probe_dump()
        probe = json.loads(found.read_text()) if found else None
    for name, row in (probe or {}).get("intrinsics", {}).items():
        if row.get("available"):
            proven.add(name)
    return proven


def resolve_vocabulary(proven: set | None = None, probe: dict | None = None) -> dict:
    """op -> {"expr", "requires"}: first alternative whose intrinsics are proven.

    When the probe dump carries end-to-end op results, an op additionally
    requires its device numerics to have passed — synthesis only ever
    emits device-proven expressions.
    """

    cache_key = tuple(sorted(proven)) if proven is not None else "dump"
    if cache_key in _RESOLVED_CACHE:
        return _RESOLVED_CACHE[cache_key]
    if probe is None:
        found = _find_probe_dump()
        probe = json.loads(found.read_text()) if found else None
    proven_set = proven if proven is not None else proven_intrinsics(probe)
    op_results = (probe or {}).get("ops", {})
    resolved = {}
    for op, alternatives in POINTWISE_CANDIDATES.items():
        for expr, requires in alternatives:
            if not (set(requires) <= proven_set):
                continue
            device_row = op_results.get(op)
            if device_row is not None and not device_row.get("passed"):
                continue  # expressible but device-refuted: stays out
            resolved[op] = {"expr": expr, "requires": sorted(requires)}
            break
    _RESOLVED_CACHE[cache_key] = resolved
    return resolved


_VENDOR_CACHE: dict = {}


def vendor_epilogues() -> dict:
    """Vendor-fused (cuBLASLt) epilogue ops proven by the device probe.

    Admission requires numerics ("passed") AND a measured fused-vs-unfused
    speed win (speed_ratio > 1.0) AND, when both sides are known, that the
    probe device matches the running device — vendor speed claims are
    per-device facts, not software facts (review findings: passed gated
    numerics only; ws-1 evidence would silently authorize other hosts).
    Cached per process like resolve_vocabulary.
    """

    if "rows" in _VENDOR_CACHE:
        return _VENDOR_CACHE["rows"]
    found = _find_probe_dump()
    probe = json.loads(found.read_text()) if found else {}
    device_ok = True
    probe_device = probe.get("device")
    try:
        import torch

        if probe_device and torch.cuda.is_available():
            device_ok = torch.cuda.get_device_name(0) == probe_device
    except Exception:
        pass
    rows = {}
    if device_ok:
        rows = {
            op: row for op, row in probe.get("vendor_epilogues", {}).items()
            if row.get("passed") and (row.get("speed_ratio") or 0) > 1.0
        }
    _VENDOR_CACHE["rows"] = rows
    return rows


def missing_intrinsics(op: str, proven: set | None = None) -> list:
    proven_set = proven if proven is not None else proven_intrinsics()
    best = None
    for _expr, requires in POINTWISE_CANDIDATES.get(op, []):
        gap = sorted(set(requires) - proven_set)
        if best is None or len(gap) < len(best):
            best = gap
    return best or []


def classify_op(name: str) -> tuple[str | None, str | None]:
    """``(vocabulary_key, None)`` when synthesizable NOW, ``(None, reason)`` when not.

    Total on the pointwise class: unknown names are the region boundary
    (``not_pointwise_or_unknown``); known-but-unproven ops name exactly
    the intrinsic gap the probe must close. Both are logged, never silent.
    """

    key = OP_ALIASES.get(name)
    if key is None:
        return None, f"not_pointwise_or_unknown: {name}"
    if key in resolve_vocabulary():
        return key, None
    gap = missing_intrinsics(key)
    return None, f"intrinsic_unavailable: {key} needs {gap or 'device op proof'} (probe dump: {_find_probe_dump() or 'absent'})"


def epilogue_signature(ops: tuple, bias: bool) -> str:
    payload = json.dumps({"v": VOCABULARY_VERSION, "bias": bias, "ops": list(ops)})
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


def synthesize_kernel_source(ops: tuple, bias: bool) -> tuple:
    """``(source_text, None)`` or ``(None, reject_reason)`` — direct style.

    One ``@ct.kernel`` per file; the mma tile loop is the proven fixed
    part, the epilogue is compiled from the op sequence. No hand-written
    per-activation kernels anywhere downstream of this function.
    """

    vocabulary = resolve_vocabulary()
    exprs = []
    for op in ops:
        key, reason = classify_op(op)
        if key is None:
            return None, reason
        exprs.append(vocabulary[key]["expr"])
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
