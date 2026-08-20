"""LLM-rollout harness over dumped tile regions: propose, validate in-IR, log.

The region dump (form_tile_regions) is a canonical cell representation:
kernel source + typed region + neighboring spans. This module (1) spools
a cell into a prompt-able document, (2) statically validates proposed
kernel rewrites/sedimentations by RE-PARSING them with compiler tools —
AST discipline, intrinsic allowlist, tile shape/store contracts — with no
device compile in the loop, and (3) logs every candidate (accepted or
rejected, with reasons) into an AOT rollout ledger for statistical and
retrospective review. Rejected candidates are data, not waste: a rejected
intrinsic is a probe target; a rejected shape discipline is a vocabulary
gap.

Acceptance here means "admitted to the candidate set": device truth is
still decided by the measure harness's parity gate and portfolio floor on
a FRESH draw — never by this validator alone.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from direct_style import write_json_atomic

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROLLOUT_LEDGER = PROJECT_ROOT / "figures" / "vine_lowering" / "tile_rollouts.json"

# Intrinsics our committed kernels prove on-device, plus tile arithmetic.
# Anything outside is rejected as unproven_intrinsic — a probe queue, not sin.
CT_STRUCTURAL = {
    "kernel", "load", "store", "mma", "zeros", "astype",
    "num_tiles", "bid", "float32", "bfloat16", "Constant",
}


def ct_allowlist() -> set:
    """Structural intrinsics plus every device-PROVEN compute intrinsic.

    Coupled to the probe evidence (tile_synthesis.proven_intrinsics), so
    the admission filter's accepted set grows with the same metadata that
    grows the synthesis vocabulary — filters and mappers move together,
    by construction.
    """

    from tile_synthesis import proven_intrinsics

    proven = proven_intrinsics()
    if "where_compare" in proven:  # the joint probe proves ct.where + tile compare
        proven = proven | {"where"}
    named = {"tanh", "exp", "maximum", "minimum", "where", "abs", "sqrt", "log", "erf"}
    return CT_STRUCTURAL | (named & proven)


def cell_document(region: dict, kernel_source: str, sample: str) -> str:
    """The boring canonical cell representation a rollout receives."""

    return "\n".join([
        f"# Tile cell: {sample} :: {region.get('site')}",
        f"owner: {region.get('owner')}  rung: {region.get('rung')}  ops: {region.get('ops')}",
        f"obligations: {region.get('obligations')}",
        "",
        "## Current synthesized kernel (cuTile-level IR)",
        "```python",
        kernel_source.rstrip(),
        "```",
        "",
        "## Downstream neighborhood (sedimentation candidates, nearest first)",
        json.dumps(region.get("neighbors", {}), indent=1),
        "",
        "## Contract",
        "- inputs: A (M,K) bf16 activations; B (K,N) bf16 weight (pre-transposed);",
        "  optional Bias (1,N) bf16; C (M,N) bf16 out; fp32 accumulate.",
        "- tiles: TM,TN,TK = 128,128,64; grid covers padded M and full N.",
        "- semantics must remain: C = epilogue(A @ B + bias); any absorbed",
        "  neighbor must preserve its dependency relation (pointwise absorbs",
        "  freely; anything else must be justified as a relation-class claim).",
    ])


def validate_candidate(source: str, allowlist: set | None = None) -> tuple:
    """Static in-IR admission: ``(ok, reasons)``. Re-parse, never run."""

    allowlist = ct_allowlist() if allowlist is None else allowlist
    reasons: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return False, [f"syntax: {error}"]

    kernel_functions = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
            if names != ["cuda.tile"]:
                reasons.append(f"import_outside_ct: {names}")
        elif isinstance(node, ast.ImportFrom):
            reasons.append(f"import_from_forbidden: {node.module}")
        elif isinstance(node, ast.FunctionDef):
            decorated = any(
                isinstance(d, ast.Attribute) and d.attr == "kernel" for d in node.decorator_list
            )
            if decorated:
                kernel_functions.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            pass  # SIGNATURE constants
        elif isinstance(node, ast.Expr):
            # Only literal expressions (docstrings) — a bare call at module
            # top level is a side effect (mutation-family escape, closed by
            # the open-collection admission measurement).
            if not isinstance(node.value, ast.Constant):
                reasons.append(f"toplevel_expression_forbidden: {type(node.value).__name__}")
        else:
            reasons.append(f"toplevel_forbidden: {type(node).__name__}")
    if len(kernel_functions) < 1:
        reasons.append("no_ct_kernel_function")

    loads = stores = 0
    for fn in kernel_functions:
        for node in ast.walk(fn):
            if isinstance(node, ast.While):
                reasons.append("while_forbidden")
            if isinstance(node, (ast.Try, ast.With, ast.Raise, ast.Assert)):
                reasons.append(f"statement_forbidden: {type(node).__name__}")
            if isinstance(node, ast.Call):
                fun = node.func
                if isinstance(fun, ast.Attribute) and isinstance(fun.value, ast.Name) and fun.value.id == "ct":
                    if fun.attr not in allowlist:
                        reasons.append(f"unproven_intrinsic: ct.{fun.attr}")
                    if fun.attr == "load":
                        loads += 1
                    if fun.attr == "store":
                        stores += 1
                elif isinstance(fun, ast.Name):
                    if fun.id not in ("range",):
                        reasons.append(f"call_forbidden: {fun.id}")
                elif isinstance(fun, ast.Attribute):
                    reasons.append(f"attr_call_forbidden: {ast.dump(fun)[:60]}")
    if kernel_functions and loads < 2:
        reasons.append("too_few_loads (a GEMM region reads at least A and B)")
    if kernel_functions and stores < 1:
        reasons.append("no_store")
    return (not reasons), sorted(set(reasons))


def log_rollout(record: dict) -> None:
    """Append one candidate outcome to the AOT rollout ledger."""

    ledger = json.loads(ROLLOUT_LEDGER.read_text()) if ROLLOUT_LEDGER.exists() else {"rollouts": []}
    ledger["rollouts"].append(record)
    write_json_atomic(ROLLOUT_LEDGER, ledger)


def source_hash(source: str) -> str:
    return hashlib.sha1(source.encode()).hexdigest()[:12]
