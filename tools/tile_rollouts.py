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

Evidence is a value here too: the admission allowlist is DERIVED from a
``lowering_evidence.Evidence`` the DRIVER loaded at its boundary
(``ct_allowlist(evidence)``) — never from an ambient probe-dump search —
so the same candidate cannot be accepted on one host and rejected on
another without the ledger rows naming the differing evidence. There is
no hand cap on the proven set: structural intrinsics plus EVERY
device-proven compute intrinsic (through the declared probe-name ->
ct-name alias map) are admissible, so the filter grows with the
evidence, by construction. ``log_rollout`` takes the ledger path from
the caller, stamps schema + evidence identity + time into every record,
and appends under an exclusive lock (concurrent rollout processes no
longer lose each other's records).

Acceptance here means "admitted to the candidate set": device truth is
still decided by the measure harness's parity gate and portfolio floor on
a FRESH draw — never by this validator alone.
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import time
from pathlib import Path

from cutile_kernels import TK, TM, TN
from direct_style import write_json_atomic
from lowering_evidence import Evidence

ROLLOUT_SCHEMA = 1

# Structural intrinsics: the kernel scaffold itself (loads, stores, mma,
# tile arithmetic). Compute intrinsics are NOT listed here — they come
# from the evidence.
CT_STRUCTURAL = {
    "kernel", "load", "store", "mma", "zeros", "astype",
    "num_tiles", "bid", "float32", "bfloat16", "Constant",
}

# The declared probe-name -> ct-attribute alias map (the where_compare
# joint probe proves ct.where plus tile comparison). Aliases live HERE,
# once — not as a consumer branch.
PROBE_TO_CT = {"where_compare": "where"}


def ct_allowlist(evidence: Evidence) -> set:
    """Structural intrinsics plus every device-PROVEN compute intrinsic.

    ``evidence`` is the value the driver loaded once at its boundary
    (``lowering_evidence.load_evidence``); the admission set is derived
    from ``evidence.proven`` through ``PROBE_TO_CT`` — no hand list caps
    it, so a newly probed-and-proven intrinsic is admissible immediately.
    """

    return CT_STRUCTURAL | {PROBE_TO_CT.get(name, name) for name in evidence.proven}


def cell_document(region: dict, kernel_source: str, sample: str) -> str:
    """The boring canonical cell representation a rollout receives.

    The contract text renders tile shapes from the live constants
    (cutile_kernels.TM/TN/TK) and the region's structured obligation
    records — never hand-copied prose that a shape change would strand.
    """

    return "\n".join([
        f"# Tile cell: {sample} :: {region.get('site')}",
        f"owner: {region.get('owner')}  rung: {region.get('rung')}  ops: {region.get('ops')}",
        f"obligations: {json.dumps(region.get('obligations'))}",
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
        f"- tiles: TM,TN,TK = {TM},{TN},{TK}; grid covers padded M and full N.",
        "- semantics must remain: C = epilogue(A @ B + bias); any absorbed",
        "  neighbor must preserve its dependency relation (pointwise absorbs",
        "  freely; anything else must be justified as a relation-class claim).",
    ])


def validate_candidate(source: str, allowlist: set) -> tuple:
    """Static in-IR admission: ``(ok, reasons)``. Re-parse, never run.

    ``allowlist`` is REQUIRED — build it with ``ct_allowlist(evidence)``
    at the driver boundary. There is no ambient default: an admission
    decision always names the evidence that authorized it.
    """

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


def log_rollout(record: dict, ledger_path: Path, evidence: Evidence) -> None:
    """Append one candidate outcome to the AOT rollout ledger.

    The ledger PATH is the caller's (driver/CLI boundary — no __file__
    layout ambience: repo and flat-deploy runs write wherever the driver
    says, and the driver says so on the record of the round). Every
    record is stamped with the rollout schema version, the evidence
    identity that produced its verdict, and the wall time — accept/reject
    statistics never again aggregate across silently different admission
    sets. The read-modify-write runs under an exclusive flock so
    concurrent rollout processes cannot lose each other's records.
    """

    ledger_path = Path(ledger_path)
    stamped = dict(record)
    stamped.setdefault("schema", ROLLOUT_SCHEMA)
    stamped.setdefault("unix", int(time.time()))
    stamped.setdefault("evidence", dict(evidence.identity))
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    with open(lock_path, "w") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        try:
            ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"rollouts": []}
            ledger["rollouts"].append(stamped)
            write_json_atomic(ledger_path, ledger)
        finally:
            fcntl.flock(lock_handle, fcntl.LOCK_UN)


def source_hash(source: str) -> str:
    return hashlib.sha1(source.encode()).hexdigest()[:12]
