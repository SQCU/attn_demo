"""Evidence is a value: the single loader for device-probe evidence.

The census's founding failure class was scenery-borne evidence — probe
dumps discovered by candidate-path search, mtime heuristics, module
caches, and fail-open device checks, consumed ambiently by every layer
below the process boundary (round 213619550: a stale sibling copy
silently emptied the vendor rung on the measure host). This module
abolishes that: NOTHING below the process boundary discovers files,
reads env vars, or caches file contents. ``load_evidence`` runs ONCE at
a named boundary (CLI flag / manifest header), produces an ``Evidence``
VALUE that flows through signatures, and stamps the evidence identity
{path, sha256, device, unix, schema} so every derived artifact — kernel
files, decision records, ledger rows — can name the evidence that
authorized it.

Fail CLOSED, with distinct reasons: a missing dump, an unreadable or
unparseable dump, an unsupported schema, an unstamped or mismatched
device, and an unknown running device each return their own coded
reason. There is no default that reads scenery and no exception path
that authorizes anything.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

from direct_style import error_string

# Probe-dump schema versions this loader understands. ``None`` admits
# pre-versioned dumps (the probe stamps ``schema`` going forward); an
# unknown version is refused loudly instead of degrading to silent-empty.
EVIDENCE_SCHEMA_SUPPORTED = (None, 1)

# Intrinsics proven by committed, device-measured kernels before any
# probe run; the probe extends this set, never replaces it.
PROVEN_BASELINE = frozenset({"tanh", "exp"})

# torch._addmm_activation's API surface, declared exactly ONCE in the
# codebase: the vendor epilogue is selected by a use_gelu flag, so the
# only torch-level ops the vendor mechanism can express are these two.
# This is an API constraint of torch, not derivable evidence — the one
# kind of table we are allowed to own at this level.
VENDOR_FLAG = {"relu": False, "gelu": True}


class Evidence(NamedTuple):
    """The probe evidence as a value, with its identity attached.

    probe:      the parsed dump, verbatim.
    identity:   {path, sha256, device, unix, schema} — stamped into every
                artifact derived from this evidence.
    kernel_dir: the content-addressed kernel store this evidence
                authorizes writes into (a value, never an env read).
    proven:     intrinsic names proven on THIS device (baseline + probe
                intrinsics rows with ``available``).
    vendor:     vendor-epilogue rows admitted for THIS device (``passed``
                AND measured ``speed_ratio`` > 1.0).
    """

    probe: dict
    identity: dict
    kernel_dir: Path
    proven: set
    vendor: dict


def load_evidence(probe_path, kernel_dir, running_device,
                  expected_sha256: str | None = None) -> tuple:
    """``(Evidence, None)`` or ``(None, reason)`` — the ONE evidence read.

    ``probe_path`` and ``kernel_dir`` arrive from a boundary (CLI flag or
    manifest header), never from discovery. ``running_device`` is the
    caller's ``torch.cuda.get_device_name(0)`` string: probe evidence is
    a per-device fact, so an unknown running device or a mismatch fails
    CLOSED — never the old ``except: pass`` fail-open. ``expected_sha256``
    (optional, from a manifest that pinned the dump's content) makes a
    content mismatch a refusal rather than a silent substitution.
    """

    if probe_path is None:
        return None, "probe_dump_unspecified: no probe-dump path reached the loader"
    if kernel_dir is None:
        return None, "kernel_dir_unspecified: no kernel-store path reached the loader"
    path = Path(probe_path)
    if not path.exists():
        return None, f"probe_dump_missing: {path}"
    try:
        raw = path.read_bytes()
        sha256 = hashlib.sha256(raw).hexdigest()
    except Exception as error:
        return None, f"probe_dump_hash_failed: {path} ({error_string(error, 120)})"
    if expected_sha256 is not None and sha256 != expected_sha256:
        return None, (f"probe_sha_mismatch: {path} has sha256={sha256[:12]}..., "
                      f"boundary pinned {expected_sha256[:12]}...")
    try:
        probe = json.loads(raw)
    except Exception as error:
        return None, f"probe_dump_unparseable: {path} ({error_string(error, 120)})"
    if not isinstance(probe, dict):
        return None, f"probe_dump_unparseable: {path} (top level is {type(probe).__name__}, not object)"
    schema = probe.get("schema")
    if schema not in EVIDENCE_SCHEMA_SUPPORTED:
        return None, (f"probe_schema_unsupported: {schema!r} "
                      f"(loader supports {EVIDENCE_SCHEMA_SUPPORTED})")
    probe_device = probe.get("device")
    if not probe_device:
        return None, f"probe_device_unstamped: {path} carries no device identity"
    if running_device is None:
        return None, ("running_device_unknown: cannot compare against probe device "
                      f"{probe_device!r}; per-device evidence fails closed")
    if probe_device != running_device:
        return None, f"device_mismatch: probe={probe_device!r} running={running_device!r}"

    proven = set(PROVEN_BASELINE)
    for name, row in (probe.get("intrinsics") or {}).items():
        if isinstance(row, dict) and row.get("available"):
            proven.add(name)
    vendor = {}
    for op, row in (probe.get("vendor_epilogues") or {}).items():
        if isinstance(row, dict) and row.get("passed") and (row.get("speed_ratio") or 0) > 1.0:
            vendor[op] = row

    identity = {
        "path": str(path),
        "sha256": sha256,
        "device": probe_device,
        "unix": probe.get("unix"),
        "schema": schema,
    }
    evidence = Evidence(probe=probe, identity=identity, kernel_dir=Path(kernel_dir),
                        proven=proven, vendor=vendor)
    return evidence, None
