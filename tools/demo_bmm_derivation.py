"""Demo: the batched-contraction (bmm) derivation path, end to end.

Traces two batched programs through ``trace_contraction_program`` —
plain ``torch.bmm`` and a softmax-free scaled attention score
``bmm(q, k.transpose(1, 2)) * 0.125`` — at (16, 257, 64) x (16, 64, 257)
frames, then shows three facts per case:

1. the traced program summary (placeholders, shapes, contraction record
   with its ``batched`` flag, step prims, output identity);
2. the NAMED rejection ``synthesize_program_kernel`` returns against the
   actual evidence: no device has probed either 3D tile-load form
   (tile_load_3d_index / tile_load_3d_flat), so the bmm schema refuses
   itself by name — that rejection is the current truthful outcome;
3. the WOULD-BE kernel source, rendered under an explicitly hypothetical
   in-memory Evidence value that assumes ``tile_load_3d_index`` proved.
   The evidence gap is reported as its own field; the hypothetical
   identity is stamped into the rendered SIGNATURE so the source
   self-describes as unlicensed. Nothing is published to any kernel
   store and no probe dump is written or edited — only a GPU probe run
   may produce that evidence.

The dump view here is READ-ONLY and bypasses ``load_evidence``'s
running-device gate deliberately: this demo derives sources and
rejections without launching anything, so it can run on a CUDA-less
host. Measurement paths must keep using ``load_evidence``.

Run from tools/: ``../.venv/bin/python3 demo_bmm_derivation.py``
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import torch

from lowering_evidence import Evidence, PROVEN_BASELINE
from lowering_semantics import trace_contraction_program
from tile_synthesis import synthesize_program_kernel

PROBE_DUMP = (Path(__file__).resolve().parent.parent
              / "figures" / "vine_lowering" / "tile_intrinsic_probe.json")
BMM_FORMS = ("tile_load_3d_index", "tile_load_3d_flat")


def dump_view_evidence(kernel_dir: Path) -> tuple:
    """READ-ONLY Evidence value over the committed probe dump.

    ``(Evidence, note)`` — the note names any degradation (missing or
    unparseable dump), in which case the value carries only the
    committed baseline. Never writes; never consults the running device
    (see module docstring for why that is admissible here only).
    """

    if not PROBE_DUMP.exists():
        identity = {"path": str(PROBE_DUMP), "sha256": None, "device": None,
                    "unix": None, "schema": None}
        return (Evidence(probe={}, identity=identity, kernel_dir=kernel_dir,
                         proven=set(PROVEN_BASELINE), vendor={}),
                "probe_dump_missing: baseline-only evidence view")
    raw = PROBE_DUMP.read_bytes()
    try:
        parsed = json.loads(raw)
    except Exception:
        identity = {"path": str(PROBE_DUMP), "sha256": hashlib.sha256(raw).hexdigest(),
                    "device": None, "unix": None, "schema": None}
        return (Evidence(probe={}, identity=identity, kernel_dir=kernel_dir,
                         proven=set(PROVEN_BASELINE), vendor={}),
                "probe_dump_unparseable: baseline-only evidence view")
    proven = set(PROVEN_BASELINE) | {
        name for name, row in (parsed.get("intrinsics") or {}).items()
        if isinstance(row, dict) and row.get("available")}
    identity = {"path": str(PROBE_DUMP), "sha256": hashlib.sha256(raw).hexdigest(),
                "device": parsed.get("device"), "unix": parsed.get("unix"),
                "schema": parsed.get("schema")}
    return Evidence(probe=parsed, identity=identity, kernel_dir=kernel_dir,
                    proven=proven, vendor={}), None


def hypothetical_evidence(actual: Evidence) -> Evidence:
    """In-memory Evidence assuming tile_load_3d_index proved — for
    RENDERING the would-be source only. The identity says so loudly, and
    it is stamped into the rendered SIGNATURE, so the source can never
    pass for a licensed kernel. Never persisted anywhere."""

    identity = {
        "path": "<hypothetical: tile_load_3d_index assumed proven — no device evidence exists>",
        "sha256": None,
        "device": actual.identity.get("device"),
        "unix": None, "schema": None}
    return Evidence(probe={}, identity=identity, kernel_dir=actual.kernel_dir,
                    proven=set(actual.proven) | {"tile_load_3d_index"}, vendor={})


def summarize(program: dict) -> dict:
    return {
        "placeholders": program["placeholders"],
        "shapes": [list(s) for s in program["shapes"]],
        "dtypes": program["dtypes"],
        "contraction": program["contraction"],
        "steps": {name: step["prim"] for name, step in program["steps"].items()},
        "order": [f"{kind}:{name}" for kind, name in program["order"]],
        "outputs": program["outputs"],
        "output_meta": {name: {"shape": list(meta["shape"]), "dtype": meta["dtype"]}
                        for name, meta in program.get("output_meta", {}).items()},
        "out_dtype": program.get("out_dtype"),
    }


def main() -> None:
    scratch = Path(tempfile.mkdtemp(prefix="bmm_demo_"))  # never written into
    actual, view_note = dump_view_evidence(scratch)
    would_be = hypothetical_evidence(actual)
    evidence_gap = (
        "neither tile_load_3d_index nor tile_load_3d_flat is proven in "
        f"{actual.identity.get('path')} (device={actual.identity.get('device')}); "
        "the source below is rendered under a hypothetical in-memory evidence "
        "value and is NOT publishable — only a GPU probe run can close the gap")
    print(json.dumps({"probe_dump": str(PROBE_DUMP), "view_note": view_note,
                      "proven": sorted(actual.proven),
                      "bmm_forms_probed": sorted(BMM_FORMS),
                      "bmm_forms_proven": sorted(set(BMM_FORMS) & actual.proven)}))

    cases = (
        ("bmm", lambda a, b: torch.bmm(a, b),
         (torch.zeros(16, 257, 64, dtype=torch.bfloat16),
          torch.zeros(16, 64, 257, dtype=torch.bfloat16))),
        ("scaled_qk_t", lambda q, k: torch.bmm(q, k.transpose(1, 2)) * 0.125,
         (torch.zeros(16, 257, 64, dtype=torch.bfloat16),
          torch.zeros(16, 257, 64, dtype=torch.bfloat16))),
    )

    for name, fn, inputs in cases:
        program, trace_reason = trace_contraction_program(fn, inputs)
        if program is None:
            print(json.dumps({"case": name, "trace_rejection": trace_reason}))
            continue
        print(json.dumps({"case": name, "traced_program": summarize(program)}))

        _, _, rejection = synthesize_program_kernel(program, actual)
        print(json.dumps({"case": name, "rejection": rejection}))

        source, sig, render_reason = synthesize_program_kernel(program, would_be)
        if source is None:
            print(json.dumps({"case": name, "would_be_render_failed": render_reason}))
            continue
        print(json.dumps({"case": name, "would_be_sig": sig,
                          "evidence_gap": evidence_gap}))
        print(f"--- would-be kernel source [{name}] " + "-" * 38)
        print(source)


if __name__ == "__main__":
    main()
