"""Demo: derive a row-reduce (layer_norm) kernel from a traced torch program.

__main__ demo ONLY — traces F.layer_norm over a (2, 257, 512) input with
weight and bias through trace_rowreduce_program, then renders the
derived kernel in INSPECTION mode: the traced program summary, the
WOULD-BE kernel source, and the evidence verdict are printed as separate
fields, so a human can read the code before the device probe has proven
the reduction intrinsics. Ending at "intrinsic_unavailable: needs [...]"
on a host whose probe dump predates the row-reduce probes is the CORRECT
outcome, not a failure.

Run from the tools/ directory (flat sibling imports):

    ../.venv/bin/python3 demo_rowreduce_derivation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from direct_style import attempt
from lowering_evidence import load_evidence
from lowering_semantics import trace_rowreduce_program
from tile_synthesis import render_rowreduce_kernel, synthesize_rowreduce_kernel


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    probe_path = root / "figures/vine_lowering/tile_intrinsic_probe.json"
    kernel_dir = root / "figures/vine_lowering/tile_kernels"

    x = torch.zeros(2, 257, 512)
    weight = torch.zeros(512)
    bias = torch.zeros(512)

    def layer_norm(x, weight, bias):
        return F.layer_norm(x, (512,), weight, bias, eps=1e-6)

    program, trace_reason = trace_rowreduce_program(layer_norm, (x, weight, bias))
    if program is None:
        print(json.dumps({"trace": trace_reason}))
        return
    summary = {
        "placeholders": program["placeholders"],
        "shapes": [list(s) for s in program["shapes"]],
        "dtypes": program["dtypes"],
        "reductions": program["reductions"],
        "steps": program["steps"],
        "outputs": program["outputs"],
        "output_meta": program["output_meta"],
        "out_dtype": program["out_dtype"],
    }
    print("traced program:")
    print(json.dumps(summary, indent=1, default=str))
    print()

    # Evidence: the committed dump names its own device (this host may
    # have no GPU); the loader's device comparison is honored against
    # the dump's recorded name, exactly as emit_sheaf_sections defaults.
    dump_device, read_error = attempt(
        lambda: json.loads(probe_path.read_text()).get("device"))
    if read_error is not None:
        print(json.dumps({"evidence": f"probe_dump_unreadable: {read_error}"}))
        return
    evidence, evidence_error = load_evidence(probe_path, kernel_dir, dump_device)
    if evidence_error is not None:
        print(json.dumps({"evidence": f"refused: {evidence_error}"}))
        return

    rendered = render_rowreduce_kernel(program, evidence)
    if rendered["reason"] is not None:
        print(json.dumps({"synthesis": rendered["reason"]}))
        return
    print("would-be kernel source (inspection mode — publication stays gated):")
    print(rendered["source"])
    print()
    source, sig, strict_reason = synthesize_rowreduce_kernel(program, evidence)
    print(json.dumps({
        "sig": rendered["sig"],
        "required_intrinsics": rendered["required"],
        "evidence_gap": rendered["gap"],
        "strict_synthesis": (f"synthesized sig={sig}" if source is not None
                             else strict_reason),
    }, indent=1))


if __name__ == "__main__":
    main()
