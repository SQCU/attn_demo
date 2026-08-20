"""Megakernel/PDL certificates for boundary-tax-dominated models.

For small models where the frozen rows show per-kernel time in the
launch-tax regime, compute — with no GPU and no new JIT — the typed
certificates for the crush ladder:

* **boundary tax estimate**: kernels (from the frozen Inductor
  counterfactual) x per-boundary overhead vs the measured wall time: the
  fraction of runtime that is seams, not math. This is the headroom PDL
  overlap (rung 1) and megakernelization (rung 2) attack.
* **L2-residency certificate**: max live activation bytes along the
  forward (CPU instance pass with hooks, batch matching the frozen rows)
  plus total weight bytes, against the device L2 budget. If the whole
  working set fits, a single persistent kernel with device-side barriers
  is legal and the entire boundary tax is recoverable.
* **SMEM-stageability**: max single activation against per-SM shared
  memory — the stronger certificate for tile-pipelined stages.

Outputs one row per model: measured ms, kernels, est boundary tax,
certificates, predicted crush headroom. Predictions land in the ledger
and are testable by later rungs; no intervention is implied without one.
"""

from __future__ import annotations

from argparse import ArgumentParser
from glob import glob
import json
from pathlib import Path

import torch

from device_model import BOUNDARY_US, L2_BYTES, SMEM_BYTES
from direct_style import attempt, write_json_atomic
from harness_numerics import BATCH
from sample_benchmark_callgraphs import OUT_ROOT, SUITE_DYNAMIC

# The live round's suite directory: frozen backend_round_*.json rows land
# here and the certificates are written beside them.
ROUND_DIR = OUT_ROOT / SUITE_DYNAMIC

# Predicted megakernel time can never drop below this fraction of the
# measured time (the crush-gain denominator floor).
MEGAKERNEL_FLOOR_FRACTION = 0.2


def activation_profile(name: str, batch: int = BATCH) -> dict:
    """Profile at harness_numerics.BATCH so "batch matching the frozen
    rows" is structural, not conventional."""

    import timm

    model = timm.create_model(name, pretrained=False).eval()
    size = model.default_cfg["input_size"]
    # One declared accumulator at the imposed hook boundary: the hook only
    # records per-tensor output bytes; totals and maxima derive after the
    # forward instead of riding a mutable cell inside the callback.
    output_nbytes: list[list[int]] = []

    def hook(module, inputs, output):
        tensors = output if isinstance(output, (tuple, list)) else (output,)
        rows = [tensor.numel() * 2 for tensor in tensors  # bf16 execution
                if isinstance(tensor, torch.Tensor)]
        if rows:
            output_nbytes.append(rows)

    handles = [m.register_forward_hook(hook) for m in model.modules() if len(list(m.children())) == 0]
    with torch.inference_mode():
        model(torch.randn(batch, *size))
    for handle in handles:
        handle.remove()
    weight_bytes = sum(p.numel() * 2 for p in model.parameters())
    max_single = max((nbytes for rows in output_nbytes for nbytes in rows), default=0)
    # live-set approximation: producer + consumer alive simultaneously,
    # plus one skip connection of the largest activation.
    max_boundary = max((sum(rows) for rows in output_nbytes if sum(rows)), default=0)
    return {
        "weight_bytes": weight_bytes,
        "max_activation_bytes": max_single,
        "max_boundary_live_bytes": 2 * max_boundary + max_single,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    # The row-file naming convention is an explicit, overridable glob
    # default instead of a constant baked into the certify stage.
    parser.add_argument("--rows", nargs="*",
                        default=[str(ROUND_DIR / "backend_round_*.json")],
                        help="glob(s) of frozen round row files to scan for small models")
    parser.add_argument("--tax-threshold", type=float, default=0.25, help="min boundary-tax fraction to report as crushable")
    arguments = parser.parse_args()
    row_files = [path for pattern in arguments.rows for path in sorted(glob(pattern))]
    if not row_files:
        # A glob matching nothing must not atomically overwrite the previous
        # certificates with [] (review finding: silent destruction path).
        print(f"no row files matched {arguments.rows}; leaving existing certificates untouched")
        return
    reports = []
    for row_file in row_files:
        # One corrupt frozen row file becomes a ledgered error row instead
        # of aborting the run and losing every accumulated report.
        rows, rows_error = attempt(lambda: json.loads(Path(row_file).read_text()))
        if rows_error is not None:
            reports.append({"row_file": row_file, "error": rows_error})
            continue
        for row in rows:
            model = row.get("model")
            kernels = row.get("inductor_kernels")
            inductor_ms = row.get("inductor_ms")
            if not model or not kernels or not inductor_ms:
                continue
            tax_ms = kernels * BOUNDARY_US / 1000.0
            tax_fraction = min(tax_ms / inductor_ms, 1.0)
            if tax_fraction < arguments.tax_threshold:
                continue
            report = {
                "model": model,
                "inductor_ms": inductor_ms,
                "kernels": kernels,
                "boundary_tax_ms": round(tax_ms, 3),
                "boundary_tax_fraction": round(tax_fraction, 3),
            }
            profile, profile_error = attempt(activation_profile, model)
            if profile_error is not None:
                # An errored profile publishes the measured fields and the
                # reason only — never certificate fields computed from
                # defaults beside real rows.
                report["error"] = profile_error
            else:
                working_set = profile["weight_bytes"] + profile["max_boundary_live_bytes"]
                floor_ms = inductor_ms * MEGAKERNEL_FLOOR_FRACTION
                report.update({
                    **profile,
                    "l2_resident": working_set and working_set < L2_BYTES,
                    "working_set_mb": round(working_set / (1 << 20), 1) if working_set else None,
                    "smem_stageable": profile["max_activation_bytes"] < SMEM_BYTES,
                    "predicted_megakernel_ms": round(max(inductor_ms - tax_ms, floor_ms), 3),
                    "predicted_crush_gain": round(inductor_ms / max(inductor_ms - tax_ms, floor_ms), 2),
                })
            reports.append(report)
            print(json.dumps({k: report[k] for k in ("model", "inductor_ms", "kernels", "boundary_tax_fraction", "working_set_mb", "l2_resident", "predicted_crush_gain", "error") if k in report}))
    out = ROUND_DIR / "crush_certificates.json"
    write_json_atomic(out, reports)
    print(f"wrote {out} ({len(reports)} crushable candidates)")


if __name__ == "__main__":
    main()
