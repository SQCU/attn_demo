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
import json

from direct_style import error_string
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = PROJECT_ROOT / "figures" / "vine_lowering" / "benchmark_samples" / "timm-dynamic2"

L2_BYTES = 96 * (1 << 20)      # RTX 5090 class
SMEM_BYTES = 227 * (1 << 10)   # per-SM usable shared (sm_120)
BOUNDARY_US = 3.0              # conservative per-kernel launch+drain estimate


def activation_profile(name: str, batch: int = 8) -> dict:
    import timm

    model = timm.create_model(name, pretrained=False).eval()
    size = model.default_cfg["input_size"]
    live_bytes = []
    max_single = [0]

    def hook(module, inputs, output):
        tensors = output if isinstance(output, (tuple, list)) else (output,)
        total = 0
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor):
                nbytes = tensor.numel() * 2  # bf16 execution
                total += nbytes
                max_single[0] = max(max_single[0], nbytes)
        if total:
            live_bytes.append(total)

    handles = [m.register_forward_hook(hook) for m in model.modules() if len(list(m.children())) == 0]
    with torch.inference_mode():
        model(torch.randn(batch, *size))
    for handle in handles:
        handle.remove()
    weight_bytes = sum(p.numel() * 2 for p in model.parameters())
    # live-set approximation: producer + consumer alive simultaneously,
    # plus one skip connection of the largest activation.
    max_boundary = max(live_bytes) if live_bytes else 0
    return {
        "weight_bytes": weight_bytes,
        "max_activation_bytes": max_single[0],
        "max_boundary_live_bytes": 2 * max_boundary + max_single[0],
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="*", default=None, help="frozen round row files to scan for small models")
    parser.add_argument("--tax-threshold", type=float, default=0.25, help="min boundary-tax fraction to report as crushable")
    arguments = parser.parse_args()
    row_files = arguments.rows or [str(p) for p in SAMPLES.glob("backend_round_*.json")]
    reports = []
    for row_file in row_files:
        for row in json.loads(Path(row_file).read_text()):
            model = row.get("model")
            kernels = row.get("inductor_kernels")
            inductor_ms = row.get("inductor_ms")
            if not model or not kernels or not inductor_ms:
                continue
            tax_ms = kernels * BOUNDARY_US / 1000.0
            tax_fraction = min(tax_ms / inductor_ms, 1.0)
            if tax_fraction < arguments.tax_threshold:
                continue
            try:
                profile = activation_profile(model)
            except Exception as error:
                profile = {"error": error_string(error)}
            working_set = profile.get("weight_bytes", 0) + profile.get("max_boundary_live_bytes", 0)
            report = {
                "model": model,
                "inductor_ms": inductor_ms,
                "kernels": kernels,
                "boundary_tax_ms": round(tax_ms, 3),
                "boundary_tax_fraction": round(tax_fraction, 3),
                **profile,
                "l2_resident": working_set and working_set < L2_BYTES,
                "working_set_mb": round(working_set / (1 << 20), 1) if working_set else None,
                "smem_stageable": profile.get("max_activation_bytes", 1 << 60) < SMEM_BYTES,
                "predicted_megakernel_ms": round(max(inductor_ms - tax_ms, inductor_ms * 0.2), 3),
                "predicted_crush_gain": round(inductor_ms / max(inductor_ms - tax_ms, inductor_ms * 0.2), 2),
            }
            reports.append(report)
            print(json.dumps({k: report[k] for k in ("model", "inductor_ms", "kernels", "boundary_tax_fraction", "working_set_mb", "l2_resident", "predicted_crush_gain")}))
    out = SAMPLES / "crush_certificates.json"
    out.write_text(json.dumps(reports, indent=1) + "\n")
    print(f"wrote {out} ({len(reports)} crushable candidates)")


if __name__ == "__main__":
    main()
