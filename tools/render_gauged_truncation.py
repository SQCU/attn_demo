"""Gauged lifting truncation, rendered as video — the checkable medium.

Composes the honest parts already on record: the Paeth three-shear
exact-permutation gauge (canonicalize by (theta, shear); invertible,
Parseval-exact lattice permutation), the analytic probe's Haar
analysis / zerotree statistic / truncation-by-deletion, and x264
streaming.  Per frame, both bases truncate the SAME content:

  identity:  frame -> analyze -> ZTC -> synthesize
  gauged:    frame -> canonicalize -> analyze -> ZTC -> synthesize
             -> inverse gauge

Two truncation regimes per basis: the mid anchor (3e-2 RMS) and a
matched row budget (both bases capped at the identity basis's
aligned-pose retained count, measured at frame 0).  The gauge program
(theta, shear per frame) is emitted as header-operand metadata in the
receipt, never embedded in any coefficient payload.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.render_spinner_ztc_probe import (
    _RENDER_EPSILON,
    analyze,
    descendant_maxima,
    document_rms,
    histogram_w1,
    keep_masks,
    open_encoder,
    render_board,
    synthesize,
    truncate,
    write_frame,
)
from tools.render_spinner_gauged_carrier_probe import (
    apply_passes,
    gauge_passes,
    invert_passes,
)


def budget_masks(maxima, rms: float, budget: int):
    """Ancestor-closed top-``budget`` rows by the zerotree statistic.

    The pooled maxima are monotone up the tree, so any value threshold
    yields an ancestor-closed set; the threshold is the ``budget``-th
    largest statistic value across all levels.
    """

    flat = torch.cat([m.reshape(-1) for m in maxima])
    if budget >= flat.numel():
        return [torch.ones_like(m, dtype=torch.bool) for m in maxima]
    threshold = torch.topk(flat, budget, largest=True).values[-1]
    return [m >= threshold for m in maxima]


def truncate_frame(frame: torch.Tensor, levels: int, masks_of):
    approximation, details = analyze(frame, levels)
    rms = document_rms(approximation, details)
    maxima = descendant_maxima(details)
    masks = masks_of(maxima, rms)
    rows = int(sum(int(m.sum().item()) for m in masks))
    image = synthesize(approximation, truncate(details, masks))
    return image, rows


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--frames", type=int, default=192)
    parser.add_argument("--rate", type=int, default=24)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=ROOT / "figures" / "gauged_truncation",
    )
    arguments = parser.parse_args()
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    size, levels = arguments.size, arguments.levels

    # Matched budget: identity basis at the aligned pose (frame 0).
    frame0, _, _ = render_board(0, arguments.frames, size)
    approximation0, details0 = analyze(frame0, levels)
    rms0 = document_rms(approximation0, details0)
    budget = int(sum(
        int(m.sum().item())
        for m in keep_masks(descendant_maxima(details0), rms0, _RENDER_EPSILON)
    ))

    names = (
        "gt",
        "ztc_identity_mideps",
        "ztc_gauged_mideps",
        "ztc_identity_budget",
        "ztc_gauged_budget",
    )
    sinks = {
        name: open_encoder(out / f"{name}.mp4", size, arguments.rate)
        for name in names
    }
    series = {
        "budget": budget,
        "gauge_program": [],  # header-operand metadata: (theta, shear)/frame
        "rows_identity_mideps": [],
        "rows_gauged_mideps": [],
        "rows_identity_budget": [],
        "rows_gauged_budget": [],
        "mse_identity_mideps": [],
        "mse_gauged_mideps": [],
        "mse_identity_budget": [],
        "mse_gauged_budget": [],
        "w1_identity_budget": [],
        "w1_gauged_budget": [],
    }

    def mideps(maxima, rms):
        return keep_masks(maxima, rms, _RENDER_EPSILON)

    def capped(maxima, rms):
        return budget_masks(maxima, rms, budget)

    for index in range(arguments.frames):
        frame, theta, shear = render_board(index, arguments.frames, size)
        series["gauge_program"].append([theta, shear])
        write_frame(sinks["gt"], frame)

        passes = gauge_passes(theta, shear, size)
        canonical = apply_passes(frame, passes)

        for tag, masks_of in (("mideps", mideps), ("budget", capped)):
            identity_image, identity_rows = truncate_frame(
                frame, levels, masks_of
            )
            canonical_image, gauged_rows = truncate_frame(
                canonical, levels, masks_of
            )
            gauged_image = invert_passes(canonical_image, passes)
            write_frame(sinks[f"ztc_identity_{tag}"], identity_image)
            write_frame(sinks[f"ztc_gauged_{tag}"], gauged_image)
            series[f"rows_identity_{tag}"].append(identity_rows)
            series[f"rows_gauged_{tag}"].append(gauged_rows)
            series[f"mse_identity_{tag}"].append(
                float((identity_image - frame).square().mean().item())
            )
            series[f"mse_gauged_{tag}"].append(
                float((gauged_image - frame).square().mean().item())
            )
            if tag == "budget":
                series["w1_identity_budget"].append(
                    histogram_w1(frame[..., None], identity_image[..., None])
                )
                series["w1_gauged_budget"].append(
                    histogram_w1(frame[..., None], gauged_image[..., None])
                )

    for encoder in sinks.values():
        encoder.stdin.close()
        encoder.wait()
    (out / "receipt.json").write_text(json.dumps(series, indent=2))
    for key in ("rows_identity_mideps", "rows_gauged_mideps"):
        values = series[key]
        print(key, "min", min(values), "max", max(values))
    for key in ("mse_identity_budget", "mse_gauged_budget"):
        values = torch.tensor(series[key])
        print(key, "mean", float(values.mean()), "max", float(values.max()))
    print("budget", budget)


if __name__ == "__main__":
    main()
