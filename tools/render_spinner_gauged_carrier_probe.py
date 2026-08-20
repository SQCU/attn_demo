"""Gauged-carrier extension of the spinner probe: shears all the way down.

Each frame's pose (theta, shear) is canonicalized by an exact lattice
permutation before analysis: the 90-degree part of the rotation is a
signed permutation, the residual rotation is Paeth's three-shear
decomposition, and the scene shear merges into the adjacent x-shear, so
the whole gauge is four integer-shift passes.  A permutation is an
isometry, so the gauged analysis keeps orthonormal Parseval accounting
and exact truncation-by-deletion semantics; the transmitted gauge
program is two scalars per frame.

Measured against the identity carrier of
`tools/render_spinner_ztc_probe.py`: retained rows, interior retained
rows (borders carry wrap seams), delta-document rows on canonical
coefficients, the support tube, canonicalization residual, and exact
round-trip recovery through truncate-synthesize-restore.
"""

from argparse import ArgumentParser
import importlib.util
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_base = _load("render_spinner_ztc_probe", "tools/render_spinner_ztc_probe.py")


def shear_pass_x(frame: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """canonical[y, x] = frame[y, (x + shifts[y]) mod N]."""

    width = frame.shape[1]
    index = (
        torch.arange(width, dtype=torch.int64)[None, :] + shifts[:, None]
    ).remainder(width)
    return torch.gather(frame, 1, index)


def shear_pass_y(frame: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """canonical[y, x] = frame[(y + shifts[x]) mod N, x]."""

    height = frame.shape[0]
    index = (
        torch.arange(height, dtype=torch.int64)[:, None] + shifts[None, :]
    ).remainder(height)
    return torch.gather(frame, 0, index)


def signed_permutation_pass(
    frame: torch.Tensor,
    matrix: tuple[tuple[int, int], tuple[int, int]],
) -> torch.Tensor:
    """canonical[y, x] = frame[source(y, x)] for an exact signed permutation.

    The matrix acts on centered (x, y) with the half-integer center, which
    keeps every image of an integer coordinate an integer.
    """

    size = frame.shape[0]
    center = (size - 1) / 2.0
    coords = torch.arange(size, dtype=torch.float64)
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
    centered_x = grid_x - center
    centered_y = grid_y - center
    source_x = matrix[0][0] * centered_x + matrix[0][1] * centered_y + center
    source_y = matrix[1][0] * centered_x + matrix[1][1] * centered_y + center
    index = (
        source_y.round().to(torch.int64).remainder(size) * size
        + source_x.round().to(torch.int64).remainder(size)
    )
    return frame.reshape(-1)[index.reshape(-1)].reshape(size, size)


def gauge_passes(
    theta: float,
    shear: float,
    size: int,
) -> list[tuple[str, object]]:
    """Decompose the canonicalizing map into exact lattice passes.

    The render samples the board at F = Shear(s) . R(-theta) acting on
    (x, y); the canonical map is G = R(theta) . Shear(s)^-1 with
    R(theta) = R(k pi/2) . Paeth(phi), and the trailing Paeth x-shear
    merges with the scene unshear.  Passes are listed outermost first,
    which is the order they are applied to the image.
    """

    quarter = math.pi / 2.0
    k = round(theta / quarter) % 4
    phi = theta - round(theta / quarter) * quarter
    tangent = math.tan(phi / 2.0)
    center = (size - 1) / 2.0
    offsets = torch.arange(size, dtype=torch.float64) - center
    cos_k = int(round(math.cos(k * quarter)))
    sin_k = int(round(math.sin(k * quarter)))
    rotation_matrix = ((cos_k, -sin_k), (sin_k, cos_k))
    passes: list[tuple[str, object]] = [
        ("perm", rotation_matrix),
        ("x", (-tangent * offsets).round().to(torch.int64)),
        ("y", (math.sin(phi) * offsets).round().to(torch.int64)),
        ("x", ((shear - tangent) * offsets).round().to(torch.int64)),
    ]
    return passes


def apply_passes(frame: torch.Tensor, passes) -> torch.Tensor:
    current = frame
    for kind, operand in passes:
        if kind == "perm":
            current = signed_permutation_pass(current, operand)
        elif kind == "x":
            current = shear_pass_x(current, operand)
        else:
            current = shear_pass_y(current, operand)
    return current


def invert_passes(frame: torch.Tensor, passes) -> torch.Tensor:
    current = frame
    for kind, operand in reversed(passes):
        if kind == "perm":
            matrix = operand
            inverse = (
                (matrix[0][0], matrix[1][0]),
                (matrix[0][1], matrix[1][1]),
            )
            current = signed_permutation_pass(current, inverse)
        elif kind == "x":
            current = shear_pass_x(current, -operand)
        else:
            current = shear_pass_y(current, -operand)
    return current


def interior_count(masks, size: int) -> int:
    total = 0
    for level, mask in enumerate(masks):
        grid = size >> (level + 1)
        low = grid // 4
        high = 3 * grid // 4
        total += int(mask[low:high, low:high].sum().item())
    return total


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--frames", type=int, default=192)
    parser.add_argument("--rate", type=int, default=24)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=ROOT
        / "figures"
        / "training_evidence"
        / "spinner_gauged_carrier_probe",
    )
    arguments = parser.parse_args()
    size = arguments.size
    levels = arguments.levels
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    epsilon = _base._RENDER_EPSILON

    encoders = {
        name: _base.open_encoder(out / f"{name}.mp4", size, arguments.rate)
        for name in ("canonical", "gauged_ztc_restored")
    }

    reference, _, _ = _base.render_board(0, arguments.frames, size)
    previous_canonical_document = None
    identity_tube = None
    gauged_tube = None
    records = []
    worst_recovery = 0.0

    for index in range(arguments.frames):
        frame, theta, shear = _base.render_board(
            index,
            arguments.frames,
            size,
        )
        passes = gauge_passes(theta, shear, size)
        canonical = apply_passes(frame, passes)
        fine_frame, _, _ = _base.render_board(
            index,
            arguments.frames,
            size * 2,
        )
        fine_passes = gauge_passes(theta, shear, size * 2)
        halfpel = (
            apply_passes(fine_frame, fine_passes)
            .view(size, 2, size, 2)
            .mean(dim=(1, 3))
        )
        restored = invert_passes(canonical, passes)
        worst_recovery = max(
            worst_recovery,
            float((restored - frame).abs().max().item()),
        )

        record = {
            "theta": theta,
            "shear": shear,
            "canonicalization_residual": float(
                (canonical - reference).abs().mean().item()
            ),
        }
        for label, field in (
            ("identity", frame),
            ("gauged", canonical),
            ("halfpel", halfpel),
        ):
            approximation, details = _base.analyze(field, levels)
            rms = _base.document_rms(approximation, details)
            maxima = _base.descendant_maxima(details)
            masks = _base.keep_masks(maxima, rms, epsilon)
            record[f"{label}_retained"] = int(
                sum(mask.sum().item() for mask in masks)
            )
            record[f"{label}_interior"] = interior_count(masks, size)
            if label == "halfpel":
                continue
            if label == "identity":
                if identity_tube is None:
                    identity_tube = [mask.clone() for mask in masks]
                else:
                    identity_tube = [
                        tube | mask
                        for tube, mask in zip(identity_tube, masks)
                    ]
            else:
                if gauged_tube is None:
                    gauged_tube = [mask.clone() for mask in masks]
                else:
                    gauged_tube = [
                        tube | mask
                        for tube, mask in zip(gauged_tube, masks)
                    ]
                truncated = _base.truncate(details, masks)
                decoded = _base.synthesize(approximation, truncated)
                _base.write_frame(encoders["canonical"], canonical)
                _base.write_frame(
                    encoders["gauged_ztc_restored"],
                    invert_passes(decoded, passes),
                )
                if previous_canonical_document is not None:
                    prev_approximation, prev_details = (
                        previous_canonical_document
                    )
                    delta_details = [
                        (lh - plh, hl - phl, hh - phh)
                        for (lh, hl, hh), (plh, phl, phh) in zip(
                            details,
                            prev_details,
                        )
                    ]
                    delta_approximation = approximation - prev_approximation
                    delta_rms = _base.document_rms(
                        delta_approximation,
                        delta_details,
                    )
                    if delta_rms > 0.0:
                        delta_maxima = _base.descendant_maxima(delta_details)
                        delta_masks = _base.keep_masks(
                            delta_maxima,
                            delta_rms,
                            epsilon,
                        )
                        record["gauged_delta_retained"] = int(
                            sum(mask.sum().item() for mask in delta_masks)
                        )
                        record["gauged_delta_interior"] = interior_count(
                            delta_masks,
                            size,
                        )
                previous_canonical_document = (approximation, details)
        records.append(record)

    for encoder in encoders.values():
        encoder.stdin.close()
        encoder.wait()

    frame_count = len(records)
    mean = lambda key: (
        sum(record[key] for record in records if key in record)
        / max(1, sum(1 for record in records if key in record))
    )
    report = {
        "render_epsilon": epsilon,
        "gauge_program_scalars_per_frame": 2,
        "worst_exact_recovery_max_abs": worst_recovery,
        "mean_canonicalization_residual": mean("canonicalization_residual"),
        "identity_mean_retained": mean("identity_retained"),
        "gauged_mean_retained": mean("gauged_retained"),
        "identity_mean_interior": mean("identity_interior"),
        "gauged_mean_interior": mean("gauged_interior"),
        "halfpel_mean_retained": mean("halfpel_retained"),
        "halfpel_mean_interior": mean("halfpel_interior"),
        "gauged_mean_delta_retained": mean("gauged_delta_retained"),
        "gauged_mean_delta_interior": mean("gauged_delta_interior"),
        "identity_tube": int(
            sum(mask.sum().item() for mask in identity_tube)
        ),
        "gauged_tube": int(sum(mask.sum().item() for mask in gauged_tube)),
        "per_frame": records,
    }
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "per_frame"},
            indent=2,
        )
    )
    (out / "receipt.json").write_text(json.dumps(report, indent=2))
    print(f"receipt and videos: {out}")


if __name__ == "__main__":
    main()
