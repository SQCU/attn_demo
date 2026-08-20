"""Quiescent spinner probe: shear/rotate a checkerboard, ZTC everything.

A checkerboard is rotated on one schedule and sheared on another, analyzed
into orthonormal Haar coefficient documents, and never materialized as a
frame stack: each frame's raster exists only as a bounded source-side
transient, and video output streams frames one at a time into ffmpeg.

Per frame the probe computes the exact critical epsilon field (the
epsilon-predictor-head supervision target), zero-tree truncation at the
nine historical anchors, finite-difference (delta) documents and their
fields, the support tube, and an untrained random embed/unembed sandwich
(one shared detail projection pair, one approximation pair, no processing
between).  The sandwich output is covarying nonsense; its field is
computed and zero-tree coded identically, and the support overlap between
nonsense and ground truth measures how much of the field statistic
survives an untrained energy-preserving embedding.

Four videos are encoded straight from coefficients: ground truth, its
mid-anchor ZTC truncation, the nonsense, and the truncated nonsense.
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# FORCED: orthonormal Haar normalization, matching src.data.haar.
_SCALE = 1.0 / math.sqrt(2.0)
# SEARCHED: the nine historical log-epsilon anchors.
_EPSILONS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
_RENDER_EPSILON = 3e-2  # SEARCHED: mid anchor used for rendered truncation.


def haar_level(field: torch.Tensor) -> tuple[torch.Tensor, ...]:
    low_rows = (field[0::2, :] + field[1::2, :]) * _SCALE
    high_rows = (field[0::2, :] - field[1::2, :]) * _SCALE
    ll = (low_rows[:, 0::2] + low_rows[:, 1::2]) * _SCALE
    lh = (low_rows[:, 0::2] - low_rows[:, 1::2]) * _SCALE
    hl = (high_rows[:, 0::2] + high_rows[:, 1::2]) * _SCALE
    hh = (high_rows[:, 0::2] - high_rows[:, 1::2]) * _SCALE
    return ll, lh, hl, hh


def haar_level_inverse(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
) -> torch.Tensor:
    height, width = ll.shape
    low_rows = torch.empty(height, width * 2, dtype=ll.dtype)
    high_rows = torch.empty(height, width * 2, dtype=ll.dtype)
    low_rows[:, 0::2] = (ll + lh) * _SCALE
    low_rows[:, 1::2] = (ll - lh) * _SCALE
    high_rows[:, 0::2] = (hl + hh) * _SCALE
    high_rows[:, 1::2] = (hl - hh) * _SCALE
    field = torch.empty(height * 2, width * 2, dtype=ll.dtype)
    field[0::2, :] = (low_rows + high_rows) * _SCALE
    field[1::2, :] = (low_rows - high_rows) * _SCALE
    return field


def analyze(frame: torch.Tensor, levels: int):
    details = []
    current = frame
    for _ in range(levels):
        ll, lh, hl, hh = haar_level(current)
        details.append((lh, hl, hh))
        current = ll
    return current, details


def synthesize(approximation: torch.Tensor, details) -> torch.Tensor:
    current = approximation
    for lh, hl, hh in reversed(details):
        current = haar_level_inverse(current, lh, hl, hh)
    return current


def document_rms(approximation: torch.Tensor, details) -> float:
    energy = float((approximation * approximation).sum().item())
    count = approximation.numel()
    for lh, hl, hh in details:
        energy += float(
            (lh * lh).sum().item()
            + (hl * hl).sum().item()
            + (hh * hh).sum().item()
        )
        count += lh.numel() * 3
    return math.sqrt(energy / count)


def descendant_maxima(details) -> list[torch.Tensor]:
    maxima: list[torch.Tensor] = []
    running: torch.Tensor | None = None
    for lh, hl, hh in details:
        magnitude = torch.maximum(
            torch.maximum(lh.abs(), hl.abs()),
            hh.abs(),
        )
        if running is not None:
            size = running.shape[0] // 2
            pooled = running.view(size, 2, size, 2).amax(dim=(1, 3))
            magnitude = torch.maximum(magnitude, pooled)
        running = magnitude
        maxima.append(magnitude)
    return maxima


def keep_masks(maxima, rms: float, epsilon: float) -> list[torch.Tensor]:
    threshold = rms * epsilon
    return [level > threshold for level in maxima]


def truncate(details, masks):
    truncated = []
    for (lh, hl, hh), mask in zip(details, masks):
        zeros = torch.zeros_like(lh)
        truncated.append(
            (
                torch.where(mask, lh, zeros),
                torch.where(mask, hl, zeros),
                torch.where(mask, hh, zeros),
            )
        )
    return truncated


def render_board(
    frame_index: int,
    frame_count: int,
    size: int,
) -> tuple[torch.Tensor, float, float]:
    """Evaluate the transformed checkerboard on a transient 2x tile."""

    progress = frame_index / frame_count
    theta = 2.0 * math.pi * progress
    # SEARCHED: shear amplitude 0.6, three cycles per rotation.
    shear = 0.6 * math.sin(2.0 * math.pi * 3.0 * progress)
    supersize = size * 2
    coordinates = torch.linspace(
        -1.0,
        1.0,
        supersize,
        dtype=torch.float64,
    )
    grid_y, grid_x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    cos_t = math.cos(-theta)
    sin_t = math.sin(-theta)
    rotated_x = cos_t * grid_x - sin_t * grid_y
    rotated_y = sin_t * grid_x + cos_t * grid_y
    board_x = rotated_x - shear * rotated_y
    board_y = rotated_y
    frequency = 4.0  # SEARCHED: eight checker cells across the span.
    parity = (
        torch.floor(board_x * frequency) + torch.floor(board_y * frequency)
    ).remainder(2.0)
    tile = parity
    pooled = tile.view(size, 2, size, 2).mean(dim=(1, 3))
    return pooled, theta, shear


def open_encoder(path: Path, size: int, rate: int) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            f"{size}x{size}",
            "-r",
            str(rate),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def write_frame(encoder: subprocess.Popen, frame: torch.Tensor) -> None:
    clamped = frame.clamp(0.0, 1.0)
    encoder.stdin.write(
        (clamped * 255.0).round().to(torch.uint8).numpy().tobytes()
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    # SEARCHED defaults: probe geometry.
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--frames", type=int, default=192)
    parser.add_argument("--rate", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--latent-dim", type=int, default=512)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=ROOT / "figures" / "training_evidence" / "spinner_ztc_probe",
    )
    arguments = parser.parse_args()
    size = arguments.size
    levels = arguments.levels
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator().manual_seed(arguments.seed)
    detail_width = 12  # FORCED: 2x2 cell brick times three subbands.
    approx_width = 4  # FORCED: 2x2 approximation brick.
    latent = arguments.latent_dim

    def sandwich(width: int) -> torch.Tensor:
        embed = torch.randn(
            latent,
            width,
            generator=generator,
            dtype=torch.float64,
        ) / math.sqrt(width)
        unembed = torch.randn(
            width,
            latent,
            generator=generator,
            dtype=torch.float64,
        ) / math.sqrt(latent)
        return unembed @ embed

    detail_sandwich = sandwich(detail_width)
    approx_sandwich = sandwich(approx_width)

    def autoembed(approximation, details):
        nonsense_details = []
        for lh, hl, hh in details:
            grid = lh.shape[0]
            stacked = torch.stack((lh, hl, hh), dim=-1)
            bricks = (
                stacked.view(grid // 2, 2, grid // 2, 2, 3)
                .permute(0, 2, 1, 3, 4)
                .reshape(grid // 2, grid // 2, detail_width)
            )
            mixed = bricks @ detail_sandwich.T
            unpacked = (
                mixed.view(grid // 2, grid // 2, 2, 2, 3)
                .permute(0, 2, 1, 3, 4)
                .reshape(grid, grid, 3)
            )
            nonsense_details.append(
                (unpacked[..., 0], unpacked[..., 1], unpacked[..., 2])
            )
        grid = approximation.shape[0]
        bricks = (
            approximation.view(grid // 2, 2, grid // 2, 2)
            .permute(0, 2, 1, 3)
            .reshape(grid // 2, grid // 2, approx_width)
        )
        mixed = bricks @ approx_sandwich.T
        nonsense_approx = (
            mixed.view(grid // 2, grid // 2, 2, 2)
            .permute(0, 2, 1, 3)
            .reshape(grid, grid)
        )
        return nonsense_approx, nonsense_details

    encoders = {
        name: open_encoder(out / f"{name}.mp4", size, arguments.rate)
        for name in ("gt", "gt_ztc", "autoembed", "autoembed_ztc")
    }

    total_cells = sum(
        (size >> (j + 1)) ** 2 for j in range(levels)
    )
    anchors = {epsilon: 0 for epsilon in _EPSILONS}
    overlap_intersection = {epsilon: 0 for epsilon in _EPSILONS}
    overlap_union = {epsilon: 0 for epsilon in _EPSILONS}
    tube_masks = None
    previous_document = None
    per_frame = []

    for index in range(arguments.frames):
        frame, theta, shear = render_board(index, arguments.frames, size)
        approximation, details = analyze(frame, levels)
        rms = document_rms(approximation, details)
        maxima = descendant_maxima(details)
        frame_record = {
            "theta": theta,
            "shear": shear,
            "rms": rms,
        }
        for epsilon in _EPSILONS:
            masks = keep_masks(maxima, rms, epsilon)
            retained = int(sum(mask.sum().item() for mask in masks))
            anchors[epsilon] += retained
            if epsilon == _RENDER_EPSILON:
                frame_record["retained"] = retained
                render_masks = masks
                if tube_masks is None:
                    tube_masks = [mask.clone() for mask in masks]
                else:
                    tube_masks = [
                        tube | mask
                        for tube, mask in zip(tube_masks, masks)
                    ]
        nonsense_approx, nonsense_details = autoembed(approximation, details)
        nonsense_rms = document_rms(nonsense_approx, nonsense_details)
        nonsense_maxima = descendant_maxima(nonsense_details)
        for epsilon in _EPSILONS:
            gt_masks = keep_masks(maxima, rms, epsilon)
            nonsense_masks = keep_masks(
                nonsense_maxima,
                nonsense_rms,
                epsilon,
            )
            for gt_mask, nonsense_mask in zip(gt_masks, nonsense_masks):
                overlap_intersection[epsilon] += int(
                    (gt_mask & nonsense_mask).sum().item()
                )
                overlap_union[epsilon] += int(
                    (gt_mask | nonsense_mask).sum().item()
                )
        if previous_document is not None:
            prev_approx, prev_details = previous_document
            delta_details = [
                (lh - plh, hl - phl, hh - phh)
                for (lh, hl, hh), (plh, phl, phh) in zip(
                    details,
                    prev_details,
                )
            ]
            delta_approx = approximation - prev_approx
            delta_rms = document_rms(delta_approx, delta_details)
            if delta_rms > 0.0:
                delta_maxima = descendant_maxima(delta_details)
                delta_masks = keep_masks(
                    delta_maxima,
                    delta_rms,
                    _RENDER_EPSILON,
                )
                frame_record["delta_retained"] = int(
                    sum(mask.sum().item() for mask in delta_masks)
                )
        previous_document = (approximation, details)
        per_frame.append(frame_record)

        write_frame(encoders["gt"], synthesize(approximation, details))
        write_frame(
            encoders["gt_ztc"],
            synthesize(approximation, truncate(details, render_masks)),
        )
        write_frame(
            encoders["autoembed"],
            synthesize(nonsense_approx, nonsense_details),
        )
        nonsense_render_masks = keep_masks(
            nonsense_maxima,
            nonsense_rms,
            _RENDER_EPSILON,
        )
        write_frame(
            encoders["autoembed_ztc"],
            synthesize(
                nonsense_approx,
                truncate(nonsense_details, nonsense_render_masks),
            ),
        )

    for encoder in encoders.values():
        encoder.stdin.close()
        encoder.wait()

    frame_total = arguments.frames
    retained_series = [record["retained"] for record in per_frame]
    argmin = min(range(frame_total), key=lambda i: retained_series[i])
    argmax = max(range(frame_total), key=lambda i: retained_series[i])
    tube_size = int(sum(mask.sum().item() for mask in tube_masks))
    mean_retained = sum(retained_series) / frame_total
    delta_series = [
        record["delta_retained"]
        for record in per_frame
        if "delta_retained" in record
    ]
    report = {
        "cells_per_frame": total_cells,
        "mean_keep_fraction_per_anchor": {
            str(epsilon): anchors[epsilon] / (frame_total * total_cells)
            for epsilon in _EPSILONS
        },
        "support_overlap_iou_per_anchor": {
            str(epsilon): (
                overlap_intersection[epsilon] / overlap_union[epsilon]
                if overlap_union[epsilon]
                else 0.0
            )
            for epsilon in _EPSILONS
        },
        "render_epsilon": _RENDER_EPSILON,
        "mean_retained": mean_retained,
        "min_retained": {
            "value": retained_series[argmin],
            "theta_degrees": per_frame[argmin]["theta"] * 180.0 / math.pi,
            "shear": per_frame[argmin]["shear"],
        },
        "max_retained": {
            "value": retained_series[argmax],
            "theta_degrees": per_frame[argmax]["theta"] * 180.0 / math.pi,
            "shear": per_frame[argmax]["shear"],
        },
        "mean_delta_retained": (
            sum(delta_series) / len(delta_series) if delta_series else 0.0
        ),
        "delta_to_frame_ratio": (
            (sum(delta_series) / len(delta_series)) / mean_retained
            if delta_series and mean_retained
            else 0.0
        ),
        "support_tube_size": tube_size,
        "tube_to_mean_frame_ratio": tube_size / mean_retained,
        "per_frame": per_frame,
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
