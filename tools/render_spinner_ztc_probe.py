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

Replication flags (2026-08-21, docs/spinner-replication-predictions):
--sandwich perscale draws an independent energy-preserving pair per
detail level (block-diagonal across scales) instead of one shared
pair; --videos limits encoding for seed sweeps; --color iso renders an
isoluminant chroma checkerboard (C=3, constant Rec.601 luma) and
scores the field statistic BOTH ways (channel-amax vs cell-vector
norm) on the same frames.  Defaults reproduce the 2026-08-20 probe
byte-for-byte.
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


def render_board_iso(
    frame_index: int,
    frame_count: int,
    size: int,
) -> tuple[torch.Tensor, float, float]:
    """Isoluminant chroma checkerboard: parity swaps chroma at fixed luma."""

    pooled, theta, shear = render_board(frame_index, frame_count, size)
    # FORCED: equal Rec.601 luma (0.4924) for both parities; edges are
    # pure-chroma by construction (antialiased blends stay on the
    # constant-luma segment between the two colors).
    color_a = torch.tensor([0.75, 0.35, 0.55], dtype=torch.float64)
    color_b = torch.tensor([0.35, 0.5537, 0.55], dtype=torch.float64)
    frame = (
        pooled[..., None] * color_a + (1.0 - pooled[..., None]) * color_b
    )
    return frame, theta, shear


def magnitudes_amax(channel_details: list) -> list[torch.Tensor]:
    """Per-cell magnitude: max over channels and subbands (the old form)."""

    out = []
    for level_index in range(len(channel_details[0])):
        stacked = torch.stack(
            [
                torch.maximum(
                    torch.maximum(
                        details[level_index][0].abs(),
                        details[level_index][1].abs(),
                    ),
                    details[level_index][2].abs(),
                )
                for details in channel_details
            ]
        )
        out.append(stacked.amax(dim=0))
    return out


def magnitudes_norm(channel_details: list) -> list[torch.Tensor]:
    """Per-cell magnitude: max over subbands of the cell-vector norm."""

    out = []
    for level_index in range(len(channel_details[0])):
        per_subband = []
        for subband in range(3):
            squares = torch.stack(
                [
                    details[level_index][subband] ** 2
                    for details in channel_details
                ]
            ).sum(dim=0)
            per_subband.append(squares.sqrt())
        out.append(
            torch.maximum(
                torch.maximum(per_subband[0], per_subband[1]),
                per_subband[2],
            )
        )
    return out


def descendant_pool(magnitudes: list[torch.Tensor]) -> list[torch.Tensor]:
    """Descendant maxima over precomputed per-cell magnitudes."""

    maxima: list[torch.Tensor] = []
    running: torch.Tensor | None = None
    for magnitude in magnitudes:
        if running is not None:
            half = running.shape[0] // 2
            pooled = running.view(half, 2, half, 2).amax(dim=(1, 3))
            magnitude = torch.maximum(magnitude, pooled)
        running = magnitude
        maxima.append(magnitude)
    return maxima


def histogram_w1(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """Per-channel 64-bin W1 between [0,1]-clamped images, channel mean."""

    bins = 64
    total = 0.0
    for channel in range(reference.shape[-1]):
        ref = torch.histc(
            reference[..., channel].clamp(0.0, 1.0), bins=bins, min=0.0, max=1.0
        )
        cand = torch.histc(
            candidate[..., channel].clamp(0.0, 1.0), bins=bins, min=0.0, max=1.0
        )
        ref = ref / ref.sum()
        cand = cand / cand.sum()
        total += float(
            (ref.cumsum(0) - cand.cumsum(0)).abs().sum().item() / bins
        )
    return total / reference.shape[-1]


def open_encoder_rgb(path: Path, size: int, rate: int) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{size}x{size}", "-r", str(rate),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", str(path),
        ],
        stdin=subprocess.PIPE,
    )


def run_iso(arguments) -> None:
    size = arguments.size
    levels = arguments.levels
    out = arguments.output_directory
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{arguments.tag}" if arguments.tag else "_iso"
    total_cells = sum((size >> (j + 1)) ** 2 for j in range(levels))

    keep_counts = {
        form: {epsilon: 0 for epsilon in _EPSILONS}
        for form in ("amax", "norm")
    }
    exclusive = {
        "norm_only": {epsilon: 0 for epsilon in _EPSILONS},
        "amax_only": {epsilon: 0 for epsilon in _EPSILONS},
        "both": {epsilon: 0 for epsilon in _EPSILONS},
    }
    hist_w1 = {"amax": [], "norm": []}
    iso_autoembed_stats = []
    video_names = (
        ("gt", "ztc_norm", "ztc_amax") if arguments.videos != "none" else ()
    )
    if arguments.iso_autoembed and arguments.videos != "none":
        video_names = video_names + ("autoembed", "autoembed_ztc_norm")
    encoders = {
        name: open_encoder_rgb(out / f"{name}{suffix}.mp4", size, arguments.rate)
        for name in video_names
    }

    iso_detail_sandwich = None
    iso_approx_sandwich = None
    if arguments.iso_autoembed:
        # C=3 planar bricks in the base probe's 2x2 convention: detail
        # width 3 subbands x 3 channels x 4 cells = 36, approximation
        # width 3 channels x 4 cells = 12.  Shared across levels; draw
        # order (detail then approx) mirrors main().
        iso_generator = torch.Generator().manual_seed(arguments.seed)

        def iso_sandwich(width: int) -> torch.Tensor:
            embed = torch.randn(
                arguments.latent_dim,
                width,
                generator=iso_generator,
                dtype=torch.float64,
            ) / math.sqrt(width)
            unembed = torch.randn(
                width,
                arguments.latent_dim,
                generator=iso_generator,
                dtype=torch.float64,
            ) / math.sqrt(arguments.latent_dim)
            return unembed @ embed

        iso_detail_sandwich = iso_sandwich(36)
        iso_approx_sandwich = iso_sandwich(12)

    def autoembed_iso(channel_docs):
        nonsense_channel_details = [[] for _ in range(3)]
        level_count = len(channel_docs[0][1])
        for level in range(level_count):
            parts = []
            for channel in range(3):
                lh, hl, hh = channel_docs[channel][1][level]
                grid = lh.shape[0]
                stacked = torch.stack((lh, hl, hh), dim=-1)
                parts.append(
                    stacked.view(grid // 2, 2, grid // 2, 2, 3)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(grid // 2, grid // 2, 12)
                )
            bricks = torch.cat(parts, dim=-1)
            mixed = bricks @ iso_detail_sandwich.T
            for channel in range(3):
                part = mixed[..., channel * 12 : (channel + 1) * 12]
                unpacked = (
                    part.view(grid // 2, grid // 2, 2, 2, 3)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(grid, grid, 3)
                )
                nonsense_channel_details[channel].append(
                    (unpacked[..., 0], unpacked[..., 1], unpacked[..., 2])
                )
        parts = []
        for channel in range(3):
            approximation = channel_docs[channel][0]
            grid = approximation.shape[0]
            parts.append(
                approximation.view(grid // 2, 2, grid // 2, 2)
                .permute(0, 2, 1, 3)
                .reshape(grid // 2, grid // 2, 4)
            )
        bricks = torch.cat(parts, dim=-1)
        mixed = bricks @ iso_approx_sandwich.T
        nonsense_approx = []
        for channel in range(3):
            part = mixed[..., channel * 4 : (channel + 1) * 4]
            nonsense_approx.append(
                part.view(grid // 2, grid // 2, 2, 2)
                .permute(0, 2, 1, 3)
                .reshape(grid, grid)
            )
        return nonsense_approx, nonsense_channel_details

    for index in range(arguments.frames):
        frame, theta, shear = render_board_iso(
            index, arguments.frames, size
        )
        channel_docs = [
            analyze(frame[..., channel], levels) for channel in range(3)
        ]
        channel_details = [details for _, details in channel_docs]
        energy = 0.0
        count = 0
        for approximation, details in channel_docs:
            energy += float((approximation * approximation).sum().item())
            count += approximation.numel()
            for lh, hl, hh in details:
                energy += float(
                    (lh * lh).sum().item()
                    + (hl * hl).sum().item()
                    + (hh * hh).sum().item()
                )
                count += lh.numel() * 3
        rms = math.sqrt(energy / count)

        maxima = {
            "amax": descendant_pool(magnitudes_amax(channel_details)),
            "norm": descendant_pool(magnitudes_norm(channel_details)),
        }
        for epsilon in _EPSILONS:
            masks = {
                form: keep_masks(maxima[form], rms, epsilon)
                for form in ("amax", "norm")
            }
            for form in ("amax", "norm"):
                keep_counts[form][epsilon] += int(
                    sum(mask.sum().item() for mask in masks[form])
                )
            for amax_mask, norm_mask in zip(masks["amax"], masks["norm"]):
                exclusive["norm_only"][epsilon] += int(
                    (norm_mask & ~amax_mask).sum().item()
                )
                exclusive["amax_only"][epsilon] += int(
                    (amax_mask & ~norm_mask).sum().item()
                )
                exclusive["both"][epsilon] += int(
                    (norm_mask & amax_mask).sum().item()
                )

        reconstructions = {}
        for form in ("amax", "norm"):
            render_masks = keep_masks(maxima[form], rms, _RENDER_EPSILON)
            channels = [
                synthesize(
                    channel_docs[channel][0],
                    truncate(channel_details[channel], render_masks),
                )
                for channel in range(3)
            ]
            reconstructions[form] = torch.stack(channels, dim=-1)
            hist_w1[form].append(histogram_w1(frame, reconstructions[form]))

        if encoders:
            def emit(name: str, image: torch.Tensor) -> None:
                clamped = image.clamp(0.0, 1.0)
                encoders[name].stdin.write(
                    (clamped * 255.0).round().to(torch.uint8).numpy().tobytes()
                )
            emit("gt", frame)
            emit("ztc_norm", reconstructions["norm"])
            emit("ztc_amax", reconstructions["amax"])
            if arguments.iso_autoembed:
                nonsense_approx, nonsense_channel_details = autoembed_iso(
                    channel_docs
                )
                nonsense_channels = [
                    synthesize(
                        nonsense_approx[channel],
                        nonsense_channel_details[channel],
                    )
                    for channel in range(3)
                ]
                nonsense_image = torch.stack(nonsense_channels, dim=-1)
                emit("autoembed", nonsense_image)
                nonsense_energy = 0.0
                nonsense_count = 0
                for channel in range(3):
                    nonsense_energy += float(
                        (nonsense_approx[channel] ** 2).sum().item()
                    )
                    nonsense_count += nonsense_approx[channel].numel()
                    for lh, hl, hh in nonsense_channel_details[channel]:
                        nonsense_energy += float(
                            (lh * lh).sum().item()
                            + (hl * hl).sum().item()
                            + (hh * hh).sum().item()
                        )
                        nonsense_count += lh.numel() * 3
                nonsense_rms = math.sqrt(nonsense_energy / nonsense_count)
                nonsense_maxima = descendant_pool(
                    magnitudes_norm(nonsense_channel_details)
                )
                nonsense_masks = keep_masks(
                    nonsense_maxima, nonsense_rms, _RENDER_EPSILON
                )
                emit(
                    "autoembed_ztc_norm",
                    torch.stack(
                        [
                            synthesize(
                                nonsense_approx[channel],
                                truncate(
                                    nonsense_channel_details[channel],
                                    nonsense_masks,
                                ),
                            )
                            for channel in range(3)
                        ],
                        dim=-1,
                    ),
                )
                iso_autoembed_stats.append(
                    {
                        "mean": float(nonsense_image.mean()),
                        "hist_w1": histogram_w1(frame, nonsense_image),
                    }
                )

    for encoder in encoders.values():
        encoder.stdin.close()
        encoder.wait()

    frames = arguments.frames
    report = {
        "arm": "iso",
        "cells_per_frame": total_cells,
        "mean_keep_fraction_per_anchor": {
            form: {
                str(epsilon): keep_counts[form][epsilon]
                / (frames * total_cells)
                for epsilon in _EPSILONS
            }
            for form in ("amax", "norm")
        },
        "exclusive_support_per_anchor": {
            key: {str(epsilon): value[epsilon] for epsilon in _EPSILONS}
            for key, value in exclusive.items()
        },
        "hist_w1_mid_anchor": {
            form: {
                "mean": sum(series) / len(series),
                "std": (
                    sum(
                        (value - sum(series) / len(series)) ** 2
                        for value in series
                    )
                    / len(series)
                ) ** 0.5,
            }
            for form, series in hist_w1.items()
        },
        "video_bytes": {
            name: (out / f"{name}{suffix}.mp4").stat().st_size
            for name in video_names
        },
    }
    if iso_autoembed_stats:
        report["autoembed_iso"] = {
            "brightness_mean": sum(s["mean"] for s in iso_autoembed_stats)
            / len(iso_autoembed_stats),
            "hist_w1_mean": sum(s["hist_w1"] for s in iso_autoembed_stats)
            / len(iso_autoembed_stats),
        }
    print(json.dumps(report, indent=2))
    (out / f"receipt{suffix}.json").write_text(json.dumps(report, indent=2))
    print(f"receipt and videos: {out}")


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
        "--sandwich", choices=("shared", "perscale"), default="shared"
    )
    parser.add_argument(
        "--approx-passthrough",
        action="store_true",
        help=(
            "identity approximation band in the autoembed sandwich; the "
            "detail draws are unchanged (approx pair is drawn last), so "
            "the ONLY delta versus the projected mode is the approx band"
        ),
    )
    parser.add_argument(
        "--iso-autoembed",
        action="store_true",
        help="add the C=3 autoembed sandwich arm to the iso run",
    )
    parser.add_argument(
        "--videos", choices=("all", "nonsense", "none"), default="all"
    )
    parser.add_argument("--color", choices=("gray", "iso"), default="gray")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=ROOT / "figures" / "training_evidence" / "spinner_ztc_probe",
    )
    arguments = parser.parse_args()
    if arguments.color == "iso":
        run_iso(arguments)
        return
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

    if arguments.sandwich == "shared":
        detail_sandwiches = [sandwich(detail_width)] * levels
    else:
        # Per-scale banks: one independent pair per detail level, drawn
        # in level order before the approximation pair.
        detail_sandwiches = [sandwich(detail_width) for _ in range(levels)]
    approx_sandwich = sandwich(approx_width)
    if arguments.approx_passthrough:
        # Drawn then replaced: the generator stream (details first, approx
        # last) is identical either way, so the pair differs ONLY here.
        approx_sandwich = torch.eye(approx_width, dtype=torch.float64)

    def autoembed(approximation, details):
        nonsense_details = []
        for level_index, (lh, hl, hh) in enumerate(details):
            detail_sandwich = detail_sandwiches[level_index]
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

    video_names = {
        "all": ("gt", "gt_ztc", "autoembed", "autoembed_ztc"),
        "nonsense": ("autoembed", "autoembed_ztc"),
        "none": (),
    }[arguments.videos]
    suffix = f"_{arguments.tag}" if arguments.tag else ""
    encoders = {
        name: open_encoder(out / f"{name}{suffix}.mp4", size, arguments.rate)
        for name in video_names
    }

    def encode(name: str, frame: torch.Tensor) -> None:
        if name in encoders:
            write_frame(encoders[name], frame)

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

        encode("gt", synthesize(approximation, details))
        encode(
            "gt_ztc",
            synthesize(approximation, truncate(details, render_masks)),
        )
        nonsense_image = synthesize(nonsense_approx, nonsense_details)
        frame_record["autoembed_mean"] = float(nonsense_image.mean())
        frame_record["autoembed_clip_low"] = float(
            (nonsense_image < 0.0).float().mean()
        )
        frame_record["autoembed_clip_high"] = float(
            (nonsense_image > 1.0).float().mean()
        )
        encode("autoembed", nonsense_image)
        nonsense_render_masks = keep_masks(
            nonsense_maxima,
            nonsense_rms,
            _RENDER_EPSILON,
        )
        encode(
            "autoembed_ztc",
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
        "seed": arguments.seed,
        "sandwich": arguments.sandwich,
        "approx_passthrough": bool(arguments.approx_passthrough),
        "autoembed_brightness": {
            "mean": sum(r["autoembed_mean"] for r in per_frame)
            / len(per_frame),
            "std": (
                sum(
                    (
                        r["autoembed_mean"]
                        - sum(q["autoembed_mean"] for q in per_frame)
                        / len(per_frame)
                    )
                    ** 2
                    for r in per_frame
                )
                / len(per_frame)
            )
            ** 0.5,
            "clip_low_mean": sum(
                r["autoembed_clip_low"] for r in per_frame
            )
            / len(per_frame),
            "clip_high_mean": sum(
                r["autoembed_clip_high"] for r in per_frame
            )
            / len(per_frame),
        },
        "video_bytes": {
            name: (out / f"{name}{suffix}.mp4").stat().st_size
            for name in video_names
        },
        "per_frame": per_frame,
    }
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "per_frame"},
            indent=2,
        )
    )
    receipt_name = f"receipt{suffix}.json" if suffix else "receipt.json"
    (out / receipt_name).write_text(json.dumps(report, indent=2))
    print(f"receipt and videos: {out}")


if __name__ == "__main__":
    main()
