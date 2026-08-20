"""Group-law and coefficient-transport receipts for the dyadic gauge.

Measures, without any model call: Morton interleave round trips, gauge
group laws (identity, quarter-turn order, flip involution, translation
additivity, composition consistency on exact rows), ancestor-closure
preservation under transport, and end-to-end coefficient transport
exactness: analyzing a translated image equals address-transporting the
analysis, on the interior region, for cell-aligned dyadic translations.
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_gauge = _load("dyadic_morton_gauge", "src/data/dyadic_morton_gauge.py")
DyadicGauge = _gauge.DyadicGauge
IDENTITY_GAUGE = _gauge.IDENTITY_GAUGE
compose = _gauge.compose
morton_deinterleave = _gauge.morton_deinterleave
morton_interleave = _gauge.morton_interleave
transport_addresses = _gauge.transport_addresses

# FORCED: orthonormal Haar normalization, matching src.data.haar.
_SCALE = 1.0 / math.sqrt(2.0)


def haar_level(field: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """One separable orthonormal Haar split of a [H, W] field."""

    low_rows = (field[0::2, :] + field[1::2, :]) * _SCALE
    high_rows = (field[0::2, :] - field[1::2, :]) * _SCALE
    ll = (low_rows[:, 0::2] + low_rows[:, 1::2]) * _SCALE
    lh = (low_rows[:, 0::2] - low_rows[:, 1::2]) * _SCALE
    hl = (high_rows[:, 0::2] + high_rows[:, 1::2]) * _SCALE
    hh = (high_rows[:, 0::2] - high_rows[:, 1::2]) * _SCALE
    return ll, lh, hl, hh


def random_closed_addresses(
    finest_level: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample one ancestor-closed cell set over the quadtree."""

    kept = [(0, 0, 0)]
    frontier = [(0, 0, 0)]
    for level in range(finest_level):
        next_frontier = []
        for _, y, x in frontier:
            for dy in (0, 1):
                for dx in (0, 1):
                    draw = torch.rand((), generator=generator).item()
                    # SEARCHED: continuation probability dimension, 0.7.
                    if draw < 0.7:
                        child = (level + 1, 2 * y + dy, 2 * x + dx)
                        kept.append(child)
                        next_frontier.append(child)
        frontier = next_frontier
    levels = torch.tensor([k[0] for k in kept], dtype=torch.int64)
    ys = torch.tensor([k[1] for k in kept], dtype=torch.int64)
    xs = torch.tensor([k[2] for k in kept], dtype=torch.int64)
    return levels, ys, xs


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    # SEARCHED defaults: pilot-scale extents and draw counts.
    parser.add_argument("--finest-level", type=int, default=6)
    parser.add_argument("--gauge-draws", type=int, default=32)
    parser.add_argument("--address-draws", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "figures"
        / "training_evidence"
        / "dyadic_gauge_transport_pilot"
        / "receipt.json",
    )
    arguments = parser.parse_args()
    generator = torch.Generator().manual_seed(arguments.seed)
    finest = arguments.finest_level
    report: dict = {}

    ordinals = torch.randint(
        0,
        1 << 62,
        (65536,),
        dtype=torch.int64,
        generator=generator,
    ).abs()
    y, x = morton_deinterleave(ordinals)
    report["morton_round_trip_mismatches"] = int(
        (morton_interleave(y, x) != ordinals).sum().item()
    )

    quarter = DyadicGauge(1, False, False, 0, 0)
    composed = quarter
    for _ in range(3):
        composed = compose(quarter, composed)
    report["quarter_turn_order_four"] = composed == IDENTITY_GAUGE
    flip = DyadicGauge(0, True, False, 0, 0)
    report["flip_involution"] = compose(flip, flip) == IDENTITY_GAUGE

    composition_mismatches = 0
    composition_compared = 0
    closure_violations = 0
    closure_compared = 0
    for _ in range(arguments.address_draws):
        levels, ys, xs = random_closed_addresses(finest, generator)
        for _ in range(arguments.gauge_draws):
            quarters = int(torch.randint(0, 4, (), generator=generator))
            flips = (
                bool(torch.randint(0, 2, (), generator=generator)),
                bool(torch.randint(0, 2, (), generator=generator)),
            )
            exponent = int(torch.randint(0, finest, (), generator=generator))
            magnitude = 1 << exponent
            first = DyadicGauge(
                quarters,
                flips[0],
                flips[1],
                magnitude,
                -magnitude,
            )
            second = DyadicGauge(
                int(torch.randint(0, 4, (), generator=generator)),
                False,
                False,
                magnitude,
                magnitude,
            )
            direct = transport_addresses(
                compose(second, first),
                levels,
                ys,
                xs,
                finest,
            )
            staged_first = transport_addresses(first, levels, ys, xs, finest)
            staged = transport_addresses(
                second,
                staged_first.levels,
                staged_first.y,
                staged_first.x,
                finest,
            )
            comparable = (
                direct.exact
                & staged_first.exact
                & staged.exact
                & direct.in_bounds
                & staged_first.in_bounds
                & staged.in_bounds
            )
            composition_compared += int(comparable.sum().item())
            composition_mismatches += int(
                (
                    comparable
                    & (
                        (direct.y != staged.y)
                        | (direct.x != staged.x)
                    )
                ).sum().item()
            )
            transported = transport_addresses(first, levels, ys, xs, finest)
            usable = transported.exact & transported.in_bounds
            kept = set(
                zip(
                    levels[usable].tolist(),
                    transported.y[usable].tolist(),
                    transported.x[usable].tolist(),
                )
            )
            for level, ty, tx in kept:
                if level == 0:
                    continue
                closure_compared += 1
                if (level - 1, ty // 2, tx // 2) not in kept:
                    closure_violations += 1
    report["composition_compared_rows"] = composition_compared
    report["composition_mismatches"] = composition_mismatches
    report["closure_compared_rows"] = closure_compared
    report["closure_violations"] = closure_violations

    size = 1 << finest
    base = torch.randn(size, size, dtype=torch.float64, generator=generator)
    kernel = torch.ones(5, 5, dtype=torch.float64) / 25.0
    smooth = torch.nn.functional.conv2d(
        base[None, None],
        kernel[None, None],
        padding=2,
    )[0, 0]
    image = smooth + (smooth > smooth.mean()).to(smooth.dtype)
    shift_cells = 1
    shift = shift_cells * 4
    rolled = torch.roll(image, shifts=(shift, shift), dims=(0, 1))
    ll1, lh1, hl1, hh1 = haar_level(image)
    rll1, rlh1, rhl1, rhh1 = haar_level(rolled)
    ll2, lh2, hl2, hh2 = haar_level(ll1)
    rll2, rlh2, rhl2, rhh2 = haar_level(rll1)
    margin1 = shift // 2
    margin2 = shift // 4
    transport_errors = {}
    for name, original, transported_field, margin in (
        ("lh_level1", lh1, rlh1, margin1),
        ("hl_level1", hl1, rhl1, margin1),
        ("hh_level1", hh1, rhh1, margin1),
        ("lh_level2", lh2, rlh2, margin2),
        ("hl_level2", hl2, rhl2, margin2),
        ("hh_level2", hh2, rhh2, margin2),
    ):
        moved = torch.roll(
            original,
            shifts=(margin, margin),
            dims=(0, 1),
        )
        interior = (
            transported_field[margin:, margin:] - moved[margin:, margin:]
        )
        transport_errors[name] = float(interior.abs().max().item())
    report["translation_transport_max_abs"] = transport_errors
    report["translation_shift_finest_cells"] = shift

    print(json.dumps(report, indent=2))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2))
    print(f"receipt: {arguments.output}")


if __name__ == "__main__":
    main()
