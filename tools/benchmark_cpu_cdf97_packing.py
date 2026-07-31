"""Measure exact four-level CPU lifting and coefficient Morton packing."""

import argparse
import statistics
import time

import torch

from src.data import cdf97
from src.data.cdf97_cpu import analyze_four_levels
from src.data.coefficients import CoefficientLayout, pack_packed_subbands


def torch_four_levels(
    values: torch.Tensor,
    height: int,
    width: int,
) -> cdf97.PackedSubbands:
    current = cdf97.PackedPlane(values, ((height, width),))
    details = []
    for _ in range(4):
        current, lh, hl, hh = cdf97._dwt2_packed(current)
        details.append((lh, hl, hh))
    details.reverse()
    return cdf97.PackedSubbands(
        levels=4,
        shapes=((height, width),),
        approx=current,
        details=tuple(details),
    )


def native_four_levels(
    values: torch.Tensor,
    height: int,
    width: int,
) -> cdf97.PackedSubbands:
    approx, details = analyze_four_levels(values, height, width)
    detail_shapes = []
    level_height, level_width = height, width
    for _ in range(4):
        level_height //= 2
        level_width //= 2
        detail_shapes.append((level_height, level_width))
    detail_shapes.reverse()
    return cdf97.PackedSubbands(
        levels=4,
        shapes=((height, width),),
        approx=cdf97.PackedPlane(approx, (detail_shapes[0],)),
        details=tuple(
            tuple(
                cdf97.PackedPlane(band, (detail_shapes[level],))
                for band in detail
            )
            for level, detail in enumerate(details)
        ),
    )


def elapsed(callable_, repetitions: int) -> tuple[float, object]:
    durations = []
    result = None
    for _ in range(repetitions):
        start = time.perf_counter()
        result = callable_()
        durations.append(time.perf_counter() - start)
    return statistics.median(durations), result


def coefficient_difference(
    left: cdf97.PackedSubbands,
    right: cdf97.PackedSubbands,
) -> float:
    left_bands = [left.approx.values]
    right_bands = [right.approx.values]
    left_bands.extend(
        plane.values for detail in left.details for plane in detail
    )
    right_bands.extend(
        plane.values for detail in right.details for plane in detail
    )
    return max(
        (left_band - right_band).abs().max().item()
        for left_band, right_band in zip(left_bands, right_bands)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--repetitions", type=int, default=1)
    arguments = parser.parse_args()
    side = arguments.side
    values = torch.linspace(
        -1.0,
        1.0,
        side * side * 3,
        dtype=torch.float32,
    ).reshape(-1, 3)
    layout = CoefficientLayout(
        height=side,
        width=side,
        channels=3,
        levels=4,
        cells_per_brick=16,
    )

    torch_four_levels(values, side, side)
    native_four_levels(values, side, side)
    torch_seconds, torch_bands = elapsed(
        lambda: torch_four_levels(values, side, side),
        arguments.repetitions,
    )
    native_seconds, native_bands = elapsed(
        lambda: native_four_levels(values, side, side),
        arguments.repetitions,
    )
    packing_seconds, packed = elapsed(
        lambda: pack_packed_subbands(native_bands, (layout,)),
        arguments.repetitions,
    )
    difference = coefficient_difference(torch_bands, native_bands)
    print(
        {
            "shape": f"{side}x{side}",
            "torch_compiled_seconds": torch_seconds,
            "native_seconds": native_seconds,
            "lifting_speedup": torch_seconds / native_seconds,
            "morton_packing_seconds": packing_seconds,
            "end_to_end_native_seconds": native_seconds + packing_seconds,
            "coefficient_max_abs_difference": difference,
            "packed_bricks": packed.shape[0],
        }
    )


if __name__ == "__main__":
    main()
