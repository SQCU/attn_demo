"""Measure steady-state CPU CDF 9/7 analysis and Morton coefficient packing."""

import argparse
import statistics
import time

import torch

from src.data import cdf97
from src.data.coefficients import CoefficientLayout, pack_packed_subbands


def analyze(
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


def median_seconds(callable_, repetitions: int) -> tuple[float, object]:
    durations = []
    result = None
    for _ in range(repetitions):
        start = time.perf_counter()
        result = callable_()
        durations.append(time.perf_counter() - start)
    return statistics.median(durations), result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--scalar-order", required=True)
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
        transform="cdf97",
        scalar_order=arguments.scalar_order,
    )

    bands = analyze(values, side, side)
    pack_packed_subbands(bands, (layout,))
    analysis_seconds, bands = median_seconds(
        lambda: analyze(values, side, side),
        arguments.repetitions,
    )
    packing_seconds, packed = median_seconds(
        lambda: pack_packed_subbands(bands, (layout,)),
        arguments.repetitions,
    )
    print(
        {
            "shape": f"{side}x{side}",
            "analysis_seconds": analysis_seconds,
            "morton_packing_seconds": packing_seconds,
            "end_to_end_seconds": analysis_seconds + packing_seconds,
            "packed_bricks": packed.shape[0],
        }
    )


if __name__ == "__main__":
    main()
