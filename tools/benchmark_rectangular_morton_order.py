"""Measure cold rectangular Morton permutation construction.

The legacy operand path builds every row-major coordinate on CPU, interleaves
all 31 usable coordinate bits, sorts Morton codes, constructs the inverse, and
then transfers both permutations. The direct path counts in-bounds earlier
quadtree siblings at each active side bit and constructs operands on their
consumer device.

This is a benchmark entry point, not a test or execution gate. Exact order
agreement is reported as evidence without controlling program completion.
"""

from argparse import ArgumentParser
from collections.abc import Callable
import json
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mortcoder  # noqa: E402
from src.data.morton import (  # noqa: E402
    complete_4x4_plane_inverse,
    plane_inverse,
    plane_order,
)


def _legacy_plane_order(
    height: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    coordinates = mortcoder.grid_coords((height, width))
    codes = mortcoder.morton_encode(coordinates)
    order = torch.argsort(codes, stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), dtype=torch.int64)
    return order.to(device), inverse.to(device)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _median_seconds(
    operation: Callable[[], object],
    iterations: int,
    device: torch.device,
) -> float:
    operation()
    _synchronize(device)
    durations = []
    for _ in range(iterations):
        started = time.perf_counter()
        operation()
        _synchronize(device)
        durations.append(time.perf_counter() - started)
    return statistics.median(durations)


def _shape(value: str) -> tuple[int, int]:
    height, width = value.lower().split("x", maxsplit=1)
    return int(height), int(width)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument(
        "--shape",
        action="append",
        type=_shape,
        dest="shapes",
    )
    arguments = parser.parse_args()
    device = torch.device(arguments.device)
    shapes = arguments.shapes or [
        (256, 1024),
        (512, 512),
        (1024, 256),
    ]
    reports = []

    for height, width in shapes:
        legacy_order, legacy_inverse = _legacy_plane_order(
            height,
            width,
            device,
        )
        direct_order, direct_inverse = plane_order(
            height,
            width,
            device,
        )
        legacy_seconds = _median_seconds(
            lambda: _legacy_plane_order(height, width, device),
            arguments.iterations,
            device,
        )
        inverse_seconds = _median_seconds(
            lambda: plane_inverse(height, width, device),
            arguments.iterations,
            device,
        )
        tiled_inverse_seconds = _median_seconds(
            lambda: complete_4x4_plane_inverse(
                height,
                width,
                device,
            ),
            arguments.iterations,
            device,
        )
        order_seconds = _median_seconds(
            lambda: plane_order(height, width, device),
            arguments.iterations,
            device,
        )
        reports.append(
            {
                "height": height,
                "width": width,
                "points": height * width,
                "order_equal": bool(
                    torch.equal(legacy_order, direct_order)
                ),
                "inverse_equal": bool(
                    torch.equal(legacy_inverse, direct_inverse)
                ),
                "tiled_inverse_equal": bool(
                    torch.equal(
                        legacy_inverse,
                        complete_4x4_plane_inverse(
                            height,
                            width,
                            device,
                        ),
                    )
                ),
                "legacy_order_milliseconds": legacy_seconds * 1000.0,
                "direct_inverse_milliseconds": (
                    inverse_seconds * 1000.0
                ),
                "tiled_inverse_milliseconds": (
                    tiled_inverse_seconds * 1000.0
                ),
                "direct_order_milliseconds": order_seconds * 1000.0,
                "active_pack_inverse_speedup": (
                    legacy_seconds / tiled_inverse_seconds
                ),
                "full_order_speedup": legacy_seconds / order_seconds,
            }
        )

    print(
        json.dumps(
            {
                "format": "rectangular_morton_order_benchmark_v1",
                "device": str(device),
                "torch": torch.__version__,
                "iterations": arguments.iterations,
                "shapes": reports,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
