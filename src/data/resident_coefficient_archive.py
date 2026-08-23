"""Resident pinned publication for self-described coefficient archives."""

from typing import NamedTuple

import numpy as np
import torch

from .coefficients import (
    CoefficientBatch,
    CoefficientLayout,
    coefficient_geometry,
)


class ResidentCoefficientPart(NamedTuple):
    values: torch.Tensor


class ResidentCoefficientSpan(NamedTuple):
    part: int
    start: int
    stop: int


def resident_coefficient_part(
    values: np.ndarray,
    *,
    device: torch.device,
) -> ResidentCoefficientPart:
    tensor = torch.from_numpy(values)
    return ResidentCoefficientPart(
        values=tensor.pin_memory() if device.type == "cuda" else tensor
    )


def publish_resident_coefficient_spans(
    parts: tuple[ResidentCoefficientPart, ...],
    spans: tuple[ResidentCoefficientSpan, ...],
    layouts: tuple[CoefficientLayout, ...],
    source_parameters: tuple[object, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> CoefficientBatch:
    """Issue direct asynchronous copies into one packed ragged allocation."""

    row_counts = tuple(
        (span.stop - span.start) // layout.brick_width
        for span, layout in zip(spans, layouts)
    )
    packed_values = torch.zeros(
        sum(row_counts),
        max(layout.brick_width for layout in layouts),
        dtype=dtype,
        device=device,
    )
    destination_start = 0
    for span, row_count, layout in zip(spans, row_counts, layouts):
        destination_stop = destination_start + row_count
        packed_values[
            destination_start:destination_stop,
            : layout.brick_width,
        ].copy_(
            parts[span.part].values[span.start : span.stop].view(
                row_count,
                layout.brick_width,
            ),
            non_blocking=device.type == "cuda",
        )
        destination_start = destination_stop
    return CoefficientBatch(
        bricks=packed_values,
        geometry=coefficient_geometry(
            layouts,
            device=device,
            document_block_counts=row_counts,
        ),
        source_parameters=source_parameters,
    )


__all__ = [
    "ResidentCoefficientPart",
    "ResidentCoefficientSpan",
    "publish_resident_coefficient_spans",
    "resident_coefficient_part",
]
