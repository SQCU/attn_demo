"""Resident pinned publication for self-described coefficient archives."""

from dataclasses import dataclass

import numpy as np
import torch

from .coefficients import (
    CoefficientBatch,
    CoefficientLayout,
    coefficient_geometry,
)


@dataclass(frozen=True, slots=True)
class ResidentCoefficientPart:
    values: torch.Tensor


@dataclass(frozen=True, slots=True)
class ResidentCoefficientSpan:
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

    scalar_counts = tuple(span.stop - span.start for span in spans)
    packed_values = torch.empty(
        sum(scalar_counts),
        dtype=dtype,
        device=device,
    )
    destination_start = 0
    for span, scalar_count in zip(spans, scalar_counts):
        packed_values[
            destination_start : destination_start + scalar_count
        ].copy_(
            parts[span.part].values[span.start : span.stop],
            non_blocking=device.type == "cuda",
        )
        destination_start += scalar_count
    return CoefficientBatch(
        bricks=packed_values.view(-1, layouts[0].brick_width),
        geometry=coefficient_geometry(layouts, device=device),
        source_parameters=source_parameters,
    )


__all__ = [
    "ResidentCoefficientPart",
    "ResidentCoefficientSpan",
    "publish_resident_coefficient_spans",
    "resident_coefficient_part",
]
