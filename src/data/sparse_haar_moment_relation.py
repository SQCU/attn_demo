"""Zero-copy Haar coefficient relation over source-authored child moments."""

from __future__ import annotations

from typing import NamedTuple

import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
import torch


class HaarCoefficientMomentRelation(NamedTuple):
    """Tensor operands for the one shared lazy Haar coefficient projection."""

    child_sums: torch.Tensor
    normalization_spans: torch.Tensor
    document_square_sums: torch.Tensor
    document_rms: torch.Tensor
    source_status: torch.Tensor
    cells_per_brick: int
    channels: int


class HaarCoefficientMomentContinuation(NamedTuple):
    """Stable zero-copy operands that a later source append may extend."""

    child_sums: torch.Tensor
    normalization_spans: torch.Tensor
    document_square_sums: torch.Tensor
    document_rms: torch.Tensor


def haar_coefficient_relation_from_child_moments(
    moments: object,
) -> tuple[HaarCoefficientMomentRelation, HaarCoefficientMomentContinuation]:
    """Return a lazy coefficient relation and its append continuation."""

    child_sums = moments.child_sums
    normalization_spans = moments.normalization_spans
    return (
        HaarCoefficientMomentRelation(
            child_sums=child_sums,
            normalization_spans=normalization_spans,
            document_square_sums=moments.document_square_sums,
            document_rms=moments.document_rms,
            source_status=moments.status,
            cells_per_brick=moments.cells_per_brick,
            channels=moments.channels,
        ),
        HaarCoefficientMomentContinuation(
            child_sums=child_sums,
            normalization_spans=normalization_spans,
            document_square_sums=moments.document_square_sums,
            document_rms=moments.document_rms,
        ),
    )


@cute.jit
def haar_coefficient_from_child_moments(
    child_sums: cute.Tensor,
    normalization_spans: cute.Tensor,
    work: Int64,
    cell: Int32,
    scale: Int64,
    orientation: Int32,
    channel: Int32,
):
    """Evaluate one coefficient without materializing the coefficient field."""

    inverse_span = Float32(1.0) / Float32(normalization_spans[work, cell])
    ul = Float32(child_sums[work, cell, 0, channel])
    ur = Float32(child_sums[work, cell, 1, channel])
    ll = Float32(child_sums[work, cell, 2, channel])
    lr = Float32(child_sums[work, cell, 3, channel])
    value = ul + ur + ll + lr
    if scale != 0:
        if orientation == 0:
            value = ul - ur + ll - lr
        elif orientation == 1:
            value = ul + ur - ll - lr
        else:
            value = ul - ur - ll + lr
    return value * inverse_span


__all__ = [
    "HaarCoefficientMomentContinuation",
    "HaarCoefficientMomentRelation",
    "haar_coefficient_from_child_moments",
    "haar_coefficient_relation_from_child_moments",
]
