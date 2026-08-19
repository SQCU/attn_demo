"""Caller-owned compact text-point reduction relation."""

from typing import NamedTuple

import torch


class TextPointReductionWorkspace(NamedTuple):
    """Glyph-prefix scratch and the reduced spatial point carrier."""

    capacity: int
    tile_capacity: int
    candidate_counts: torch.Tensor
    candidate_prefix: torch.Tensor
    live_counts: torch.Tensor
    live_prefix: torch.Tensor
    document_ids: torch.Tensor
    rows: torch.Tensor
    columns: torch.Tensor
    densities: torch.Tensor


def allocate_text_point_reduction_workspace(
    reference: torch.Tensor,
    *,
    point_capacity: int,
    tile_capacity: int,
) -> TextPointReductionWorkspace:
    """Allocate one relation bounded by compact text-point capacity."""

    point_capacity = max(int(point_capacity), 1)
    tile_capacity = max(int(tile_capacity), 1)
    device = reference.device
    ids = torch.empty(point_capacity, dtype=torch.int64, device=device)
    return TextPointReductionWorkspace(
        capacity=point_capacity,
        tile_capacity=tile_capacity,
        candidate_counts=torch.empty(
            point_capacity, dtype=torch.int64, device=device
        ),
        candidate_prefix=torch.empty(
            point_capacity, dtype=torch.int64, device=device
        ),
        live_counts=torch.empty(
            tile_capacity, dtype=torch.int32, device=device
        ),
        live_prefix=torch.empty(
            tile_capacity, dtype=torch.int32, device=device
        ),
        document_ids=ids,
        rows=torch.empty_like(ids),
        columns=torch.empty_like(ids),
        densities=torch.empty(
            point_capacity, 3, dtype=reference.dtype, device=device
        ),
    )


__all__ = [
    "TextPointReductionWorkspace",
    "allocate_text_point_reduction_workspace",
]
