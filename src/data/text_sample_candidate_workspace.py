"""Physical carrier for unreduced sparse text samples."""

from typing import NamedTuple

import torch


class TextSampleCandidateWorkspace(NamedTuple):
    """One growable candidate relation before spatial keyed reduction."""

    capacity: int
    tile_capacity: int
    counts: torch.Tensor
    prefix: torch.Tensor
    tile_counts: torch.Tensor
    tile_prefix: torch.Tensor
    reduced_document_ids: torch.Tensor
    reduced_rows: torch.Tensor
    reduced_columns: torch.Tensor
    reduced_densities: torch.Tensor
    required_capacity: torch.Tensor


def allocate_text_sample_candidate_workspace(
    reference: torch.Tensor,
    capacity: int,
    point_capacity: int,
) -> TextSampleCandidateWorkspace:
    """Allocate the raw relation without coupling it to Haar tree storage."""

    capacity = max(int(capacity), 1)
    point_capacity = max(int(point_capacity), 1)
    tile_capacity = (capacity + 255) // 256
    device = reference.device
    counts = torch.empty(capacity, dtype=torch.int64, device=device)
    tile_counts = torch.empty(
        tile_capacity, dtype=torch.int64, device=device
    )
    reduced_ids = torch.empty(
        point_capacity, dtype=torch.int64, device=device
    )
    return TextSampleCandidateWorkspace(
        capacity=capacity,
        tile_capacity=tile_capacity,
        counts=counts,
        prefix=torch.empty_like(counts),
        tile_counts=tile_counts,
        tile_prefix=torch.empty_like(tile_counts),
        reduced_document_ids=reduced_ids,
        reduced_rows=torch.empty_like(reduced_ids),
        reduced_columns=torch.empty_like(reduced_ids),
        reduced_densities=torch.empty(
            point_capacity, 3, dtype=reference.dtype, device=device
        ),
        required_capacity=torch.zeros((), dtype=torch.int64, device=device),
    )


__all__ = [
    "TextSampleCandidateWorkspace",
    "allocate_text_sample_candidate_workspace",
]
