"""Physical carrier for unreduced sparse text samples."""

from typing import NamedTuple

import torch
from dc_attention.sparse_keyed_segmented_reduce import (
    inclusive_prefix_scan_workspace,
)


class TextSampleCandidateWorkspace(NamedTuple):
    """One growable candidate relation before spatial keyed reduction."""

    capacity: int
    counts: torch.Tensor
    prefix: torch.Tensor
    glyph_scan_workspace: torch.Tensor
    candidate_scan_workspace: torch.Tensor
    document_ids: torch.Tensor
    rows: torch.Tensor
    columns: torch.Tensor
    densities: torch.Tensor
    required_capacity: torch.Tensor


def allocate_text_sample_candidate_workspace(
    reference: torch.Tensor,
    capacity: int,
    glyph_capacity: int,
) -> TextSampleCandidateWorkspace:
    """Allocate the raw relation without coupling it to Haar tree storage."""

    capacity = max(int(capacity), 1)
    device = reference.device
    ids = torch.empty(capacity, dtype=torch.int64, device=device)
    ranks = torch.empty(capacity, dtype=torch.int32, device=device)
    glyph_ranks = torch.empty(
        glyph_capacity, dtype=torch.int64, device=device
    )
    return TextSampleCandidateWorkspace(
        capacity=capacity,
        counts=ranks,
        prefix=torch.empty_like(ranks),
        glyph_scan_workspace=inclusive_prefix_scan_workspace(glyph_ranks),
        candidate_scan_workspace=inclusive_prefix_scan_workspace(ranks),
        document_ids=ids,
        rows=torch.empty_like(ids),
        columns=torch.empty_like(ids),
        densities=torch.empty(
            capacity, 3, dtype=reference.dtype, device=device
        ),
        required_capacity=torch.zeros((), dtype=torch.int64, device=device),
    )


__all__ = [
    "TextSampleCandidateWorkspace",
    "allocate_text_sample_candidate_workspace",
]
