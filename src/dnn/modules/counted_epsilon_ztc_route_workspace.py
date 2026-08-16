"""Capacity-owned storage for counted epsilon-ZTC route execution."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton

from .epsilon_ztc_mask_logits_triton import (
    CountedEpsilonZTCMaskWorkspace,
    allocate_counted_epsilon_ztc_mask_workspace,
)
from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
    allocate_counted_epsilon_ztc_field_rvq_workspace,
)

@dataclass(slots=True)
class CountedEpsilonZTCRouteWorkspace:
    """Two closure-wave arenas and one scale-major tensor-index slab."""

    row_capacity: int
    document_capacity: int
    scale_capacity: int
    current_document_ids: torch.Tensor
    current_ordinals: torch.Tensor
    next_document_ids: torch.Tensor
    next_ordinals: torch.Tensor
    current_count: torch.Tensor
    next_count: torch.Tensor
    current_document_offsets: torch.Tensor
    root_capacities: torch.Tensor
    next_document_counts: torch.Tensor
    rejection_candidate_counts: torch.Tensor
    selected_scale_major_masks: torch.Tensor
    publication_tile_counts: torch.Tensor
    publication_tile_offsets: torch.Tensor
    publication_scale_document_counts: torch.Tensor
    active_scale_count: torch.Tensor
    route_document_ids: torch.Tensor
    route_scale_ids: torch.Tensor
    route_ordinals: torch.Tensor
    route_successor_masks: torch.Tensor
    logical_row_count: torch.Tensor
    scale_offsets: torch.Tensor
    scale_counts: torch.Tensor
    scale_document_offsets: torch.Tensor
    document_scale_prefixes: torch.Tensor
    content_document_offsets: torch.Tensor
    source_to_sequence: torch.Tensor
    sequence_scale_ids: torch.Tensor
    sequence_ordinals: torch.Tensor
    child_capacities: torch.Tensor
    current_scale: torch.Tensor
    candidate_row_count: torch.Tensor
    selected_row_count: torch.Tensor
    avoided_row_count: torch.Tensor
    overflow_count: torch.Tensor
    use_streaming: torch.Tensor
    status: torch.Tensor
    required_row_capacity: torch.Tensor
    field_decode: CountedEpsilonZTCFieldRVQWorkspace
    mask: CountedEpsilonZTCMaskWorkspace


def counted_route_index_wave(
    workspace: CountedEpsilonZTCRouteWorkspace,
    scale: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return one closure-wave tensor arena and its device-owned terminal."""

    if scale & 1:
        return (
            workspace.next_document_ids,
            workspace.next_ordinals,
            workspace.next_count,
        )
    return (
        workspace.current_document_ids,
        workspace.current_ordinals,
        workspace.current_count,
    )


def allocate_counted_epsilon_ztc_route_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    document_capacity: int,
    scale_capacity: int,
    latent_dim: int,
    stage_count: int,
    codebook_size: int,
    feature_dtype: torch.dtype,
) -> CountedEpsilonZTCRouteWorkspace:
    """Allocate one reusable Kcap route arena; Kcap is not a task limit."""

    device = reference.device
    rows = (row_capacity,)
    publication_tile_count = max(1, triton.cdiv(reference.shape[0], 256))
    def empty(dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(rows, dtype=dtype, device=device)

    return CountedEpsilonZTCRouteWorkspace(
        row_capacity=row_capacity,
        document_capacity=document_capacity,
        scale_capacity=scale_capacity,
        current_document_ids=empty(torch.int64),
        current_ordinals=empty(torch.int64),
        next_document_ids=empty(torch.int64),
        next_ordinals=empty(torch.int64),
        current_count=torch.zeros(1, dtype=torch.int64, device=device),
        next_count=torch.zeros(1, dtype=torch.int64, device=device),
        current_document_offsets=torch.zeros(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        root_capacities=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        next_document_counts=torch.zeros(
            document_capacity, dtype=torch.int64, device=device
        ),
        rejection_candidate_counts=torch.zeros(
            scale_capacity * document_capacity,
            dtype=torch.int32,
            device=device,
        ),
        selected_scale_major_masks=empty(torch.uint8),
        publication_tile_counts=torch.empty(
            publication_tile_count, dtype=torch.int64, device=device
        ),
        publication_tile_offsets=torch.empty(
            publication_tile_count, dtype=torch.int64, device=device
        ),
        publication_scale_document_counts=torch.empty(
            scale_capacity * document_capacity,
            dtype=torch.int64,
            device=device,
        ),
        active_scale_count=torch.empty(1, dtype=torch.int64, device=device),
        route_document_ids=empty(torch.int64),
        route_scale_ids=empty(torch.int64),
        route_ordinals=empty(torch.int64),
        route_successor_masks=empty(torch.uint8),
        logical_row_count=torch.zeros((), dtype=torch.int64, device=device),
        scale_offsets=torch.zeros(
            scale_capacity + 1, dtype=torch.int64, device=device
        ),
        scale_counts=torch.zeros(
            scale_capacity, dtype=torch.int64, device=device
        ),
        scale_document_offsets=torch.zeros(
            scale_capacity,
            document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
        document_scale_prefixes=torch.zeros(
            scale_capacity,
            document_capacity,
            dtype=torch.int64,
            device=device,
        ),
        content_document_offsets=torch.zeros(
            document_capacity + 1, dtype=torch.int64, device=device
        ),
        source_to_sequence=empty(torch.int64),
        sequence_scale_ids=empty(torch.int64),
        sequence_ordinals=empty(torch.int64),
        child_capacities=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        current_scale=torch.empty(1, dtype=torch.int64, device=device),
        candidate_row_count=torch.empty(
            1, dtype=torch.int64, device=device
        ),
        selected_row_count=torch.empty(
            1, dtype=torch.int64, device=device
        ),
        avoided_row_count=torch.empty(
            1, dtype=torch.int64, device=device
        ),
        overflow_count=torch.empty(1, dtype=torch.int64, device=device),
        use_streaming=torch.empty(1, dtype=torch.int64, device=device),
        status=torch.zeros((), dtype=torch.int32, device=device),
        required_row_capacity=torch.zeros(
            (), dtype=torch.int64, device=device
        ),
        field_decode=allocate_counted_epsilon_ztc_field_rvq_workspace(
            reference,
            row_capacity=row_capacity,
            document_capacity=document_capacity,
            latent_dim=latent_dim,
            stage_count=stage_count,
            codebook_size=codebook_size,
            feature_dtype=feature_dtype,
        ),
        mask=allocate_counted_epsilon_ztc_mask_workspace(
            reference,
            row_capacity=row_capacity,
            feature_dtype=feature_dtype,
        ),
    )



__all__ = [
    "CountedEpsilonZTCRouteWorkspace",
    "allocate_counted_epsilon_ztc_route_workspace",
    "counted_route_index_wave",
]
