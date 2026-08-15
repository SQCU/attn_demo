"""Composition-owned workspaces for one A/B sparse route transaction."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .sparse_route_latent_join import (
    SparseRouteLatentJoinWorkspace,
    allocate_sparse_route_latent_join_workspace,
)
from .sparse_route_target_join import (
    SparseRouteTargetJoinWorkspace,
    allocate_sparse_route_target_join_workspace,
)

@dataclass(slots=True)
class SparseRouteJoinWorkspace:
    """Caller-owned arenas for the three joins in one A/B model call."""

    a_target_join: SparseRouteTargetJoinWorkspace
    b_target_join: SparseRouteTargetJoinWorkspace
    a_to_b_latent_join: SparseRouteLatentJoinWorkspace


def allocate_sparse_route_join_workspace(
    reference: torch.Tensor,
    *,
    query_capacity: int,
    source_capacity: int,
    document_capacity: int,
    scale_capacity: int,
    value_width: int,
    latent_width: int,
    value_dtype: torch.dtype,
    latent_dtype: torch.dtype,
) -> SparseRouteJoinWorkspace:
    """Allocate the two GT joins and one A-to-B join for a model call."""

    target_kwargs = dict(
        query_capacity=query_capacity,
        document_capacity=document_capacity,
        scale_capacity=scale_capacity,
        value_width=value_width,
        value_dtype=value_dtype,
    )
    return SparseRouteJoinWorkspace(
        a_target_join=allocate_sparse_route_target_join_workspace(
            reference, **target_kwargs
        ),
        b_target_join=allocate_sparse_route_target_join_workspace(
            reference, **target_kwargs
        ),
        a_to_b_latent_join=allocate_sparse_route_latent_join_workspace(
            reference,
            query_capacity=query_capacity,
            source_capacity=source_capacity,
            width=latent_width,
            dtype=latent_dtype,
        ),
    )


__all__ = [
    "SparseRouteJoinWorkspace",
    "allocate_sparse_route_join_workspace",
]
