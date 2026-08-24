"""One counted keyed macroblock-demand relation shared by video leaves."""

from __future__ import annotations

from typing import NamedTuple

import torch


class AvcSparseDemandRelation(NamedTuple):
    hash_keys: torch.Tensor
    hash_rows: torch.Tensor
    unique_keys: torch.Tensor
    unique_program_rows: torch.Tensor
    unique_sample_requirements: torch.Tensor
    processed_sample_requirements: torch.Tensor
    unique_count: torch.Tensor
    status: torch.Tensor


def allocate_avc_sparse_demand_relation(
    reference: torch.Tensor,
    *,
    unique_capacity: int,
) -> AvcSparseDemandRelation:
    """Allocate one keyed relation; logical count remains device authority."""

    hash_capacity = 1 << max(1, 2 * unique_capacity - 1).bit_length()
    device = reference.device
    return AvcSparseDemandRelation(
        hash_keys=torch.empty(
            hash_capacity, dtype=torch.int64, device=device
        ),
        hash_rows=torch.empty(
            hash_capacity, dtype=torch.int64, device=device
        ),
        unique_keys=torch.empty(
            unique_capacity, dtype=torch.int64, device=device
        ),
        unique_program_rows=torch.empty(
            unique_capacity, dtype=torch.int64, device=device
        ),
        unique_sample_requirements=torch.empty(
            unique_capacity, dtype=torch.int32, device=device
        ),
        processed_sample_requirements=torch.empty(
            unique_capacity, dtype=torch.int32, device=device
        ),
        unique_count=torch.empty((), dtype=torch.int64, device=device),
        status=torch.empty((), dtype=torch.int32, device=device),
    )


def initialize_avc_sparse_demand_relation_out(
    demand: AvcSparseDemandRelation,
    sample_states: torch.Tensor,
) -> AvcSparseDemandRelation:
    """Initialize one resident counted demand/sample cache."""

    torch.ops.attn_demo_video_cuda.initialize_avc_sparse_demand_out(
        demand.hash_keys,
        demand.hash_rows,
        demand.unique_keys,
        demand.unique_program_rows,
        demand.unique_sample_requirements,
        demand.processed_sample_requirements,
        demand.unique_count,
        sample_states,
        demand.status,
    )
    return demand


__all__ = [
    "AvcSparseDemandRelation",
    "allocate_avc_sparse_demand_relation",
    "initialize_avc_sparse_demand_relation_out",
]
