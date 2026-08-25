"""Compile budgeted coefficient bricks directly to counted AVC sample work."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .sparse_raster_work_relation import RasterWorkRelation
from .video_serial_cuda import AvcPredictionTopologyRelation
from .video_sparse_demand import AvcSparseDemandRelation


class AvcSparseBrickContributionRelation(NamedTuple):
    brick_lengths: torch.Tensor
    brick_offsets: torch.Tensor
    local_child_ids: torch.Tensor
    unique_rows: torch.Tensor
    bounds: torch.Tensor
    logical_count: torch.Tensor


class AvcSparseBrickProgram(NamedTuple):
    work: RasterWorkRelation
    contributions: AvcSparseBrickContributionRelation
    demand: AvcSparseDemandRelation
    scan_workspace: torch.Tensor
    document_capacity: int
    cells_per_brick: int


def allocate_avc_sparse_brick_program(
    work: RasterWorkRelation,
    demand: AvcSparseDemandRelation,
    *,
    document_capacity: int,
    cells_per_brick: int,
    contribution_capacity: int,
) -> AvcSparseBrickProgram:
    """Allocate counted sample joins without a per-child carrier."""

    device = demand.unique_keys.device
    work_capacity = work.group_ids.numel()
    brick_lengths = torch.empty(
        work_capacity, dtype=torch.int64, device=device
    )
    workspace_bytes = int(
        torch.ops.attn_demo_video_cuda
        .avc_sparse_brick_program_workspace_bytes(brick_lengths)
    )
    return AvcSparseBrickProgram(
        work=work,
        contributions=AvcSparseBrickContributionRelation(
            brick_lengths=brick_lengths,
            brick_offsets=torch.empty(
                work_capacity + 1, dtype=torch.int64, device=device
            ),
            local_child_ids=torch.empty(
                contribution_capacity, dtype=torch.int32, device=device
            ),
            unique_rows=torch.empty(
                contribution_capacity, dtype=torch.int64, device=device
            ),
            bounds=torch.empty(
                contribution_capacity, 4, dtype=torch.int32, device=device
            ),
            logical_count=torch.empty(
                (), dtype=torch.int64, device=device
            ),
        ),
        demand=demand,
        scan_workspace=torch.empty(
            workspace_bytes, dtype=torch.uint8, device=device
        ),
        document_capacity=document_capacity,
        cells_per_brick=cells_per_brick,
    )


def bind_avc_sparse_brick_program(
    arena: AvcSparseBrickProgram,
    work: RasterWorkRelation,
    demand: AvcSparseDemandRelation,
    *,
    document_capacity: int,
) -> AvcSparseBrickProgram:
    """Bind exact work views to one preallocated contribution arena."""

    work_count = work.group_ids.numel()
    contributions = arena.contributions
    return AvcSparseBrickProgram(
        work=work,
        contributions=AvcSparseBrickContributionRelation(
            brick_lengths=contributions.brick_lengths.narrow(
                0, 0, work_count
            ),
            brick_offsets=contributions.brick_offsets.narrow(
                0, 0, work_count + 1
            ),
            local_child_ids=contributions.local_child_ids,
            unique_rows=contributions.unique_rows,
            bounds=contributions.bounds,
            logical_count=contributions.logical_count,
        ),
        demand=demand,
        scan_workspace=arena.scan_workspace,
        document_capacity=document_capacity,
        cells_per_brick=arena.cells_per_brick,
    )


def compile_avc_sparse_brick_program_out(
    program: AvcSparseBrickProgram,
    *,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    active_document_count: torch.Tensor,
    active_scale_count: torch.Tensor,
    document_packet_ids: torch.Tensor,
    packet_image_sizes: torch.Tensor,
    topology: AvcPredictionTopologyRelation,
) -> AvcSparseBrickProgram:
    """Emit target macroblock work once per retained coefficient brick."""

    work = program.work
    contributions = program.contributions
    demand = program.demand
    torch.ops.attn_demo_video_cuda.compile_avc_sparse_brick_program_out(
        image_sizes,
        levels,
        active_document_count,
        active_scale_count,
        work.group_ids,
        work.local_units,
        program.document_capacity,
        program.cells_per_brick,
        document_packet_ids,
        packet_image_sizes,
        topology.macroblocks_per_packet,
        contributions.brick_lengths,
        contributions.brick_offsets,
        program.scan_workspace,
        demand.hash_keys,
        demand.hash_rows,
        demand.unique_keys.numel(),
        contributions.local_child_ids,
        contributions.unique_rows,
        contributions.bounds,
        contributions.logical_count,
    )
    return program


__all__ = [
    "AvcSparseBrickContributionRelation",
    "AvcSparseBrickProgram",
    "allocate_avc_sparse_brick_program",
    "bind_avc_sparse_brick_program",
    "compile_avc_sparse_brick_program_out",
]
