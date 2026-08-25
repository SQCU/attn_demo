"""Caller-owned coefficient-brick storage for sparse video publication."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .sparse_raster_work_relation import RasterWorkRelation
from .video_sparse_brick_program import (
    AvcSparseBrickProgram,
    allocate_avc_sparse_brick_program,
    bind_avc_sparse_brick_program,
)
from .video_sparse_demand import AvcSparseDemandRelation


class VideoSparseBrickWorkspace(NamedTuple):
    sample_ids: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_packet_ids: torch.Tensor
    packet_image_sizes: torch.Tensor
    active_document_count: torch.Tensor
    active_scale_count: torch.Tensor
    program: AvcSparseBrickProgram


def allocate_video_sparse_brick_workspace(
    reference: torch.Tensor,
    demand: AvcSparseDemandRelation,
    *,
    document_capacity: int,
    packet_capacity: int,
    scale_capacity: int,
    work_capacity: int,
    cells_per_brick: int,
    contribution_capacity: int,
) -> VideoSparseBrickWorkspace:
    """Allocate one physical publication arena from compiled high waters."""

    device = reference.device
    work = RasterWorkRelation(
        group_ids=torch.empty(
            work_capacity, dtype=torch.int64, device=device
        ),
        local_units=torch.empty(
            work_capacity, dtype=torch.int64, device=device
        ),
        group_offsets=torch.empty(
            scale_capacity * document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
    )
    return VideoSparseBrickWorkspace(
        sample_ids=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        image_sizes=torch.empty(
            document_capacity, 2, dtype=torch.int64, device=device
        ),
        levels=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        document_packet_ids=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        packet_image_sizes=torch.empty(
            packet_capacity, 2, dtype=torch.int64, device=device
        ),
        active_document_count=torch.empty(
            (), dtype=torch.int64, device=device
        ),
        active_scale_count=torch.empty((), dtype=torch.int64, device=device),
        program=allocate_avc_sparse_brick_program(
            work,
            demand,
            document_capacity=document_capacity,
            cells_per_brick=cells_per_brick,
            contribution_capacity=contribution_capacity,
        ),
    )


def bind_video_sparse_brick_workspace(
    arena: VideoSparseBrickWorkspace,
    demand: AvcSparseDemandRelation,
    *,
    document_count: int,
    scale_count: int,
    work_count: int,
) -> VideoSparseBrickWorkspace:
    """Bind exact views without allocating or copying coefficient rows."""

    work = RasterWorkRelation(
        group_ids=arena.program.work.group_ids.narrow(0, 0, work_count),
        local_units=arena.program.work.local_units.narrow(0, 0, work_count),
        group_offsets=arena.program.work.group_offsets.narrow(
            0, 0, scale_count * document_count + 1
        ),
    )
    return VideoSparseBrickWorkspace(
        sample_ids=arena.sample_ids.narrow(0, 0, document_count),
        image_sizes=arena.image_sizes.narrow(0, 0, document_count),
        levels=arena.levels.narrow(0, 0, document_count),
        document_packet_ids=arena.document_packet_ids.narrow(
            0, 0, document_count
        ),
        packet_image_sizes=arena.packet_image_sizes,
        active_document_count=arena.active_document_count,
        active_scale_count=arena.active_scale_count,
        program=bind_avc_sparse_brick_program(
            arena.program,
            work,
            demand,
            document_capacity=document_count,
        ),
    )


def stage_video_sparse_brick_workspace_out(
    workspace: VideoSparseBrickWorkspace,
    *,
    sample_ids: torch.Tensor,
    levels: torch.Tensor,
    group_offsets: torch.Tensor,
    document_packet_ids: torch.Tensor,
    image_height: int,
    image_width: int,
    scale_count: int,
) -> VideoSparseBrickWorkspace:
    """Fill one exact publication view from compact planned columns."""

    documents = sample_ids.numel()
    workspace.active_document_count.fill_(documents)
    workspace.active_scale_count.fill_(scale_count)
    workspace.sample_ids.copy_(sample_ids, non_blocking=True)
    workspace.levels.copy_(levels, non_blocking=True)
    workspace.program.work.group_offsets.copy_(
        group_offsets, non_blocking=True
    )
    workspace.document_packet_ids.copy_(
        document_packet_ids, non_blocking=True
    )
    workspace.image_sizes[:, 0].fill_(image_height)
    workspace.image_sizes[:, 1].fill_(image_width)
    workspace.packet_image_sizes[:, 0].fill_(image_height)
    workspace.packet_image_sizes[:, 1].fill_(image_width)
    torch.ops.attn_demo_video_cuda.expand_avc_sparse_brick_work_out(
        workspace.program.work.group_offsets,
        workspace.program.work.group_ids,
        workspace.program.work.local_units,
    )
    return workspace


__all__ = [
    "VideoSparseBrickWorkspace",
    "allocate_video_sparse_brick_workspace",
    "bind_video_sparse_brick_workspace",
    "stage_video_sparse_brick_workspace_out",
]
