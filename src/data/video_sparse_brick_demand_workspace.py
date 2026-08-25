"""Resident coefficient-brick demand compilation without publication rows."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_cuda import AvcPredictionTopologyRelation
from .video_sparse_demand import AvcSparseDemandRelation


class VideoSparseBrickDemandWorkspace(NamedTuple):
    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_packet_ids: torch.Tensor
    packet_image_sizes: torch.Tensor
    active_document_count: torch.Tensor
    active_scale_count: torch.Tensor
    group_offsets: torch.Tensor
    document_capacity: int
    cells_per_brick: int
    work_count: int


def allocate_video_sparse_brick_demand_workspace(
    reference: torch.Tensor,
    *,
    document_capacity: int,
    packet_capacity: int,
    scale_count: int,
    cells_per_brick: int,
) -> VideoSparseBrickDemandWorkspace:
    """Allocate one program-width carrier; planning owns its exact views."""

    device = reference.device
    return VideoSparseBrickDemandWorkspace(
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
        group_offsets=torch.empty(
            scale_count * document_capacity + 1,
            dtype=torch.int64,
            device=device,
        ),
        document_capacity=document_capacity,
        cells_per_brick=cells_per_brick,
        work_count=0,
    )


def bind_video_sparse_brick_demand_workspace(
    arena: VideoSparseBrickDemandWorkspace,
    *,
    document_count: int,
    scale_count: int,
    work_count: int,
) -> VideoSparseBrickDemandWorkspace:
    """Return exact views over one preallocated program-width arena."""

    return VideoSparseBrickDemandWorkspace(
        image_sizes=arena.image_sizes.narrow(0, 0, document_count),
        levels=arena.levels.narrow(0, 0, document_count),
        document_packet_ids=arena.document_packet_ids.narrow(
            0, 0, document_count
        ),
        packet_image_sizes=arena.packet_image_sizes,
        active_document_count=arena.active_document_count,
        active_scale_count=arena.active_scale_count,
        group_offsets=arena.group_offsets.narrow(
            0, 0, scale_count * document_count + 1
        ),
        document_capacity=document_count,
        cells_per_brick=arena.cells_per_brick,
        work_count=work_count,
    )


def stage_video_sparse_brick_demand_operands_out(
    workspace: VideoSparseBrickDemandWorkspace,
    document_packet_ids: torch.Tensor,
    levels: torch.Tensor,
    group_offsets: torch.Tensor,
    *,
    image_height: int,
    image_width: int,
    scale_count: int,
) -> VideoSparseBrickDemandWorkspace:
    """Stage one resident program's counted document/packet operands."""

    documents = document_packet_ids.numel()
    workspace.active_document_count.fill_(documents)
    workspace.active_scale_count.fill_(scale_count)
    workspace.document_packet_ids[:documents].copy_(
        document_packet_ids, non_blocking=True
    )
    workspace.levels.copy_(levels, non_blocking=True)
    workspace.group_offsets.copy_(group_offsets, non_blocking=True)
    workspace.image_sizes[:, 0].fill_(image_height)
    workspace.image_sizes[:, 1].fill_(image_width)
    workspace.packet_image_sizes[:, 0].fill_(image_height)
    workspace.packet_image_sizes[:, 1].fill_(image_width)
    return workspace


def append_video_sparse_brick_demands_out(
    workspace: VideoSparseBrickDemandWorkspace,
    demand: AvcSparseDemandRelation,
    topology: AvcPredictionTopologyRelation,
) -> AvcSparseDemandRelation:
    """Append the future-width brick union to one counted demand relation."""

    torch.ops.attn_demo_video_cuda.append_avc_sparse_brick_demands_out(
        workspace.image_sizes,
        workspace.levels,
        workspace.active_document_count,
        workspace.active_scale_count,
        workspace.group_offsets,
        workspace.work_count,
        workspace.document_capacity,
        workspace.cells_per_brick,
        workspace.document_packet_ids,
        workspace.packet_image_sizes,
        topology.macroblocks_per_packet,
        demand.hash_keys,
        demand.hash_rows,
        demand.unique_keys,
        demand.unique_program_rows,
        demand.unique_sample_requirements,
        demand.unique_count,
    )
    return demand


__all__ = [
    "VideoSparseBrickDemandWorkspace",
    "allocate_video_sparse_brick_demand_workspace",
    "append_video_sparse_brick_demands_out",
    "bind_video_sparse_brick_demand_workspace",
    "stage_video_sparse_brick_demand_operands_out",
]
