"""Resident coefficient-brick demand compilation without publication rows."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .multilod_image_level import coefficient_level_for_image
from .sparse_raster_work_relation import RasterWorkRelation
from .video_budgeted_coefficient_bricks import (
    compile_budgeted_video_coefficient_bricks,
)
from .video_serial_cuda import AvcPredictionTopologyRelation
from .video_sparse_demand import AvcSparseDemandRelation


class VideoSparseBrickDemandWorkspace(NamedTuple):
    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_packet_ids: torch.Tensor
    packet_image_sizes: torch.Tensor
    active_document_count: torch.Tensor
    active_scale_count: torch.Tensor
    work: RasterWorkRelation
    document_capacity: int
    cells_per_brick: int


def allocate_video_sparse_brick_demand_workspace(
    reference: torch.Tensor,
    *,
    document_capacity: int,
    packet_capacity: int,
    image_height: int,
    image_width: int,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
) -> VideoSparseBrickDemandWorkspace:
    """Allocate one future-width brick relation without contribution storage."""

    level = coefficient_level_for_image(
        image_height,
        image_width,
        target_coarsest_dimension,
        minimum_levels,
    )
    host_sizes = torch.tensor(
        ((image_height, image_width),), dtype=torch.int64
    ).expand(document_capacity, -1)
    host_levels = torch.full(
        (document_capacity,), level, dtype=torch.int64
    )
    work = compile_budgeted_video_coefficient_bricks(
        host_sizes,
        host_levels,
        torch.full(
            (document_capacity,), coefficient_budget, dtype=torch.int64
        ),
        maximum_scale_count=scale_count,
        cells_per_brick=cells_per_brick,
        device=reference.device,
    ).work
    device = reference.device
    return VideoSparseBrickDemandWorkspace(
        image_sizes=host_sizes.to(device=device, non_blocking=True).clone(),
        levels=host_levels.to(device=device, non_blocking=True).clone(),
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
        work=work,
        document_capacity=document_capacity,
        cells_per_brick=cells_per_brick,
    )


def stage_video_sparse_brick_demand_operands_out(
    workspace: VideoSparseBrickDemandWorkspace,
    document_packet_ids: torch.Tensor,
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
    workspace.packet_image_sizes[:, 0].fill_(image_height)
    workspace.packet_image_sizes[:, 1].fill_(image_width)
    return workspace


def append_video_sparse_brick_demands_out(
    workspace: VideoSparseBrickDemandWorkspace,
    demand: AvcSparseDemandRelation,
    topology: AvcPredictionTopologyRelation,
) -> AvcSparseDemandRelation:
    """Append the future-width brick union to one counted demand relation."""

    work = workspace.work
    torch.ops.attn_demo_video_cuda.append_avc_sparse_brick_demands_out(
        workspace.image_sizes,
        workspace.levels,
        workspace.active_document_count,
        workspace.active_scale_count,
        work.group_ids,
        work.local_units,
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
        demand.status,
    )
    return demand


__all__ = [
    "VideoSparseBrickDemandWorkspace",
    "allocate_video_sparse_brick_demand_workspace",
    "append_video_sparse_brick_demands_out",
    "stage_video_sparse_brick_demand_operands_out",
]
