"""Counted video coefficient-query and compact sample-demand workspaces."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .multilod_image_level import coefficient_level_for_image
from .sparse_raster_work_relation import RasterWorkRelation
from .video_budgeted_moment_query import compile_budgeted_video_moment_queries
from .video_moment_query import (
    AvcMomentQueryWorkspace,
    allocate_avc_moment_query_workspace,
)


class VideoSparseQueryWorkspace(NamedTuple):
    """One counted coefficient-query relation, independent of publication."""

    sample_ids: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_packet_ids: torch.Tensor
    packet_image_sizes: torch.Tensor
    active_document_count: torch.Tensor
    active_scale_count: torch.Tensor
    publish_topology: torch.Tensor
    work: RasterWorkRelation
    queries: AvcMomentQueryWorkspace


def _compile_query_geometry(
    *,
    document_count: int,
    image_height: int,
    image_width: int,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, RasterWorkRelation]:
    level = coefficient_level_for_image(
        image_height,
        image_width,
        target_coarsest_dimension,
        minimum_levels,
    )
    image_sizes = torch.tensor(
        ((image_height, image_width),), dtype=torch.int64
    ).expand(document_count, -1)
    levels = torch.full((document_count,), level, dtype=torch.int64)
    work = compile_budgeted_video_moment_queries(
        image_sizes,
        levels,
        torch.full(
            (document_count,), coefficient_budget, dtype=torch.int64
        ),
        maximum_scale_count=scale_count,
        cells_per_brick=cells_per_brick,
        device=device,
    )
    return image_sizes, levels, work


def _allocate_query_relation(
    reference: torch.Tensor,
    *,
    image_sizes_cpu: torch.Tensor,
    levels_cpu: torch.Tensor,
    work: RasterWorkRelation,
    packet_count: int,
    scale_count: int,
    cells_per_brick: int,
    query_work_capacity: int,
    contribution_capacity: int,
    unique_capacity: int,
) -> VideoSparseQueryWorkspace:
    device = reference.device
    document_count = image_sizes_cpu.shape[0]
    return VideoSparseQueryWorkspace(
        sample_ids=torch.empty(
            document_count, dtype=torch.int64, device=device
        ),
        image_sizes=image_sizes_cpu.to(
            device=device, non_blocking=True
        ).clone(),
        levels=levels_cpu.to(device=device, non_blocking=True).clone(),
        document_packet_ids=torch.empty(
            document_count, dtype=torch.int64, device=device
        ),
        packet_image_sizes=torch.empty(
            packet_count, 2, dtype=torch.int64, device=device
        ),
        active_document_count=torch.tensor(
            document_count, dtype=torch.int64, device=device
        ),
        active_scale_count=torch.tensor(
            scale_count, dtype=torch.int64, device=device
        ),
        publish_topology=torch.ones((), dtype=torch.uint8, device=device),
        work=work,
        queries=allocate_avc_moment_query_workspace(
            reference,
            work_capacity=query_work_capacity,
            document_capacity=document_count,
            cells_per_brick=cells_per_brick,
            contribution_capacity=contribution_capacity,
            unique_macroblock_capacity=unique_capacity,
        ),
    )


def allocate_video_sparse_query_workspace(
    reference: torch.Tensor,
    *,
    document_count: int,
    packet_count: int,
    image_height: int,
    image_width: int,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    contribution_rows_per_macroblock_scale: int,
) -> VideoSparseQueryWorkspace:
    """Allocate batch-local moment queries and actual contribution carriers."""

    image_sizes, levels, work = _compile_query_geometry(
        document_count=document_count,
        image_height=image_height,
        image_width=image_width,
        coefficient_budget=coefficient_budget,
        scale_count=scale_count,
        target_coarsest_dimension=target_coarsest_dimension,
        minimum_levels=minimum_levels,
        cells_per_brick=cells_per_brick,
        device=reference.device,
    )
    macroblocks = (
        (image_height + 15) // 16 * (image_width + 15) // 16
    )
    query_capacity = max(work.group_ids.numel() * cells_per_brick * 4, 1)
    contribution_capacity = max(
        query_capacity * contribution_rows_per_macroblock_scale, 1
    )
    return _allocate_query_relation(
        reference,
        image_sizes_cpu=image_sizes,
        levels_cpu=levels,
        work=work,
        packet_count=packet_count,
        scale_count=scale_count,
        cells_per_brick=cells_per_brick,
        query_work_capacity=max(work.group_ids.numel(), 1),
        contribution_capacity=contribution_capacity,
        unique_capacity=max(
            min(packet_count * macroblocks, contribution_capacity), 1
        ),
    )


def allocate_video_sparse_sample_demand_workspace(
    reference: torch.Tensor,
    *,
    document_count: int,
    packet_count: int,
    image_height: int,
    image_width: int,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
) -> VideoSparseQueryWorkspace:
    """Allocate keyed closure roots without any per-quadrant carriers."""

    image_sizes, levels, work = _compile_query_geometry(
        document_count=document_count,
        image_height=image_height,
        image_width=image_width,
        coefficient_budget=coefficient_budget,
        scale_count=scale_count,
        target_coarsest_dimension=target_coarsest_dimension,
        minimum_levels=minimum_levels,
        cells_per_brick=cells_per_brick,
        device=reference.device,
    )
    macroblocks_per_packet = (
        (image_height + 15) // 16 * (image_width + 15) // 16
    )
    return _allocate_query_relation(
        reference,
        image_sizes_cpu=image_sizes,
        levels_cpu=levels,
        work=work,
        packet_count=packet_count,
        scale_count=scale_count,
        cells_per_brick=cells_per_brick,
        query_work_capacity=1,
        contribution_capacity=1,
        unique_capacity=max(packet_count * macroblocks_per_packet, 1),
    )


__all__ = [
    "VideoSparseQueryWorkspace",
    "allocate_video_sparse_query_workspace",
    "allocate_video_sparse_sample_demand_workspace",
]
