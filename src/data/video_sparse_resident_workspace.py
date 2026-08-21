"""Resident sparse-video query storage, independent of publication batches."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .multilod_image_level import coefficient_level_for_image
from .video_budgeted_moment_query import compile_budgeted_video_moment_queries
from .video_moment_query import (
    AvcMomentQueryWorkspace,
    allocate_avc_moment_query_workspace,
)


class VideoResidentQueryWorkspace(NamedTuple):
    sample_ids: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_packet_ids: torch.Tensor
    packet_image_sizes: torch.Tensor
    active_document_count: torch.Tensor
    active_scale_count: torch.Tensor
    publish_topology: torch.Tensor
    work_group_ids: torch.Tensor
    work_local_units: torch.Tensor
    queries: AvcMomentQueryWorkspace


def allocate_video_resident_query_workspace(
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
) -> VideoResidentQueryWorkspace:
    """Allocate the union query whose samples feed many publications."""

    device = reference.device
    level = coefficient_level_for_image(
        image_height,
        image_width,
        target_coarsest_dimension,
        minimum_levels,
    )
    image_sizes_cpu = torch.tensor(
        ((image_height, image_width),), dtype=torch.int64
    ).expand(document_count, -1)
    levels_cpu = torch.full((document_count,), level, dtype=torch.int64)
    work_budgets = torch.full(
        (document_count,), coefficient_budget // 2, dtype=torch.int64
    )
    work = compile_budgeted_video_moment_queries(
        image_sizes_cpu,
        levels_cpu,
        work_budgets,
        maximum_scale_count=scale_count,
        cells_per_brick=cells_per_brick,
        device=device,
    )
    macroblocks = (
        (image_height + 15) // 16 * (image_width + 15) // 16
    )
    queries = allocate_avc_moment_query_workspace(
        reference,
        work_capacity=max(work.group_ids.numel(), 1),
        document_capacity=document_count,
        cells_per_brick=cells_per_brick,
        contribution_capacity=max(
            document_count
            * scale_count
            * macroblocks
            * contribution_rows_per_macroblock_scale,
            1,
        ),
        unique_macroblock_capacity=max(packet_count * macroblocks, 1),
    )
    return VideoResidentQueryWorkspace(
        sample_ids=torch.empty(
            document_count, dtype=torch.int64, device=device
        ),
        image_sizes=image_sizes_cpu.to(device=device, non_blocking=True).clone(),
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
        work_group_ids=work.group_ids,
        work_local_units=work.local_units,
        queries=queries,
    )


__all__ = [
    "VideoResidentQueryWorkspace",
    "allocate_video_resident_query_workspace",
]
