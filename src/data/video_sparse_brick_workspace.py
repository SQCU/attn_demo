"""Budgeted video coefficient-brick workspace for one publication slot."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .multilod_image_level import coefficient_level_for_image
from .video_budgeted_coefficient_bricks import (
    compile_budgeted_video_coefficient_bricks,
)
from .video_sparse_brick_program import (
    AvcSparseBrickProgram,
    allocate_avc_sparse_brick_program,
)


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
    correction_row_capacity: int,
    correction_work_capacity: int,
) -> VideoSparseBrickWorkspace:
    """Allocate the literal budgeted brick relation and counted corrections."""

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
    work = compile_budgeted_video_coefficient_bricks(
        image_sizes,
        levels,
        torch.full(
            (document_count,), coefficient_budget, dtype=torch.int64
        ),
        maximum_scale_count=scale_count,
        cells_per_brick=cells_per_brick,
        device=reference.device,
    ).work
    device = reference.device
    device_image_sizes = image_sizes.to(
        device=device, non_blocking=True
    ).clone()
    device_levels = levels.to(device=device, non_blocking=True).clone()
    return VideoSparseBrickWorkspace(
        sample_ids=torch.empty(
            document_count, dtype=torch.int64, device=device
        ),
        image_sizes=device_image_sizes,
        levels=device_levels,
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
        program=allocate_avc_sparse_brick_program(
            reference,
            work,
            document_capacity=document_count,
            cells_per_brick=cells_per_brick,
            contribution_capacity=max(correction_work_capacity, 1),
            unique_capacity=max(correction_row_capacity, 1),
        ),
    )


__all__ = [
    "VideoSparseBrickWorkspace",
    "allocate_video_sparse_brick_workspace",
]
