"""Compile the bounded coarse-to-fine coefficient prefix decoded before A.

This relation is the initial source operand, not a second sparsity policy. It
uses the same per-document coefficient budget consumed by rejection. Later
A-selected appends extend the relation with sampled successor addresses; they
do not change the meaning of these rows or introduce a scale-sized arena.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .sparse_raster_work_relation import RasterWorkRelation


class BudgetedVideoCoefficientBrickPlan(NamedTuple):
    work: RasterWorkRelation


def budgeted_video_coefficient_brick_counts(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    coefficient_budgets: torch.Tensor,
    *,
    maximum_scale_count: int,
    cells_per_brick: int,
) -> torch.Tensor:
    scales = torch.arange(maximum_scale_count, dtype=torch.int64)[:, None]
    level_rows = levels.to(torch.int64)[None, :]
    exponents = torch.where(
        scales <= 1,
        level_rows,
        level_rows - scales + 1,
    ).clamp_min(0)
    spans = torch.bitwise_left_shift(torch.ones_like(exponents), exponents)
    heights = image_sizes[:, 0].to(torch.int64)[None, :]
    widths = image_sizes[:, 1].to(torch.int64)[None, :]
    plane_cells = (
        torch.div(heights + spans - 1, spans, rounding_mode="floor")
        * torch.div(widths + spans - 1, spans, rounding_mode="floor")
    )
    available = torch.div(
        plane_cells + cells_per_brick - 1,
        cells_per_brick,
        rounding_mode="floor",
    )
    available = torch.where(scales <= level_rows, available, 0)
    available[0].zero_()
    preceding = torch.cumsum(available, dim=0) - available
    selected = torch.minimum(
        available,
        (coefficient_budgets.to(torch.int64)[None, :] - preceding).clamp_min(0),
    )
    return selected.reshape(-1)


def compile_budgeted_video_coefficient_brick_offsets(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    coefficient_budgets: torch.Tensor,
    *,
    maximum_scale_count: int,
    cells_per_brick: int,
    device: torch.device,
) -> torch.Tensor:
    """Return only the counted coarse-first group relation on ``device``."""

    group_counts = budgeted_video_coefficient_brick_counts(
        image_sizes,
        levels,
        coefficient_budgets,
        maximum_scale_count=maximum_scale_count,
        cells_per_brick=cells_per_brick,
    )
    offsets = torch.empty(
        group_counts.shape[0] + 1, dtype=torch.int64, device=device
    )
    offsets[0].zero_()
    torch.cumsum(
        group_counts.to(device=device, non_blocking=True),
        dim=0,
        out=offsets[1:],
    )
    return offsets


def compile_budgeted_video_coefficient_bricks(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    coefficient_budgets: torch.Tensor,
    *,
    maximum_scale_count: int,
    cells_per_brick: int,
    device: torch.device,
) -> BudgetedVideoCoefficientBrickPlan:
    """Return coarse-first brick work selected by the caller's row budget."""

    documents = image_sizes.shape[0]
    group_counts = budgeted_video_coefficient_brick_counts(
        image_sizes,
        levels,
        coefficient_budgets,
        maximum_scale_count=maximum_scale_count,
        cells_per_brick=cells_per_brick,
    )
    total = int(group_counts.sum())
    device_counts = group_counts.to(device=device, non_blocking=True)
    group_offsets = torch.empty(
        group_counts.shape[0] + 1, dtype=torch.int64, device=device
    )
    group_offsets[0].zero_()
    torch.cumsum(device_counts, dim=0, out=group_offsets[1:])
    group_ids = torch.arange(
        maximum_scale_count * documents, dtype=torch.int64, device=device
    ).repeat_interleave(device_counts, output_size=total)
    group_begins = group_offsets[:-1].repeat_interleave(
        device_counts, output_size=total
    )
    return BudgetedVideoCoefficientBrickPlan(
        work=RasterWorkRelation(
            group_ids=group_ids,
            local_units=torch.arange(total, dtype=torch.int64, device=device)
            - group_begins,
            group_offsets=group_offsets,
        ),
    )


__all__ = [
    "BudgetedVideoCoefficientBrickPlan",
    "budgeted_video_coefficient_brick_counts",
    "compile_budgeted_video_coefficient_brick_offsets",
    "compile_budgeted_video_coefficient_bricks",
]
