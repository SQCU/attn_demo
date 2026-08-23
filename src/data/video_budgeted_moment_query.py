"""Compile the bounded coarse-to-fine coefficient prefix decoded before A.

This relation is the initial source operand, not a second sparsity policy.  It
uses the same per-document coefficient budget consumed by rejection.  Later
A-selected appends extend the relation with sampled successor addresses; they
do not change the meaning of these rows or introduce a scale-sized arena.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .sparse_raster_work_relation import RasterWorkRelation


class BudgetedVideoMomentQueryPlan(NamedTuple):
    work: RasterWorkRelation
    contribution_capacity: int


def compile_budgeted_video_moment_queries(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    coefficient_budgets: torch.Tensor,
    *,
    maximum_scale_count: int,
    cells_per_brick: int,
    device: torch.device,
) -> BudgetedVideoMomentQueryPlan:
    """Return coarse-first work and its analytic macroblock-intersection bound."""

    documents = image_sizes.shape[0]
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
    group_counts = selected.reshape(-1)
    total = int(group_counts.sum())
    half_spans = torch.div(spans, 2, rounding_mode="floor")
    macroblocks_per_axis = torch.where(
        half_spans > 0,
        torch.clamp(
            torch.div(half_spans, 16, rounding_mode="floor"), min=1
        ),
        0,
    )
    contributions_per_brick = (
        cells_per_brick * 4 * macroblocks_per_axis.square()
    )
    contribution_capacity = int(
        (selected * contributions_per_brick).sum()
    )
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
    return BudgetedVideoMomentQueryPlan(
        work=RasterWorkRelation(
            group_ids=group_ids,
            local_units=torch.arange(total, dtype=torch.int64, device=device)
            - group_begins,
            group_offsets=group_offsets,
        ),
        contribution_capacity=contribution_capacity,
    )


__all__ = [
    "BudgetedVideoMomentQueryPlan",
    "compile_budgeted_video_moment_queries",
]
