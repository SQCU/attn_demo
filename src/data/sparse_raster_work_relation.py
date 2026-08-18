"""Compile bounded raster geometry into a reusable flat device work relation."""

from typing import NamedTuple

import torch


class RasterWorkRelation(NamedTuple):
    group_ids: torch.Tensor
    local_units: torch.Tensor


def _maximum_units_by_scale(
    image_sizes: torch.Tensor,
    *,
    scale_capacity: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
) -> torch.Tensor:
    sizes = image_sizes.to(torch.int64)
    ratios = torch.div(
        sizes.amin(dim=1),
        target_coarsest_dimension,
        rounding_mode="floor",
    ).clamp_min(1)
    levels = torch.floor(torch.log2(ratios.to(torch.float64))).to(
        torch.int64
    ).clamp_min(minimum_levels)
    scales = torch.arange(scale_capacity, dtype=torch.int64)[:, None]
    level_rows = levels[None, :]
    exponents = torch.where(
        scales <= 1,
        level_rows,
        level_rows - scales + 1,
    ).clamp_min(0)
    spans = torch.bitwise_left_shift(torch.ones_like(exponents), exponents)
    heights = sizes[:, 0][None, :]
    widths = sizes[:, 1][None, :]
    plane_heights = torch.div(
        heights + spans - 1, spans, rounding_mode="floor"
    )
    plane_widths = torch.div(
        widths + spans - 1, spans, rounding_mode="floor"
    )
    cells = plane_heights * plane_widths
    fine_units = torch.div(cells + 127, 128, rounding_mode="floor")
    coarse_units = torch.div(
        cells + cells_per_brick - 1,
        cells_per_brick,
        rounding_mode="floor",
    )
    units = torch.where(spans * spans <= 64, fine_units, coarse_units)
    units = torch.where(scales <= level_rows, units, 0)
    return units.amax(dim=1)


def _expand_group_counts(
    counts: torch.Tensor, device: torch.device
) -> RasterWorkRelation:
    total = int(counts.sum())
    device_counts = counts.to(device=device, non_blocking=True)
    groups = torch.arange(
        counts.shape[0], dtype=torch.int64, device=device
    ).repeat_interleave(device_counts, output_size=total)
    offsets = torch.empty(
        counts.shape[0] + 1, dtype=torch.int64, device=device
    )
    offsets[0].zero_()
    torch.cumsum(device_counts, dim=0, out=offsets[1:])
    starts = offsets[:-1].repeat_interleave(
        device_counts, output_size=total
    )
    local = torch.arange(
        total, dtype=torch.int64, device=device
    ) - starts
    return RasterWorkRelation(group_ids=groups, local_units=local)


def compile_raster_work_relation(
    image_sizes: torch.Tensor,
    *,
    document_capacity: int,
    scale_capacity: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    device: torch.device,
) -> RasterWorkRelation:
    """Vectorize the maximum media geometry into ``(group, local)`` rows."""

    per_scale = _maximum_units_by_scale(
        image_sizes,
        scale_capacity=scale_capacity,
        target_coarsest_dimension=target_coarsest_dimension,
        minimum_levels=minimum_levels,
        cells_per_brick=cells_per_brick,
    )
    counts = per_scale[:, None].expand(-1, document_capacity).reshape(-1)
    return _expand_group_counts(counts, device)


__all__ = ["RasterWorkRelation", "compile_raster_work_relation"]
