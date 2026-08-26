"""Sparse spatial-point contributions to counted Haar coefficient keys."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .sparse_haar_addressing import compact_rectangular_morton_rank

@triton.jit(
    do_not_specialize=[
        "point_capacity",
        "scale_capacity",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["point_capacity", "scale_capacity"],
)
def _scatter_sparse_point_haar_kernel(
    prefix_document_ids,
    prefix_scale_ids,
    prefix_ordinals,
    prefix_values,
    prefix_count,
    point_document_ids,
    point_rows,
    point_columns,
    point_values,
    point_count,
    image_sizes,
    levels,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_values,
    point_capacity,
    scale_capacity,
    output_capacity,
    required_capacity,
    status,
    document_count,
    maximum_morton_bit_count,
    CELLS_PER_BRICK: tl.constexpr,
    CHANNELS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    output = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = output < output_capacity
    prefix_rows = tl.load(prefix_count)
    from_prefix = physical & (output < prefix_rows)
    contribution = output - prefix_rows
    point = contribution // scale_capacity
    scale = contribution - point * scale_capacity
    source_live = physical & ~from_prefix & (point >= 0) & (
        point < tl.load(point_count)
    )
    document = tl.load(point_document_ids + point, mask=source_live, other=0)
    source_live &= (document >= 0) & (document < document_count)
    level = tl.load(levels + document, mask=source_live, other=-1)
    live = physical & source_live & (scale <= level)
    row = tl.load(point_rows + point, mask=live, other=0)
    column = tl.load(point_columns + point, mask=live, other=0)
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    exponent = tl.where(scale <= 1, level, level - scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    shape_height = (height + span - 1) // span
    shape_width = (width + span - 1) // span
    cell_row = row // span
    cell_column = column // span
    cell_rank = compact_rectangular_morton_rank(
        cell_row,
        cell_column,
        shape_height,
        shape_width,
        maximum_morton_bit_count,
    )
    brick = cell_rank // CELLS_PER_BRICK
    cell = cell_rank - brick * CELLS_PER_BRICK
    sentinel = tl.full(contribution.shape, 0x7FFFFFFFFFFFFFFF, tl.int64)
    tl.store(
        output_document_ids + output,
        tl.where(
            from_prefix,
            tl.load(prefix_document_ids + output, mask=from_prefix, other=sentinel),
            tl.where(live, document, sentinel),
        ),
        mask=physical,
    )
    tl.store(
        output_scale_ids + output,
        tl.where(
            from_prefix,
            tl.load(prefix_scale_ids + output, mask=from_prefix, other=sentinel),
            tl.where(live, scale, sentinel),
        ),
        mask=physical,
    )
    tl.store(
        output_ordinals + output,
        tl.where(
            from_prefix,
            tl.load(prefix_ordinals + output, mask=from_prefix, other=sentinel),
            tl.where(live, brick, sentinel),
        ),
        mask=physical,
    )
    inverse_span = 1.0 / span.to(tl.float32)
    half = span >> 1
    column_sign = tl.where((column % span) < half, 1.0, -1.0)
    row_sign = tl.where((row % span) < half, 1.0, -1.0)
    for output_column in range(ROW_WIDTH):
        value = tl.zeros(contribution.shape, tl.float32)
        for channel in range(CHANNELS):
            source = tl.load(
                point_values + point * CHANNELS + channel,
                mask=live,
                other=0.0,
            ).to(tl.float32) * inverse_span
            approximation_column = cell * CHANNELS + channel
            value = tl.where(
                (scale == 0) & (output_column == approximation_column),
                source,
                value,
            )
            for orientation in range(3):
                detail_column = (
                    cell * (3 * CHANNELS) + orientation * CHANNELS + channel
                )
                sign = tl.where(
                    orientation == 0,
                    column_sign,
                    tl.where(
                        orientation == 1,
                        row_sign,
                        row_sign * column_sign,
                    ),
                )
                value = tl.where(
                    (scale != 0) & (output_column == detail_column),
                    source * sign,
                    value,
                )
        tl.store(
            output_values + output * ROW_WIDTH + output_column,
            tl.where(
                from_prefix,
                tl.load(
                    prefix_values + output * ROW_WIDTH + output_column,
                    mask=from_prefix,
                    other=0.0,
                ),
                tl.where(live, value, 0.0),
            ),
            mask=physical,
        )
    leader = tl.program_id(0) == 0
    required = prefix_rows + tl.load(point_count) * scale_capacity
    tl.atomic_max(required_capacity, required, mask=leader)
    tl.atomic_or(status, 32, mask=leader & (required > output_capacity))

def scatter_sparse_point_haar_contributions(
    prefix_document_ids: torch.Tensor,
    prefix_scale_ids: torch.Tensor,
    prefix_ordinals: torch.Tensor,
    prefix_values: torch.Tensor,
    prefix_count: torch.Tensor,
    point_document_ids: torch.Tensor,
    point_rows: torch.Tensor,
    point_columns: torch.Tensor,
    point_values: torch.Tensor,
    point_count: torch.Tensor,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    output_document_ids: torch.Tensor,
    output_scale_ids: torch.Tensor,
    output_ordinals: torch.Tensor,
    output_values: torch.Tensor,
    required_capacity: torch.Tensor,
    status: torch.Tensor,
    *,
    scale_capacity: int,
    cells_per_brick: int,
    maximum_morton_bit_count: int,
) -> None:
    """Scatter sparse spatial deltas directly to every affected Haar band."""

    point_capacity = point_document_ids.shape[0]
    output_capacity = output_document_ids.shape[0]
    _scatter_sparse_point_haar_kernel[(triton.cdiv(output_capacity, 128),)](
        prefix_document_ids,
        prefix_scale_ids,
        prefix_ordinals,
        prefix_values,
        prefix_count,
        point_document_ids,
        point_rows,
        point_columns,
        point_values,
        point_count,
        image_sizes,
        levels,
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        output_values,
        point_capacity,
        scale_capacity,
        output_capacity,
        required_capacity,
        status,
        image_sizes.shape[0],
        maximum_morton_bit_count,
        CELLS_PER_BRICK=cells_per_brick,
        CHANNELS=point_values.shape[1],
        ROW_WIDTH=output_values.shape[1],
        BLOCK=128,
    )

__all__ = ["scatter_sparse_point_haar_contributions"]

