"""Source-neutral sparse Haar and epsilon zero-tree tensor algebra.

Dataset sources emit sparse spatial contributions.  This module is the sole
owner of the transform from those contributions to coefficient rows and ZTC
links.  Its storage grows with supplied sparse contributions and admitted
scale depth; raster area and the unvisited coefficient address space are not
storage dimensions.

All public operations mutate caller-owned tensors and retain device-resident
logical counts.  They contain no document loop, scale loop, tree walk, or
coefficient-capacity validity mask.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _compact_rectangular_morton_rank(row, column, height, width, bit_count):
    """Invert the compact Morton traversal for one rectangular coordinate."""

    rank = tl.zeros(row.shape, tl.int64)
    local_row = row
    local_column = column
    local_height = height
    local_width = width
    bit = bit_count - 1
    while bit >= 0:
        half = 1 << bit
        upper = tl.minimum(tl.maximum(local_height, 0), half)
        lower = tl.minimum(tl.maximum(local_height - half, 0), half)
        left = tl.minimum(tl.maximum(local_width, 0), half)
        right = tl.minimum(tl.maximum(local_width - half, 0), half)
        down = local_row >= half
        rightward = local_column >= half
        child = down.to(tl.int64) * 2 + rightward.to(tl.int64)
        rank += tl.where(child >= 1, upper * left, 0)
        rank += tl.where(child >= 2, upper * right, 0)
        rank += tl.where(child >= 3, lower * left, 0)
        local_row = tl.where(down, local_row - half, local_row)
        local_column = tl.where(
            rightward, local_column - half, local_column
        )
        local_height = tl.where(down, lower, upper)
        local_width = tl.where(rightward, right, left)
        bit -= 1
    return rank


@triton.jit(
    do_not_specialize=[
        "point_capacity",
        "scale_capacity",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["point_capacity", "scale_capacity"],
)
def _scatter_sparse_point_haar_kernel(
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
    maximum_morton_bit_count,
    CELLS_PER_BRICK: tl.constexpr,
    CHANNELS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    contribution = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    contribution_capacity = point_capacity * scale_capacity
    physical = contribution < contribution_capacity
    point = contribution // scale_capacity
    scale = contribution - point * scale_capacity
    source_live = point < tl.load(point_count)
    document = tl.load(point_document_ids + point, mask=source_live, other=0)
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
    cell_rank = _compact_rectangular_morton_rank(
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
        output_document_ids + contribution,
        tl.where(live, document, sentinel),
        mask=physical,
    )
    tl.store(
        output_scale_ids + contribution,
        tl.where(live, scale, sentinel),
        mask=physical,
    )
    tl.store(
        output_ordinals + contribution,
        tl.where(live, brick, sentinel),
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
            approximation_column = channel * CELLS_PER_BRICK + cell
            value = tl.where(
                (scale == 0) & (output_column == approximation_column),
                source,
                value,
            )
            for orientation in range(3):
                detail_column = (
                    orientation * CHANNELS * CELLS_PER_BRICK
                    + channel * CELLS_PER_BRICK
                    + cell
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
            output_values + contribution * ROW_WIDTH + output_column,
            tl.where(live, value, 0.0),
            mask=physical,
        )


@triton.jit(
    do_not_specialize=["row_capacity"],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _epsilon_support_kernel(
    document_ids,
    scale_ids,
    values,
    logical_row_count,
    document_rms,
    relative_epsilon,
    support,
    row_capacity,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < row_capacity) & (row < tl.load(logical_row_count))
    document = tl.load(document_ids + row, mask=live, other=0)
    scale = tl.load(scale_ids + row, mask=live, other=0)
    maximum = tl.zeros(row.shape, tl.float32)
    for column in range(ROW_WIDTH):
        maximum = tl.maximum(
            maximum,
            tl.abs(
                tl.load(
                    values + row * ROW_WIDTH + column,
                    mask=live,
                    other=0.0,
                ).to(tl.float32)
            ),
        )
    threshold = (
        tl.load(document_rms + document, mask=live, other=0.0)
        * tl.load(relative_epsilon + document, mask=live, other=0.0)
    )
    tl.store(support + row, (scale == 0) | (maximum > threshold), mask=live)


@triton.jit(
    do_not_specialize=["row_capacity", "scale_capacity"],
    do_not_specialize_on_alignment=["row_capacity", "scale_capacity"],
)
def _scatter_ztc_closure_kernel(
    document_ids,
    scale_ids,
    ordinals,
    support,
    logical_row_count,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_mask_bits,
    row_capacity,
    scale_capacity,
    BLOCK: tl.constexpr,
):
    link = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    link_capacity = row_capacity * (scale_capacity + 1)
    physical = link < link_capacity
    row = link // (scale_capacity + 1)
    slot = link - row * (scale_capacity + 1)
    row_live = row < tl.load(logical_row_count)
    document = tl.load(document_ids + row, mask=row_live, other=0)
    scale = tl.load(scale_ids + row, mask=row_live, other=0)
    ordinal = tl.load(ordinals + row, mask=row_live, other=0)
    significant = tl.load(support + row, mask=row_live, other=False)
    self_link = row_live & (slot == 0) & ((scale == 0) | significant)
    hop = tl.maximum(slot - 1, 0)
    ancestor_link = row_live & significant & (slot > 0) & (hop < scale)
    child_scale = scale - hop
    fine_hops = tl.minimum(hop, tl.maximum(scale - 1, 0))
    child_ordinal = ordinal >> (2 * fine_hops)
    parent_scale = child_scale - 1
    parent_ordinal = tl.where(
        child_scale == 1,
        child_ordinal,
        child_ordinal >> 2,
    )
    child_slot = child_ordinal & 3
    mask_bit = tl.where(child_scale == 1, 1, 1 << child_slot)
    live = physical & (self_link | ancestor_link)
    emitted_scale = tl.where(self_link, scale, parent_scale)
    emitted_ordinal = tl.where(self_link, ordinal, parent_ordinal)
    sentinel = tl.full(link.shape, 0x7FFFFFFFFFFFFFFF, tl.int64)
    tl.store(
        output_document_ids + link,
        tl.where(live, document, sentinel),
        mask=physical,
    )
    tl.store(
        output_scale_ids + link,
        tl.where(live, emitted_scale, sentinel),
        mask=physical,
    )
    tl.store(
        output_ordinals + link,
        tl.where(live, emitted_ordinal, sentinel),
        mask=physical,
    )
    for bit in range(4):
        tl.store(
            output_mask_bits + link * 4 + bit,
            tl.where(
                ancestor_link & ((mask_bit & (1 << bit)) != 0),
                1,
                0,
            ),
            mask=physical,
        )


def scatter_sparse_point_haar_contributions(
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
    *,
    scale_capacity: int,
    cells_per_brick: int,
    maximum_morton_bit_count: int,
) -> None:
    """Scatter sparse spatial deltas directly to every affected Haar band."""

    point_capacity = point_document_ids.shape[0]
    contribution_capacity = point_capacity * scale_capacity
    _scatter_sparse_point_haar_kernel[(triton.cdiv(contribution_capacity, 128),)](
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
        maximum_morton_bit_count,
        CELLS_PER_BRICK=cells_per_brick,
        CHANNELS=point_values.shape[1],
        ROW_WIDTH=output_values.shape[1],
        BLOCK=128,
    )


def stable_reduce_sparse_keyed_sums(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    values: torch.Tensor,
    output_document_ids: torch.Tensor,
    output_scale_ids: torch.Tensor,
    output_ordinals: torch.Tensor,
    output_values: torch.Tensor,
    output_logical_count: torch.Tensor,
) -> None:
    """Reduce equal sparse keys and publish document/scale/Morton order."""

    sentinel = torch.iinfo(torch.int64).max
    order = torch.argsort(ordinals, stable=True)
    order = order[torch.argsort(scale_ids[order], stable=True)]
    order = order[torch.argsort(document_ids[order], stable=True)]
    sorted_documents = document_ids[order]
    sorted_scales = scale_ids[order]
    sorted_ordinals = ordinals[order]
    sorted_values = values[order]
    live = sorted_documents != sentinel
    prior_equal = (
        (sorted_documents == torch.roll(sorted_documents, 1))
        & (sorted_scales == torch.roll(sorted_scales, 1))
        & (sorted_ordinals == torch.roll(sorted_ordinals, 1))
    )
    starts = live & (~prior_equal | (torch.arange(
        document_ids.shape[0], device=document_ids.device
    ) == 0))
    groups = torch.cumsum(starts.to(torch.int64), dim=0) - 1
    targets = torch.clamp(groups, min=0)
    output_document_ids.fill_(sentinel)
    output_scale_ids.fill_(sentinel)
    output_ordinals.fill_(sentinel)
    output_values.zero_()
    start_documents = torch.where(starts, sorted_documents, sentinel)
    start_scales = torch.where(starts, sorted_scales, sentinel)
    start_ordinals = torch.where(starts, sorted_ordinals, sentinel)
    output_document_ids.scatter_reduce_(
        0, targets, start_documents, reduce="amin", include_self=True
    )
    output_scale_ids.scatter_reduce_(
        0, targets, start_scales, reduce="amin", include_self=True
    )
    output_ordinals.scatter_reduce_(
        0, targets, start_ordinals, reduce="amin", include_self=True
    )
    output_values.index_add_(
        0,
        targets,
        sorted_values * live[:, None].to(sorted_values.dtype),
    )
    output_logical_count.copy_(torch.sum(starts.to(torch.int64)))


def haar_coefficients_from_child_moments(
    child_sums: torch.Tensor,
    normalization_spans: torch.Tensor,
    output_approximation: torch.Tensor,
    output_details: torch.Tensor,
) -> None:
    """Form approximation and three detail orientations from four moments."""

    inverse_span = torch.reciprocal(normalization_spans.to(child_sums.dtype))
    ul = child_sums[:, 0]
    ur = child_sums[:, 1]
    ll = child_sums[:, 2]
    lr = child_sums[:, 3]
    output_approximation.copy_((ul + ur + ll + lr) * inverse_span[:, None])
    output_details[:, 0].copy_((ul - ur + ll - lr) * inverse_span[:, None])
    output_details[:, 1].copy_((ul + ur - ll - lr) * inverse_span[:, None])
    output_details[:, 2].copy_((ul - ur - ll + lr) * inverse_span[:, None])


def sparse_parseval_rms(
    document_ids: torch.Tensor,
    values: torch.Tensor,
    logical_row_count: torch.Tensor,
    image_sizes: torch.Tensor,
    document_energy: torch.Tensor,
    document_rms: torch.Tensor,
    *,
    channels: int,
) -> None:
    """Compute image RMS from sparse orthonormal coefficients by Parseval."""

    row = torch.arange(document_ids.shape[0], device=document_ids.device)
    live = row < logical_row_count
    documents = torch.where(live, document_ids, 0)
    energy = torch.sum(values.to(torch.float32).square(), dim=1)
    document_energy.zero_()
    document_energy.index_add_(
        0, documents, energy * live.to(energy.dtype)
    )
    pixels = image_sizes[:, 0] * image_sizes[:, 1] * channels
    document_rms.copy_(
        torch.sqrt(document_energy / pixels.to(document_energy.dtype))
    )


def epsilon_support_from_sparse_coefficients(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    values: torch.Tensor,
    logical_row_count: torch.Tensor,
    document_rms: torch.Tensor,
    relative_epsilon: torch.Tensor,
    support: torch.Tensor,
) -> None:
    """Threshold only physically present coefficient rows."""

    row_capacity = document_ids.shape[0]
    _epsilon_support_kernel[(triton.cdiv(row_capacity, 128),)](
        document_ids,
        scale_ids,
        values,
        logical_row_count,
        document_rms,
        relative_epsilon,
        support,
        row_capacity,
        ROW_WIDTH=values.shape[1],
        BLOCK=128,
    )


def scatter_sparse_ztc_closure(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    support: torch.Tensor,
    logical_row_count: torch.Tensor,
    output_document_ids: torch.Tensor,
    output_scale_ids: torch.Tensor,
    output_ordinals: torch.Tensor,
    output_mask_bits: torch.Tensor,
    *,
    scale_capacity: int,
) -> None:
    """Emit only significant rows and their ancestor successor links."""

    row_capacity = document_ids.shape[0]
    link_capacity = row_capacity * (scale_capacity + 1)
    _scatter_ztc_closure_kernel[(triton.cdiv(link_capacity, 128),)](
        document_ids,
        scale_ids,
        ordinals,
        support,
        logical_row_count,
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        output_mask_bits,
        row_capacity,
        scale_capacity,
        BLOCK=128,
    )


def pack_reduced_ztc_masks(
    reduced_mask_bits: torch.Tensor,
    logical_row_count: torch.Tensor,
    successor_masks: torch.Tensor,
) -> None:
    """Pack four reduced child-presence columns into successor-mask bytes."""

    row = torch.arange(reduced_mask_bits.shape[0], device=reduced_mask_bits.device)
    live = row < logical_row_count
    packed = (
        (reduced_mask_bits[:, 0] > 0).to(torch.uint8)
        | ((reduced_mask_bits[:, 1] > 0).to(torch.uint8) << 1)
        | ((reduced_mask_bits[:, 2] > 0).to(torch.uint8) << 2)
        | ((reduced_mask_bits[:, 3] > 0).to(torch.uint8) << 3)
    )
    successor_masks.copy_(torch.where(live, packed, 0))


__all__ = [
    "epsilon_support_from_sparse_coefficients",
    "haar_coefficients_from_child_moments",
    "pack_reduced_ztc_masks",
    "scatter_sparse_point_haar_contributions",
    "scatter_sparse_ztc_closure",
    "sparse_parseval_rms",
    "stable_reduce_sparse_keyed_sums",
]
