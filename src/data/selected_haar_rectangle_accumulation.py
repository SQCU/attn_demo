"""Direct selected-row accumulation for exact-dyadic Haar rectangles.

The event functional derives the canonical scalar complete-row position of
each intersecting basis function, locates it in the shared scalar membership
index, and atomically accumulates its closed-form interval weight.  It creates
no address tuple, coefficient incidence relation, or acquisition-local hash
table.  This functional is intentionally exact-dyadic; odd-tail sampled fields
use the packed general Haar analyzer instead.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _axis_candidate_count(
    start,
    stop,
    span,
    detail,
    live,
):
    nonempty = live & (stop > start)
    first = start // span
    last = tl.maximum(stop - 1, 0) // span
    approximation_count = tl.where(
        nonempty,
        (stop + span - 1) // span - first,
        0,
    )
    first_boundary = nonempty & (start > first * span)
    last_boundary = nonempty & (stop < (last + 1) * span)
    distinct_last = last_boundary & (~first_boundary | (last != first))
    detail_count = (
        first_boundary.to(tl.int64) + distinct_last.to(tl.int64)
    )
    return tl.where(detail, detail_count, approximation_count)


@triton.jit
def _axis_candidate(
    start,
    stop,
    span,
    detail,
    ordinal,
):
    first = start // span
    last = tl.maximum(stop - 1, 0) // span
    first_boundary = start > first * span
    first_detail_cell = tl.where(first_boundary, first, last)
    detail_cell = tl.where(ordinal == 0, first_detail_cell, last)
    return tl.where(detail, detail_cell, first + ordinal)


@triton.jit
def _selected_complete_row_member_position(
    selected_complete_row_positions,
    selected_member_positions,
    selected_count,
    complete_row_position,
    live,
):
    """Locate one scalar identity in the pre-existing sorted membership index."""

    low = tl.zeros(complete_row_position.shape, tl.int64)
    high = selected_count.to(tl.int64) + tl.zeros(
        complete_row_position.shape, tl.int64
    )
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        middle_position = tl.load(
            selected_complete_row_positions + middle,
            mask=searching,
            other=-1,
        )
        advances = middle_position < complete_row_position
        low = tl.where(searching & advances, middle + 1, low)
        high = tl.where(searching & ~advances, middle, high)
        searching = live & (low < high)
    in_range = live & (low < selected_count)
    matched = in_range & (
        tl.load(
            selected_complete_row_positions + low,
            mask=in_range,
            other=-1,
        )
        == complete_row_position
    )
    member_position = tl.load(
        selected_member_positions + low,
        mask=matched,
        other=0,
    )
    return member_position, matched


@triton.jit
def _exact_dyadic_axis_interval_weight(
    node_coordinate,
    detail,
    interval_start,
    interval_stop,
    span,
):
    """Closed-form interval sum for one exact-dyadic Haar basis function."""

    node_start = node_coordinate * span
    node_stop = node_start + span
    overlap_start = tl.maximum(interval_start, node_start)
    overlap_stop = tl.minimum(interval_stop, node_stop)
    overlap_count = tl.maximum(overlap_stop - overlap_start, 0)
    half = span >> 1
    middle = node_start + half
    left_count = tl.maximum(tl.minimum(overlap_stop, middle) - overlap_start, 0)
    right_count = tl.maximum(overlap_stop - tl.maximum(overlap_start, middle), 0)
    signed_count = tl.where(detail, left_count - right_count, overlap_count)
    return signed_count.to(tl.float32) * tl.rsqrt(span.to(tl.float32))


@triton.jit
def accumulate_selected_dyadic_haar_rectangle_event_tl(
    selected_complete_row_positions,
    selected_member_positions,
    selected_count,
    complete_row_origins,
    document,
    channel,
    row_start,
    row_stop,
    column_start,
    column_stop,
    delta,
    height,
    width,
    level_count,
    event,
    output_values,
    live,
):
    """Match and accumulate one exact-dyadic rectangle/refinement event.

    For root area ``R`` and round ``b >= 1``, every orientation plane has
    ``R * 4**(b - 1)`` rows.  The preceding root and three-plane rounds contain
    exactly that many rows together, so orientation ``o in [1, 3]`` begins at
    ``o * R * 4**(b - 1)``.  This remains true for odd or non-square root grids;
    exact dyadicity constrains only each leaf extent to ``root * 2**levels``.
    """

    root = event == 0
    basis_round = tl.where(root, 0, (event - 1) // 3 + 1)
    orientation = tl.where(root, 0, (event - 1) % 3 + 1)
    depth = tl.where(root, level_count, level_count - basis_round + 1)
    span = 1 << tl.maximum(depth, 0)
    row_detail = (orientation & 2) != 0
    column_detail = (orientation & 1) != 0
    row_count = _axis_candidate_count(
        row_start, row_stop, span, row_detail, live
    )
    column_count = _axis_candidate_count(
        column_start, column_stop, span, column_detail, live
    )
    candidate_count = row_count * column_count
    root_height = height >> level_count
    root_width = width >> level_count
    refinement_scale = 1 << tl.maximum(basis_round - 1, 0)
    detail_plane_height = root_height * refinement_scale
    detail_plane_width = root_width * refinement_scale
    plane_height = tl.where(root, root_height, detail_plane_height)
    plane_width = tl.where(root, root_width, detail_plane_width)
    ordinal = tl.zeros(document.shape, tl.int64)
    visiting = live & (ordinal < candidate_count)
    while tl.sum(visiting.to(tl.int32), axis=0) > 0:
        safe_column_count = tl.maximum(column_count, 1)
        row_ordinal = ordinal // safe_column_count
        column_ordinal = ordinal - row_ordinal * safe_column_count
        row = _axis_candidate(
            row_start, row_stop, span, row_detail, row_ordinal
        )
        column = _axis_candidate(
            column_start,
            column_stop,
            span,
            column_detail,
            column_ordinal,
        )
        valid = visiting & (row < plane_height) & (column < plane_width)
        detail_plane_count = detail_plane_height * detail_plane_width
        local_complete_row_position = tl.where(
            root,
            row * root_width + column,
            orientation * detail_plane_count + row * detail_plane_width + column,
        )
        complete_row_position = tl.load(
            complete_row_origins + document,
            mask=valid,
            other=0,
        ) + local_complete_row_position
        selected_position, present = _selected_complete_row_member_position(
            selected_complete_row_positions,
            selected_member_positions,
            selected_count,
            complete_row_position,
            valid,
        )
        row_weight = _exact_dyadic_axis_interval_weight(
            row,
            row_detail,
            row_start,
            row_stop,
            span,
        )
        column_weight = _exact_dyadic_axis_interval_weight(
            column,
            column_detail,
            column_start,
            column_stop,
            span,
        )
        tl.atomic_add(
            output_values + selected_position * 3 + channel,
            delta * row_weight * column_weight,
            mask=present,
        )
        ordinal += visiting.to(tl.int64)
        visiting = live & (ordinal < candidate_count)


__all__ = [
    "accumulate_selected_dyadic_haar_rectangle_event_tl",
]
