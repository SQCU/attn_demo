"""One-pass selected-row accumulation of sparse Haar rectangles.

The shared event functional binary-matches an already-selected address
relation and atomically adds one rectangle's exact Haar interval weights.
Source-owned launchers supply rectangle geometry without creating a source-
specific coefficient carrier. No incidence relation is counted, allocated, or
replayed. Floating-point addition order follows accelerator scheduling, as it
did for the former CUDA ``index_add_`` reduction; address matching and every
individual odd-tail Haar weight remain exact.
"""

from __future__ import annotations

import triton
import triton.language as tl

from .haar import haar_rectangle_interval_weight_tl


@triton.jit
def _axis_candidate_count(
    start,
    stop,
    span,
    extent,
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
    last_full_stop = (last + 1) * span
    last_actual_stop = tl.minimum(last_full_stop, extent)
    last_boundary = nonempty & (
        (stop < last_actual_stop) | (last_actual_stop < last_full_stop)
    )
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
    extent,
    detail,
    ordinal,
):
    first = start // span
    last = tl.maximum(stop - 1, 0) // span
    first_boundary = start > first * span
    last_full_stop = (last + 1) * span
    last_actual_stop = tl.minimum(last_full_stop, extent)
    last_boundary = (stop < last_actual_stop) | (
        last_actual_stop < last_full_stop
    )
    first_detail_cell = tl.where(first_boundary, first, last)
    detail_cell = tl.where(ordinal == 0, first_detail_cell, last)
    return tl.where(detail, detail_cell, first + ordinal)


@triton.jit
def _selected_address_position(
    selected_keys,
    selected_count,
    document,
    basis_round,
    row,
    column,
    orientation,
    live,
):
    """Exact lexicographic lower bound in sorted ``[doc, b, y, x, o]`` rows."""

    low = tl.zeros(document.shape, tl.int64)
    high = selected_count.to(tl.int64) + tl.zeros(document.shape, tl.int64)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        middle_document = tl.load(
            selected_keys + middle * 5,
            mask=searching,
            other=0,
        )
        middle_round = tl.load(
            selected_keys + middle * 5 + 1,
            mask=searching,
            other=0,
        )
        middle_row = tl.load(
            selected_keys + middle * 5 + 2,
            mask=searching,
            other=0,
        )
        middle_column = tl.load(
            selected_keys + middle * 5 + 3,
            mask=searching,
            other=0,
        )
        middle_orientation = tl.load(
            selected_keys + middle * 5 + 4,
            mask=searching,
            other=0,
        )
        less = (middle_document < document) | (
            (middle_document == document)
            & (
                (middle_round < basis_round)
                | (
                    (middle_round == basis_round)
                    & (
                        (middle_row < row)
                        | (
                            (middle_row == row)
                            & (
                                (middle_column < column)
                                | (
                                    (middle_column == column)
                                    & (middle_orientation < orientation)
                                )
                            )
                        )
                    )
                )
            )
        )
        low = tl.where(searching & less, middle + 1, low)
        high = tl.where(searching & ~less, middle, high)
        searching = live & (low < high)

    in_range = live & (low < selected_count)
    found = in_range & (
        tl.load(selected_keys + low * 5, mask=in_range, other=-1)
        == document
    )
    found &= (
        tl.load(selected_keys + low * 5 + 1, mask=in_range, other=-1)
        == basis_round
    )
    found &= (
        tl.load(selected_keys + low * 5 + 2, mask=in_range, other=-1)
        == row
    )
    found &= (
        tl.load(selected_keys + low * 5 + 3, mask=in_range, other=-1)
        == column
    )
    found &= (
        tl.load(selected_keys + low * 5 + 4, mask=in_range, other=-1)
        == orientation
    )
    return low, found


@triton.jit
def accumulate_selected_haar_rectangle_event_tl(
    selected_keys,
    selected_count,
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
    INVERSE_SQRT2_TL: tl.constexpr,
    MAXIMUM_LEVEL_COUNT: tl.constexpr,
):
    """Match and accumulate one parallel rectangle/refinement event."""

    root = event == 0
    basis_round = tl.where(root, 0, (event - 1) // 3 + 1)
    orientation = tl.where(root, 0, (event - 1) % 3 + 1)
    depth = tl.where(root, level_count, level_count - basis_round + 1)
    span = 1 << tl.maximum(depth, 0)
    row_detail = (orientation & 2) != 0
    column_detail = (orientation & 1) != 0
    row_count = _axis_candidate_count(
        row_start, row_stop, span, height, row_detail, live
    )
    column_count = _axis_candidate_count(
        column_start, column_stop, span, width, column_detail, live
    )
    candidate_count = row_count * column_count
    preceding_stride = tl.maximum(span >> 1, 1)
    preceding_height = (height + preceding_stride - 1) // preceding_stride
    preceding_width = (width + preceding_stride - 1) // preceding_stride
    low_height = (preceding_height + 1) // 2
    low_width = (preceding_width + 1) // 2
    high_height = preceding_height // 2
    high_width = preceding_width // 2
    plane_height = tl.where(
        root,
        (height + span - 1) // span,
        tl.where(row_detail, high_height, low_height),
    )
    plane_width = tl.where(
        root,
        (width + span - 1) // span,
        tl.where(column_detail, high_width, low_width),
    )
    ordinal = tl.zeros(document.shape, tl.int64)
    visiting = live & (ordinal < candidate_count)
    while tl.sum(visiting.to(tl.int32), axis=0) > 0:
        safe_column_count = tl.maximum(column_count, 1)
        row_ordinal = ordinal // safe_column_count
        column_ordinal = ordinal - row_ordinal * safe_column_count
        row = _axis_candidate(
            row_start, row_stop, span, height, row_detail, row_ordinal
        )
        column = _axis_candidate(
            column_start,
            column_stop,
            span,
            width,
            column_detail,
            column_ordinal,
        )
        valid = visiting & (row < plane_height) & (column < plane_width)
        selected_position, present = _selected_address_position(
            selected_keys,
            selected_count,
            document,
            basis_round,
            row,
            column,
            orientation,
            valid,
        )
        weight = haar_rectangle_interval_weight_tl(
            basis_round,
            row,
            column,
            orientation,
            row_start,
            row_stop,
            column_start,
            column_stop,
            height,
            width,
            level_count,
            INVERSE_SQRT2_TL,
            MAXIMUM_LEVEL_COUNT,
        )
        tl.atomic_add(
            output_values + selected_position * 3 + channel,
            delta * weight,
            mask=present,
        )
        ordinal += visiting.to(tl.int64)
        visiting = live & (ordinal < candidate_count)


__all__ = [
    "accumulate_selected_haar_rectangle_event_tl",
]
