"""Selected-only rectangle incidences for explicit two-dimensional Haar rows.

The relation is counted and emitted in parallel over rectangle/refinement
events.  Its storage is proportional to incidences with already-selected
coefficient rows, rather than the complete rectangle-by-scale candidate
relation.  Haar weights remain owned by :mod:`src.data.haar`; this module only
joins exact explicit addresses to the rectangles that can affect them.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class SelectedHaarRectangleIncidences(NamedTuple):
    """Positions in one selected-address relation and one rectangle relation."""

    selected_positions: torch.Tensor
    rectangle_positions: torch.Tensor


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


@triton.jit(
    do_not_specialize=["rectangle_count", "selected_count"],
    do_not_specialize_on_alignment=["rectangle_count", "selected_count"],
)
def _selected_rectangle_incidences_out(
    selected_keys,
    selected_count,
    rectangle_document_ids,
    row_starts,
    row_stops,
    column_starts,
    column_stops,
    query_grid_sizes,
    level_counts,
    incidence_offsets,
    selected_positions,
    rectangle_positions,
    incidence_counts,
    rectangle_count,
    EMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rectangle = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    event = tl.program_id(1).to(tl.int64) + tl.zeros((BLOCK,), tl.int64)
    physical = rectangle < rectangle_count
    document = tl.load(
        rectangle_document_ids + rectangle,
        mask=physical,
        other=0,
    ).to(tl.int64)
    level_count = tl.load(
        level_counts + document,
        mask=physical,
        other=0,
    ).to(tl.int64)
    live = physical & (event < 1 + 3 * level_count)
    root = event == 0
    basis_round = tl.where(root, 0, (event - 1) // 3 + 1)
    orientation = tl.where(root, 0, (event - 1) % 3 + 1)
    depth = tl.where(root, level_count, level_count - basis_round + 1)
    span = 1 << tl.maximum(depth, 0)
    height = tl.load(
        query_grid_sizes + document * 2,
        mask=live,
        other=1,
    ).to(tl.int64)
    width = tl.load(
        query_grid_sizes + document * 2 + 1,
        mask=live,
        other=1,
    ).to(tl.int64)
    row_start = tl.load(row_starts + rectangle, mask=live, other=0)
    row_stop = tl.load(row_stops + rectangle, mask=live, other=0)
    column_start = tl.load(column_starts + rectangle, mask=live, other=0)
    column_stop = tl.load(column_stops + rectangle, mask=live, other=0)
    row_detail = (orientation & 2) != 0
    column_detail = (orientation & 1) != 0
    row_count = _axis_candidate_count(
        row_start,
        row_stop,
        span,
        height,
        row_detail,
        live,
    )
    column_count = _axis_candidate_count(
        column_start,
        column_stop,
        span,
        width,
        column_detail,
        live,
    )
    candidate_count = row_count * column_count

    preceding_stride = tl.maximum(span >> 1, 1)
    preceding_height = (height + preceding_stride - 1) // preceding_stride
    preceding_width = (width + preceding_stride - 1) // preceding_stride
    low_height = (preceding_height + 1) // 2
    low_width = (preceding_width + 1) // 2
    high_height = preceding_height // 2
    high_width = preceding_width // 2
    root_height = (height + span - 1) // span
    root_width = (width + span - 1) // span
    plane_height = tl.where(
        root,
        root_height,
        tl.where(row_detail, high_height, low_height),
    )
    plane_width = tl.where(
        root,
        root_width,
        tl.where(column_detail, high_width, low_width),
    )

    relation_position = event * rectangle_count + rectangle
    write_position = tl.load(
        incidence_offsets + relation_position,
        mask=physical & EMIT,
        other=0,
    )
    emitted = tl.zeros((BLOCK,), tl.int64)
    ordinal = tl.zeros((BLOCK,), tl.int64)
    visiting = live & (ordinal < candidate_count)
    while tl.sum(visiting.to(tl.int32), axis=0) > 0:
        safe_column_count = tl.maximum(column_count, 1)
        row_ordinal = ordinal // safe_column_count
        column_ordinal = ordinal - row_ordinal * safe_column_count
        row = _axis_candidate(
            row_start,
            row_stop,
            span,
            height,
            row_detail,
            row_ordinal,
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
        if EMIT:
            tl.store(
                selected_positions + write_position + emitted,
                selected_position,
                mask=present,
            )
            tl.store(
                rectangle_positions + write_position + emitted,
                rectangle,
                mask=present,
            )
        emitted += present.to(tl.int64)
        ordinal += visiting.to(tl.int64)
        visiting = live & (ordinal < candidate_count)
    if not EMIT:
        tl.store(
            incidence_counts + relation_position,
            emitted,
            mask=physical,
        )


def selected_haar_rectangle_incidences(
    selected_keys: torch.Tensor,
    rectangle_document_ids: torch.Tensor,
    row_starts: torch.Tensor,
    row_stops: torch.Tensor,
    column_starts: torch.Tensor,
    column_stops: torch.Tensor,
    query_grid_sizes: torch.Tensor,
    level_counts: torch.Tensor,
) -> SelectedHaarRectangleIncidences:
    """Join sorted selected Haar keys to only their contributing rectangles."""

    rectangle_count = rectangle_document_ids.shape[0]
    selected_count = selected_keys.shape[0]
    if rectangle_count == 0 or selected_count == 0:
        empty = rectangle_document_ids.new_empty((0,))
        return SelectedHaarRectangleIncidences(empty, empty)

    maximum_level_count = int(level_counts.max().to(device="cpu"))
    event_count = 1 + 3 * maximum_level_count
    relation_count = rectangle_count * event_count
    incidence_counts = rectangle_document_ids.new_empty((relation_count,))
    block = 64
    grid = (triton.cdiv(rectangle_count, block), event_count)
    operands = (
        selected_keys,
        selected_count,
        rectangle_document_ids,
        row_starts,
        row_stops,
        column_starts,
        column_stops,
        query_grid_sizes,
        level_counts,
    )
    _selected_rectangle_incidences_out[grid](
        *operands,
        incidence_counts,
        incidence_counts,
        incidence_counts,
        incidence_counts,
        rectangle_count,
        EMIT=False,
        BLOCK=block,
    )
    incidence_offsets = torch.cat((
        incidence_counts.new_zeros(1),
        incidence_counts.cumsum(0),
    ))
    incidence_count = int(incidence_offsets[-1].to(device="cpu"))
    selected_positions = rectangle_document_ids.new_empty((incidence_count,))
    rectangle_positions = rectangle_document_ids.new_empty((incidence_count,))
    _selected_rectangle_incidences_out[grid](
        *operands,
        incidence_offsets,
        selected_positions,
        rectangle_positions,
        incidence_counts,
        rectangle_count,
        EMIT=True,
        BLOCK=block,
    )
    return SelectedHaarRectangleIncidences(
        selected_positions,
        rectangle_positions,
    )


__all__ = [
    "selected_haar_rectangle_incidences",
    "SelectedHaarRectangleIncidences",
]
