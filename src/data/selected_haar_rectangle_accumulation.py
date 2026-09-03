"""One-pass selected-row accumulation of sparse Haar rectangles.

The shared event functional hash-matches an already-selected unique address
relation and atomically adds one rectangle's exact Haar interval weights.
Source-owned launchers supply rectangle geometry without creating a source-
specific coefficient carrier. No incidence relation is counted, allocated,
sorted, or replayed. Floating-point addition order follows accelerator
scheduling, as it did for the former CUDA ``index_add_`` reduction; address
matching and every individual odd-tail Haar weight remain exact.
"""

from __future__ import annotations

import torch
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
def _selected_haar_address_hash(
    document,
    basis_round,
    row,
    column,
    orientation,
):
    """Mix one exact selected Haar row identity into an unsigned key."""

    value = document.to(tl.uint64)
    multiplier_a = tl.full(
        value.shape, -7046029254386353131, tl.int64
    ).to(tl.uint64)
    multiplier_b = tl.full(
        value.shape, -4658895280553007687, tl.int64
    ).to(tl.uint64)
    multiplier_c = tl.full(
        value.shape, -7723592293110705685, tl.int64
    ).to(tl.uint64)
    value = (value ^ basis_round.to(tl.uint64)) * multiplier_a
    value = (value ^ row.to(tl.uint64)) * multiplier_b
    value = (value ^ column.to(tl.uint64)) * multiplier_c
    value = (value ^ orientation.to(tl.uint64)) * multiplier_a
    value = (value ^ (value >> 30)) * multiplier_b
    value = (value ^ (value >> 27)) * multiplier_c
    return value ^ (value >> 31)


@triton.jit(do_not_specialize=["selected_count"])
def _insert_selected_haar_address_hash_kernel(
    selected_keys,
    selected_count,
    hash_positions,
    hash_mask: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Insert each contract-unique selected row into one open-addressed map."""

    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = position < selected_count
    document = tl.load(selected_keys + position * 5, mask=live, other=0)
    basis_round = tl.load(selected_keys + position * 5 + 1, mask=live, other=0)
    row = tl.load(selected_keys + position * 5 + 2, mask=live, other=0)
    column = tl.load(selected_keys + position * 5 + 3, mask=live, other=0)
    orientation = tl.load(
        selected_keys + position * 5 + 4, mask=live, other=0
    )
    slot = (
        _selected_haar_address_hash(
            document,
            basis_round,
            row,
            column,
            orientation,
        )
        & hash_mask
    ).to(tl.int64)
    pending = live
    empty = tl.full(position.shape, -1, tl.int64)
    inactive_comparison = tl.full(position.shape, -2, tl.int64)
    while tl.sum(pending.to(tl.int32), axis=0) > 0:
        previous = tl.atomic_cas(
            hash_positions + slot,
            tl.where(pending, empty, inactive_comparison),
            position.to(tl.int64),
        )
        inserted = pending & (previous == empty)
        pending &= ~inserted
        slot = tl.where(pending, (slot + 1) & hash_mask, slot)


def selected_haar_address_hash_table(
    selected_keys: torch.Tensor,
) -> torch.Tensor:
    """Index one existing unique ``[document, basis, y, x, orientation]`` relation."""

    selected_count = selected_keys.shape[0]
    capacity = 1 << max(1, (2 * selected_count - 1).bit_length())
    positions = torch.full(
        (capacity,),
        -1,
        dtype=torch.int64,
        device=selected_keys.device,
    )
    if selected_count == 0:
        return positions
    block = 256
    _insert_selected_haar_address_hash_kernel[
        (triton.cdiv(selected_count, block),)
    ](
        selected_keys,
        selected_count,
        positions,
        hash_mask=capacity - 1,
        BLOCK=block,
        num_warps=8,
    )
    return positions


@triton.jit
def _selected_haar_hash_position(
    selected_keys,
    hash_positions,
    hash_mask: tl.constexpr,
    document,
    basis_round,
    row,
    column,
    orientation,
    live,
):
    """Exact open-addressed lookup in unique ``[doc, b, y, x, o]`` rows."""

    slot = (
        _selected_haar_address_hash(
            document,
            basis_round,
            row,
            column,
            orientation,
        )
        & hash_mask
    ).to(tl.int64)
    searching = live
    found = tl.full(document.shape, False, tl.int1)
    selected_position = tl.zeros(document.shape, tl.int64)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        candidate = tl.load(hash_positions + slot, mask=searching, other=-1)
        occupied = searching & (candidate >= 0)
        safe_candidate = tl.where(occupied, candidate, 0)
        middle_document = tl.load(
            selected_keys + safe_candidate * 5,
            mask=occupied,
            other=0,
        )
        middle_round = tl.load(
            selected_keys + safe_candidate * 5 + 1,
            mask=occupied,
            other=0,
        )
        middle_row = tl.load(
            selected_keys + safe_candidate * 5 + 2,
            mask=occupied,
            other=0,
        )
        middle_column = tl.load(
            selected_keys + safe_candidate * 5 + 3,
            mask=occupied,
            other=0,
        )
        middle_orientation = tl.load(
            selected_keys + safe_candidate * 5 + 4,
            mask=occupied,
            other=0,
        )
        matched = occupied & (
            (middle_document == document)
            & (middle_round == basis_round)
            & (middle_row == row)
            & (middle_column == column)
            & (middle_orientation == orientation)
        )
        selected_position = tl.where(
            matched,
            safe_candidate,
            selected_position,
        )
        found |= matched
        searching = occupied & ~matched
        slot = tl.where(searching, (slot + 1) & hash_mask, slot)
    return selected_position, found


@triton.jit
def accumulate_selected_haar_rectangle_hashed_event_tl(
    selected_keys,
    selected_hash_positions,
    selected_hash_mask: tl.constexpr,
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
        selected_position, present = _selected_haar_hash_position(
            selected_keys,
            selected_hash_positions,
            selected_hash_mask,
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
    "accumulate_selected_haar_rectangle_hashed_event_tl",
    "selected_haar_address_hash_table",
]
