"""One causal product-refinement reduction over arbitrary finite axes."""

from __future__ import annotations

from importlib.util import find_spec
from typing import NamedTuple

import torch

_with_triton = find_spec("triton") is not None
if _with_triton:
    import triton
    import triton.language as tl

from .finite_schedule import ProductRefinementSchedule, dyadic_product_schedule, schedule_morton_ranks
from .source_sampling import exclusive_prefix_offsets, packed_owner_ids

_RAGGED_ORDER_BLOCK = 256
_DIGIT_RUNTIME_OPERANDS = ("count", "COLUMN", "CAPACITY", "STAGES", "EVENTS")
_PREFIX_RUNTIME_OPERANDS = ("count", "AXES", "STAGES", "AXIS", "STAGE")


class PackedProductRefinementSchedules(NamedTuple):
    event_stages: torch.Tensor
    event_axis_ids: torch.Tensor
    event_axis_digit_ordinals: torch.Tensor
    event_radices: torch.Tensor
    document_event_offsets: torch.Tensor


class PackedCausalRootSpans(NamedTuple):
    temporal_precedence_key_values: torch.Tensor
    temporal_precedence_key_offsets: torch.Tensor
    source_root_ordinals: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor


class ProductRefinementIndex(NamedTuple):
    root_spans: PackedCausalRootSpans
    schedules: PackedProductRefinementSchedules
    original_node_positions: torch.Tensor
    node_root_span_positions: torch.Tensor
    node_source_root_ordinals: torch.Tensor
    node_stages: torch.Tensor
    node_morton_ordinals: torch.Tensor
    parent_positions: torch.Tensor
    child_offsets: torch.Tensor
    child_positions: torch.Tensor
    edge_digit_values: torch.Tensor
    edge_digit_offsets: torch.Tensor
    coefficient_row_positions: torch.Tensor
    coefficient_node_positions: torch.Tensor
    node_coefficient_offsets: torch.Tensor


class _OccupiedStageRuns(NamedTuple):
    representative_coefficient_positions: torch.Tensor
    candidate_order: torch.Tensor
    node_positions_by_ordered_candidate: torch.Tensor


def concatenate_offsets(relations: tuple[torch.Tensor, ...]) -> torch.Tensor:
    total = relations[0].new_zeros(())
    parts = [relations[0].new_zeros(1)]
    for offsets in relations:
        parts.append(offsets[1:] + total)
        total = total + offsets[-1]
    return torch.cat(parts)


def leading_bases(sizes: tuple[int, ...]) -> tuple[int, ...]:
    bases, total = [], 0
    for size in sizes:
        bases.append(total)
        total += size
    return tuple(bases)


def _stable_lexicographic_order(columns: tuple[torch.Tensor, ...], order: torch.Tensor) -> torch.Tensor:
    for column in reversed(columns):
        order = order.index_select(0, torch.argsort(column.index_select(0, order), stable=True))
    return order


def _row_extents(extents: torch.Tensor, row_count: int) -> torch.Tensor:
    match extents.ndim:
        case 1: return extents[None].expand(row_count, -1)
        case 2: return extents
        case unsupported: raise ValueError(f"mixed-radix extents have unsupported rank {unsupported}")


if _with_triton:
    @triton.jit
    def _refinement_subtree_maximum_kernel(
        parents, child_offsets, pending_children, maximum, count,
        PARENT_STRIDE: tl.constexpr, OFFSET_STRIDE: tl.constexpr, VALUE_STRIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        node = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        first_child = tl.load(child_offsets + node * OFFSET_STRIDE, node < count, other=0)
        last_child = tl.load(child_offsets + (node + 1) * OFFSET_STRIDE, node < count, other=1)
        active = (node < count) & (first_child == last_child)
        while tl.sum(active.to(tl.int32), 0) > 0:
            parent = tl.load(parents + node * PARENT_STRIDE, active, other=-1)
            contribute = active & (parent >= 0)
            value = tl.load(maximum + node * VALUE_STRIDE, contribute, other=0, cache_modifier=".cg")
            tl.atomic_max(maximum + parent * VALUE_STRIDE, value, contribute, sem="relaxed", scope="gpu")
            remaining = tl.atomic_add(pending_children + parent, -1, contribute, sem="acq_rel", scope="gpu")
            active = contribute & (remaining == 1)
            node = parent

    @triton.jit(do_not_specialize=_DIGIT_RUNTIME_OPERANDS, do_not_specialize_on_alignment=_DIGIT_RUNTIME_OPERANDS)
    def _packed_stage_digit_kernel(
        coefficients, documents, coordinates, coordinate_offsets, coefficient_stages,
        axes, radices, divisors, event_ordinals, events, event_counts, output_offsets,
        output, count, COLUMN, CAPACITY, STAGES, EVENTS,
        STRIDES: tl.constexpr, PACKED: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = row < count
        coefficient = tl.load(coefficients + row, live, other=0)
        document = tl.load(documents + coefficient, live, other=0)
        stage = tl.load(coefficient_stages + coefficient * STRIDES[2], live, other=0)
        coordinate_offset = tl.load(coordinate_offsets + coefficient * STRIDES[1], live, other=0)
        event_count = tl.load(event_counts + document, live, other=0)
        destination = tl.load(output_offsets + row, live, other=0) if PACKED else row
        begin, end = (0, CAPACITY) if PACKED else (COLUMN, COLUMN + 1)
        for column in range(begin, end):
            present = live & (column < event_count)
            event = tl.load(events + document * CAPACITY + column, present, other=0)
            axis = tl.load(axes + event * STRIDES[3], present, other=0)
            radix = tl.load(radices + event * STRIDES[4], present, other=1)
            ordinal = tl.load(event_ordinals + event, present, other=0)
            divisor = tl.load(divisors + (document * STAGES + stage) * EVENTS + ordinal, present, other=1)
            coordinate = tl.load(coordinates + (coordinate_offset + axis) * STRIDES[0], present, other=0)
            digit = (coordinate // divisor) % radix
            tl.store(output + (destination + column if PACKED else destination), digit, present if PACKED else live)

    @triton.jit(do_not_specialize=_PREFIX_RUNTIME_OPERANDS, do_not_specialize_on_alignment=_PREFIX_RUNTIME_OPERANDS)
    def _coordinate_prefix_column_kernel(
        candidates, documents, coordinates, offsets, stages, axis_counts, extents,
        output, count, AXES, STAGES, AXIS, STAGE, STRIDES: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = row < count
        coefficient = tl.load(candidates + row, live, other=0)
        document = tl.load(documents + coefficient, live, other=0)
        present = live & (AXIS < tl.load(axis_counts + document, live, other=0))
        source_stage = tl.load(stages + coefficient * STRIDES[2], present, other=0)
        source_extent = tl.load(extents + (document * STAGES + source_stage) * AXES + AXIS, present, other=1)
        prefix_extent = tl.load(extents + (document * STAGES + STAGE) * AXES + AXIS, present, other=1)
        offset = tl.load(offsets + coefficient * STRIDES[1], present, other=0)
        coordinate = tl.load(coordinates + (offset + AXIS) * STRIDES[0], present, other=0)
        tl.store(output + row, (coordinate // (source_extent // prefix_extent)) % prefix_extent, live)

    @triton.jit(do_not_specialize=["row_count"], do_not_specialize_on_alignment=["row_count"])
    def _select_ragged_rows_kernel(
        values, offsets, rows, output_offsets, output, row_count,
        STRIDES: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = row < row_count
        begin = tl.load(output_offsets + row, live, other=0)
        end = tl.load(output_offsets + row + 1, live, other=0)
        source = tl.load(rows + row * STRIDES[2], live, other=0)
        source_begin = tl.load(offsets + source * STRIDES[1], live, other=0)
        counts = end - begin
        for column in range(tl.max(counts, axis=0)):
            present = live & (column < counts)
            tl.store(output + begin + column, tl.load(values + (source_begin + column) * STRIDES[0], present, other=0), present)

    @triton.jit(do_not_specialize=["count"], do_not_specialize_on_alignment=["count"])
    def _child_edge_rows_kernel(
        parents, child_offsets, children, requested_children, edge_rows, count,
        STRIDES: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        live = row < count
        child = tl.load(requested_children + row * STRIDES[3], live, other=0)
        parent = tl.load(parents + child * STRIDES[0], live, other=0)
        low = tl.load(child_offsets + parent * STRIDES[1], live, other=0)
        high = tl.load(child_offsets + (parent + 1) * STRIDES[1], live, other=0)
        searching = live & (low < high)
        while tl.sum(searching.to(tl.int32), 0) > 0:
            middle = (low + high) // 2
            before = tl.load(children + middle * STRIDES[2], searching, other=0) < child
            low = tl.where(searching & before, middle + 1, low)
            high = tl.where(searching & ~before, middle, high)
            searching = live & (low < high)
        tl.store(edge_rows + row, low, live)

    @triton.jit(do_not_specialize=["count"], do_not_specialize_on_alignment=["count"])
    def _requested_ancestor_nodes_kernel(
        parents, seeds, offsets, output, count,
        STRIDES: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        live = row < count
        begin = tl.load(offsets + row, live, other=0)
        end = tl.load(offsets + row + 1, live, other=0)
        length = end - begin
        node = tl.load(seeds + row * STRIDES[1], live, other=-1)
        for distance in range(tl.max(length, axis=0)):
            active = live & (distance < length)
            tl.store(output + begin + distance, node, active)
            node = tl.load(parents + node * STRIDES[0], active & (node >= 0) & (distance + 1 < length), other=-1)

    @triton.jit(do_not_specialize=["position_count", "run_span"])
    def _ragged_lexicographic_merge_step_kernel(
        source_arrivals, source_ties, source_positions, document_ids, document_offsets,
        destination_arrivals, destination_ties, destination_positions,
        position_count, run_span, BLOCK: tl.constexpr,
    ):
        positions = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = positions < position_count
        document = tl.load(document_ids + positions, mask=live, other=0)
        doc_begin = tl.load(document_offsets + document, mask=live, other=0)
        doc_end = tl.load(document_offsets + document + 1, mask=live, other=0)
        local = positions - doc_begin
        pair_begin = doc_begin + (local // run_span) * run_span
        middle = tl.minimum(pair_begin + run_span // 2, doc_end)
        pair_end = tl.minimum(pair_begin + run_span, doc_end)
        is_left = positions < middle
        own_begin = tl.where(is_left, pair_begin, middle)
        other_begin = tl.where(is_left, middle, pair_begin)
        other_end = tl.where(is_left, pair_end, middle)
        arrival = tl.load(source_arrivals + positions, mask=live, other=0.0)
        tie = tl.load(source_ties + positions, mask=live, other=0)
        payload = tl.load(source_positions + positions, mask=live, other=0)
        low, high = other_begin, other_end
        searching = live & (low < high)
        while tl.sum(searching.to(tl.int32), axis=0) > 0:
            probe = (low + high) // 2
            other_arr = tl.load(source_arrivals + probe, mask=searching, other=0.0)
            other_tie = tl.load(source_ties + probe, mask=searching, other=0)
            precedes = (other_arr < arrival) | ((other_arr == arrival) & ((other_tie < tie) | ((other_tie == tie) & ~is_left)))
            low = tl.where(searching & precedes, probe + 1, low)
            high = tl.where(searching & ~precedes, probe, high)
            searching = live & (low < high)
        dst = pair_begin + (positions - own_begin) + (low - other_begin)
        tl.store(destination_arrivals + dst, arrival, mask=live)
        tl.store(destination_ties + dst, tie, mask=live)
        tl.store(destination_positions + dst, payload, mask=live)

    @triton.jit
    def _dyadic_product_morton_ranks_kernel(
        coordinates, axis_extents, ranks, row_count,
        coordinate_row_stride: tl.constexpr, coordinate_axis_stride: tl.constexpr,
        extent_row_stride: tl.constexpr, extent_axis_stride: tl.constexpr,
        ROW_EXTENTS: tl.constexpr, AXIS_COUNT: tl.constexpr, AXIS_BLOCK: tl.constexpr, BLOCK: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live_rows = rows < row_count
        axes = tl.arange(0, AXIS_BLOCK)
        live_axes = axes < AXIS_COUNT
        coords = tl.load(coordinates + rows[:, None] * coordinate_row_stride + axes[None, :] * coordinate_axis_stride,
                         mask=live_rows[:, None] & live_axes[None, :], other=0).to(tl.int64)
        ext_off = rows[:, None] * extent_row_stride if ROW_EXTENTS else 0
        extents = tl.load(axis_extents + ext_off + axes[None, :] * extent_axis_stride,
                          mask=live_rows[:, None] & live_axes[None, :], other=1).to(tl.int64)
        clz = tl.inline_asm_elementwise("clz.b64 $0, $1;", constraints="=r,l",
                                        args=[extents - 1], dtype=tl.int32, is_pure=True, pack=1)
        digit_counts = (64 - clz).to(tl.int64)
        max_digits = tl.max(tl.max(digit_counts, 1), 0)
        prefix_lo = tl.zeros((BLOCK, AXIS_BLOCK), tl.int64)
        compat_axis = extents
        compat_prod = tl.full((BLOCK,), 1, tl.int64)
        for axis in range(AXIS_COUNT):
            compat_prod *= tl.sum(tl.where(axes[None, :] == axis, extents, 0), axis=1)
        morton_ranks = tl.zeros((BLOCK,), tl.int64)
        for digit_ordinal in range(max_digits):
            for axis in range(AXIS_COUNT):
                sel = axes[None, :] == axis
                ext = tl.sum(tl.where(sel, extents, 0), axis=1)
                coord = tl.sum(tl.where(sel, coords, 0), axis=1)
                dc = tl.sum(tl.where(sel, digit_counts, 0), axis=1)
                active = digit_ordinal < dc
                child_ext = 1 << tl.maximum(dc - digit_ordinal - 1, 0)
                digit = (coord // child_ext) & 1
                parent_lo = tl.sum(tl.where(sel, prefix_lo, 0), axis=1)
                child_lo = parent_lo + digit * child_ext
                smaller = tl.maximum(tl.minimum(ext, child_lo) - parent_lo, 0)
                other_prod = compat_prod // tl.sum(tl.where(sel, compat_axis, 0), axis=1)
                morton_ranks += tl.where(active, smaller * other_prod, 0)
                child_axis = tl.maximum(tl.minimum(ext, child_lo + child_ext) - child_lo, 0)
                compat_axis = tl.where(sel & active[:, None], child_axis[:, None], compat_axis)
                prefix_lo = tl.where(sel & active[:, None], child_lo[:, None], prefix_lo)
                compat_prod = tl.where(active, other_prod * child_axis, compat_prod)
        tl.store(ranks + rows, morton_ranks, mask=live_rows)


def refinement_subtree_maximum(values: torch.Tensor, index: ProductRefinementIndex) -> torch.Tensor:
    """Inclusive descendant maximum over the present forest, one visit per edge."""
    maximum = values.to(torch.int32) if values.dtype == torch.bool else values.clone()
    pending_children = index.child_offsets.diff()
    if values.numel():
        _refinement_subtree_maximum_kernel[(triton.cdiv(values.numel(), 256),)](
            index.parent_positions, index.child_offsets, pending_children, maximum, values.numel(),
            PARENT_STRIDE=index.parent_positions.stride(0), OFFSET_STRIDE=index.child_offsets.stride(0),
            VALUE_STRIDE=maximum.stride(0), BLOCK=256,
        )
    return maximum.to(values.dtype)


def mixed_radix_coordinates(ordinals: torch.Tensor, extents: torch.Tensor) -> torch.Tensor:
    """Row-batched mixed-radix ordinal decomposition in C-order."""
    row_extents = _row_extents(extents, ordinals.shape[0])
    remaining, cols = ordinals, []
    for axis in reversed(range(row_extents.shape[1])):
        ext = row_extents[:, axis]
        cols.append(torch.remainder(remaining, ext))
        remaining = torch.div(remaining, ext, rounding_mode="floor")
    return torch.stack(tuple(reversed(cols)), dim=1) if cols else ordinals.new_empty((ordinals.shape[0], 0))


def mixed_radix_ordinals(coordinates: torch.Tensor, extents: torch.Tensor) -> torch.Tensor:
    """Row-batched mixed-radix coordinate composition in C-order."""
    row_extents = _row_extents(extents, coordinates.shape[0])
    ordinals = coordinates.new_zeros(coordinates.shape[0])
    for axis in range(row_extents.shape[1]):
        ordinals = ordinals * row_extents[:, axis] + coordinates[:, axis]
    return ordinals


def lexicographic_relation_order(values: torch.Tensor) -> torch.Tensor:
    """Stable lexicographic row order for a dense finite relation."""
    return _stable_lexicographic_order(values.unbind(1), torch.arange(values.shape[0], dtype=torch.int64, device=values.device))


def _ragged_lexicographic_order(
    arrivals: torch.Tensor,
    ties: torch.Tensor,
    document_ids: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    """Order one ragged relation by ``(arrival, tie)`` inside documents."""
    n = arrivals.shape[0]
    positions = torch.arange(n, dtype=torch.int64, device=arrivals.device)
    if n < 2:
        return positions
    if not _with_triton:
        return _stable_lexicographic_order((document_ids, arrivals, ties), positions)
    sa, st, sp = arrivals.clone(), ties.clone(), positions
    da, dt, dp = torch.empty_like(arrivals), torch.empty_like(ties), torch.empty_like(positions)
    run_span = 2
    while run_span // 2 < n:
        _ragged_lexicographic_merge_step_kernel[(triton.cdiv(n, _RAGGED_ORDER_BLOCK),)](
            sa, st, sp, document_ids, document_offsets, da, dt, dp, n, run_span, BLOCK=_RAGGED_ORDER_BLOCK,
        )
        sa, da, st, dt, sp, dp = da, sa, dt, st, dp, sp
        run_span <<= 1
    return sp


def _packed_schedule_working_shape(axis_counts, declared_stage_counts, schedules) -> tuple[int, int, int, int]:
    event_counts = schedules.document_event_offsets.diff()
    maxima = torch.stack((
        torch.cat((axis_counts, axis_counts.new_zeros(1))).max(),
        torch.cat((declared_stage_counts, declared_stage_counts.new_zeros(1))).max(),
        torch.cat((event_counts, event_counts.new_zeros(1))).max(),
        torch.cat((schedules.event_axis_digit_ordinals, schedules.event_axis_digit_ordinals.new_full((1,), -1))).max() + 1,
    ))
    return tuple(int(v) for v in maxima.to(device="cpu").tolist())


def _packed_schedule_suffix_divisors(
    schedules: PackedProductRefinementSchedules, *,
    document_count: int, maximum_axis_count: int, maximum_stage: int,
    event_capacity: int, digit_ordinal_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = schedules.event_stages.device
    event_documents = packed_owner_ids(schedules.document_event_offsets, row_count=schedules.event_stages.shape[0])
    event_local = torch.arange(schedules.event_stages.shape[0], dtype=torch.int64, device=device) - schedules.document_event_offsets.index_select(0, event_documents)
    divisors = torch.ones((document_count, maximum_stage + 1, event_capacity), dtype=torch.int64, device=device)
    running = torch.ones((document_count, maximum_stage + 1, maximum_axis_count), dtype=torch.int64, device=device)
    stages = torch.arange(maximum_stage + 1, dtype=torch.int64, device=device)
    for digit_ordinal in reversed(range(digit_ordinal_count)):
        events = schedules.event_axis_digit_ordinals.eq(digit_ordinal).nonzero().flatten()
        docs, axes, local = event_documents.index_select(0, events), schedules.event_axis_ids.index_select(0, events), event_local.index_select(0, events)
        suffix = running[docs, :, axes]
        divisors[docs, :, local] = suffix
        running[docs, :, axes] = torch.where(
            stages[None, :] > schedules.event_stages.index_select(0, events)[:, None],
            suffix * schedules.event_radices.index_select(0, events)[:, None], suffix,
        )
    return divisors, event_documents, event_local, running


def _packed_stage_event_relation(
    graph_stage: int, schedules: PackedProductRefinementSchedules, event_documents: torch.Tensor,
    *, document_count: int, event_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    stage_events = schedules.event_stages.eq(graph_stage - 1).nonzero().flatten()
    docs = event_documents.index_select(0, stage_events)
    counts = torch.bincount(docs, minlength=document_count)
    local = torch.arange(stage_events.shape[0], dtype=torch.int64, device=stage_events.device) - exclusive_prefix_offsets(counts).index_select(0, docs)
    positions = torch.full((document_count, event_capacity), -1, dtype=torch.int64, device=stage_events.device)
    positions[docs, local] = stage_events
    return positions, counts


def _launch_stage_digit(
    coeff_pos, coeff_docs, coord_vals, coord_offs, coeff_stages,
    schedules, suffix_divisors, event_local, event_pos, stage_counts,
    output_offsets, output, column: int, packed: bool,
) -> None:
    if output.numel() and coeff_pos.numel():
        _packed_stage_digit_kernel[(triton.cdiv(coeff_pos.numel(), 256),)](
            coeff_pos, coeff_docs, coord_vals, coord_offs, coeff_stages,
            schedules.event_axis_ids, schedules.event_radices, suffix_divisors, event_local,
            event_pos, stage_counts, output_offsets, output, coeff_pos.numel(),
            COLUMN=column, CAPACITY=event_pos.shape[1], STAGES=suffix_divisors.shape[1],
            EVENTS=suffix_divisors.shape[2], PACKED=packed, BLOCK=256,
            STRIDES=(coord_vals.stride(0), coord_offs.stride(0), coeff_stages.stride(0),
                     schedules.event_axis_ids.stride(0), schedules.event_radices.stride(0)),
        )


def _packed_stage_digit(
    coefficient_positions, local_stage_event, coefficient_documents, coordinate_values,
    coordinate_offsets, coefficient_stages, schedules, suffix_divisors,
    event_local_positions, event_positions, stage_event_counts,
) -> torch.Tensor:
    digits = torch.empty_like(coefficient_positions)
    _launch_stage_digit(
        coefficient_positions, coefficient_documents, coordinate_values, coordinate_offsets,
        coefficient_stages, schedules, suffix_divisors, event_local_positions, event_positions,
        stage_event_counts, None, digits, local_stage_event, False,
    )
    return digits


def _packed_stage_edge_digits(
    coefficient_positions, graph_stage, coefficient_documents, coordinate_values,
    coordinate_offsets, coefficient_stages, schedules, suffix_divisors, event_documents,
    event_local_positions, *, document_count: int, event_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    event_pos, stage_counts = _packed_stage_event_relation(
        graph_stage, schedules, event_documents, document_count=document_count, event_capacity=event_capacity,
    )
    counts = stage_counts.index_select(0, coefficient_documents.index_select(0, coefficient_positions))
    if event_capacity == 0:
        return coefficient_positions.new_empty(0), counts
    offsets = exclusive_prefix_offsets(counts)
    values = coefficient_positions.new_empty(int(offsets[-1]))
    _launch_stage_digit(
        coefficient_positions, coefficient_documents, coordinate_values, coordinate_offsets,
        coefficient_stages, schedules, suffix_divisors, event_local_positions, event_pos,
        stage_counts, offsets, values, 0, True,
    )
    return values, counts


def _coordinate_prefix_column(
    coefficient_positions, graph_stage, coefficient_documents, coordinate_values,
    coordinate_offsets, coefficient_stages, axis_counts, prefix_extents, axis: int,
) -> torch.Tensor:
    result = torch.empty_like(coefficient_positions)
    if result.numel():
        _coordinate_prefix_column_kernel[(triton.cdiv(result.numel(), 256),)](
            coefficient_positions, coefficient_documents, coordinate_values,
            coordinate_offsets, coefficient_stages, axis_counts, prefix_extents,
            result, result.numel(), AXES=prefix_extents.shape[2],
            STAGES=prefix_extents.shape[1], AXIS=axis, STAGE=graph_stage, BLOCK=256,
            STRIDES=(coordinate_values.stride(0), coordinate_offsets.stride(0), coefficient_stages.stride(0)),
        )
    return result


def _occupied_coordinate_prefix_runs(
    coefficient_positions, graph_stage, root_positions, coefficient_documents,
    coordinate_values, coordinate_offsets, coefficient_stages, axis_counts, prefix_extents,
) -> _OccupiedStageRuns:
    operands = (coefficient_positions, graph_stage, coefficient_documents, coordinate_values,
                coordinate_offsets, coefficient_stages, axis_counts, prefix_extents)
    active_axes = 0 if graph_stage == 0 else prefix_extents.shape[2]
    order = torch.arange(coefficient_positions.shape[0], dtype=torch.int64, device=coefficient_positions.device)
    for col in reversed(range(active_axes)):
        order = order.index_select(0, torch.argsort(_coordinate_prefix_column(*operands, col).index_select(0, order), stable=True))
    group_pos = root_positions.index_select(0, coefficient_positions)
    order = order.index_select(0, torch.argsort(group_pos.index_select(0, order), stable=True))
    changed = torch.zeros(order.shape[0], dtype=torch.bool, device=order.device)
    changed[:1] = True
    ord_groups = group_pos.index_select(0, order)
    changed[1:].logical_or_(ord_groups[1:].ne(ord_groups[:-1]))
    for col in range(active_axes):
        ord_d = _coordinate_prefix_column(*operands, col).index_select(0, order)
        changed[1:].logical_or_(ord_d[1:].ne(ord_d[:-1]))
    starts = changed.nonzero().flatten()
    return _OccupiedStageRuns(coefficient_positions.index_select(0, order.index_select(0, starts)), order, changed.to(torch.int64).cumsum(0) - 1)


def _stable_ragged_lexicographic_order(values, offsets, row_ids, order) -> torch.Tensor:
    lengths = offsets.diff().index_select(0, row_ids)
    max_len = int(torch.cat((lengths, lengths.new_zeros(1))).max().to("cpu"))
    for position in reversed(range(max_len)):
        present = lengths > position
        present_rows = present.nonzero().flatten()
        digits = torch.zeros_like(lengths)
        digits.index_copy_(0, present_rows, values.index_select(0, offsets.index_select(0, row_ids.index_select(0, present_rows)) + position))
        order = _stable_lexicographic_order((present.to(torch.int64), digits), order)
    return order


def _ordinals_within_span(root_span_positions: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(root_span_positions.shape[0], dtype=torch.int64, device=root_span_positions.device)
    changed = torch.cat((torch.ones_like(root_span_positions[:1], dtype=torch.bool), root_span_positions[1:].ne(root_span_positions[:-1])))
    return positions - torch.cummax(torch.where(changed, positions, torch.zeros_like(positions)), dim=0).values


def select_ragged_rows(values: torch.Tensor, offsets: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather packed integer edge rows without one index per edge digit."""
    output_offsets = exclusive_prefix_offsets(offsets.diff().index_select(0, rows))
    output = values.new_empty(int(output_offsets[-1]))
    if output.numel():
        _select_ragged_rows_kernel[(triton.cdiv(rows.numel(), 256),)](
            values, offsets, rows, output_offsets, output, rows.numel(),
            STRIDES=(values.stride(0), offsets.stride(0), rows.stride(0)), BLOCK=256,
        )
    return output, output_offsets


def _present_child_relation(parent_positions: torch.Tensor, node_morton_ordinals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    child_positions = _stable_lexicographic_order((parent_positions, node_morton_ordinals), (parent_positions >= 0).nonzero().flatten())
    child_offsets = exclusive_prefix_offsets(torch.bincount(parent_positions.index_select(0, child_positions), minlength=parent_positions.shape[0]))
    return child_offsets, child_positions


def _edge_digits_for_old_children(index: ProductRefinementIndex, old_child_positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    edge_rows = torch.empty_like(old_child_positions)
    operands = (index.parent_positions, index.child_offsets, index.child_positions, old_child_positions)
    if old_child_positions.shape[0]:
        _child_edge_rows_kernel[(triton.cdiv(old_child_positions.shape[0], 256),)](
            *operands, edge_rows, old_child_positions.shape[0],
            STRIDES=tuple(v.stride(0) for v in operands), BLOCK=256,
        )
    return select_ragged_rows(index.edge_digit_values, index.edge_digit_offsets, edge_rows)


def _causal_product_order(root_spans, node_roots, node_root_ords, node_stages, node_morton, leading_coords) -> torch.Tensor:
    order = _stable_lexicographic_order(
        (node_stages, node_root_ords, node_morton, node_roots),
        torch.arange(node_stages.shape[0], dtype=torch.int64, device=node_stages.device),
    )
    order = _stable_ragged_lexicographic_order(root_spans.temporal_precedence_key_values, root_spans.temporal_precedence_key_offsets, node_roots, order)
    return _stable_lexicographic_order(leading_coords.unbind(1), order)


def close_product_refinement_nodes(index: ProductRefinementIndex, node_positions: torch.Tensor) -> torch.Tensor:
    """Close requested nodes through actual CSR parents, including connectors."""
    offsets = exclusive_prefix_offsets(index.node_stages.index_select(0, node_positions) + 1)
    ancestors = torch.empty(int(offsets[-1]), dtype=torch.int64, device=node_positions.device)
    if node_positions.shape[0]:
        _requested_ancestor_nodes_kernel[(triton.cdiv(node_positions.shape[0], 256),)](
            index.parent_positions, node_positions, offsets, ancestors, node_positions.shape[0],
            STRIDES=(index.parent_positions.stride(0), node_positions.stride(0)), BLOCK=256,
        )
    closed = torch.unique(ancestors, sorted=True)
    return closed[closed >= 0]


def reindex_product_refinement(index: ProductRefinementIndex, causal_node_positions: torch.Tensor) -> ProductRefinementIndex:
    """Apply a causal-order-preserving ancestor-closed node restriction."""
    old_parents = index.parent_positions.index_select(0, causal_node_positions)
    parent_positions = torch.where(old_parents >= 0, torch.searchsorted(causal_node_positions, old_parents), old_parents)
    node_morton = index.node_morton_ordinals.index_select(0, causal_node_positions)
    child_offsets, child_positions = _present_child_relation(parent_positions, node_morton)
    edge_values, edge_offsets = _edge_digits_for_old_children(index, causal_node_positions.index_select(0, child_positions))
    coeff_rows, node_coeff_offsets = select_ragged_rows(index.coefficient_row_positions, index.node_coefficient_offsets, causal_node_positions)
    return index._replace(
        original_node_positions=index.original_node_positions.index_select(0, causal_node_positions),
        node_root_span_positions=index.node_root_span_positions.index_select(0, causal_node_positions),
        node_source_root_ordinals=index.node_source_root_ordinals.index_select(0, causal_node_positions),
        node_stages=index.node_stages.index_select(0, causal_node_positions),
        node_morton_ordinals=node_morton, parent_positions=parent_positions,
        child_offsets=child_offsets, child_positions=child_positions,
        edge_digit_values=edge_values, edge_digit_offsets=edge_offsets,
        coefficient_row_positions=coeff_rows,
        coefficient_node_positions=torch.repeat_interleave(node_coeff_offsets.diff()),
        node_coefficient_offsets=node_coeff_offsets,
    )


def pack_product_refinement_indices(
    indices: tuple[ProductRefinementIndex, ...], *,
    original_node_namespace_sizes: tuple[int, ...],
    original_coefficient_namespace_sizes: tuple[int, ...],
) -> ProductRefinementIndex:
    """Concatenate local document indices and translate every position relation."""
    root_bases = leading_bases(tuple(i.root_spans.source_root_ordinals.shape[0] for i in indices))
    doc_bases = leading_bases(tuple(i.root_spans.document_offsets.shape[0] - 1 for i in indices))
    node_bases = leading_bases(tuple(i.node_stages.shape[0] for i in indices))
    orig_node_bases = leading_bases(original_node_namespace_sizes)
    coeff_bases = leading_bases(original_coefficient_namespace_sizes)
    root_spans = PackedCausalRootSpans(
        torch.cat(tuple(i.root_spans.temporal_precedence_key_values for i in indices)),
        concatenate_offsets(tuple(i.root_spans.temporal_precedence_key_offsets for i in indices)),
        torch.cat(tuple(i.root_spans.source_root_ordinals for i in indices)),
        torch.cat(tuple(i.root_spans.document_ids + b for i, b in zip(indices, doc_bases))),
        concatenate_offsets(tuple(i.root_spans.document_offsets for i in indices)),
    )
    schedules = PackedProductRefinementSchedules(
        torch.cat(tuple(i.schedules.event_stages for i in indices)),
        torch.cat(tuple(i.schedules.event_axis_ids for i in indices)),
        torch.cat(tuple(i.schedules.event_axis_digit_ordinals for i in indices)),
        torch.cat(tuple(i.schedules.event_radices for i in indices)),
        concatenate_offsets(tuple(i.schedules.document_event_offsets for i in indices)),
    )
    return ProductRefinementIndex(
        root_spans=root_spans, schedules=schedules,
        original_node_positions=torch.cat(tuple(i.original_node_positions + b for i, b in zip(indices, orig_node_bases, strict=True))),
        node_root_span_positions=torch.cat(tuple(i.node_root_span_positions + b for i, b in zip(indices, root_bases))),
        node_source_root_ordinals=torch.cat(tuple(i.node_source_root_ordinals for i in indices)),
        node_stages=torch.cat(tuple(i.node_stages for i in indices)),
        node_morton_ordinals=torch.cat(tuple(i.node_morton_ordinals for i in indices)),
        parent_positions=torch.cat(tuple(torch.where(i.parent_positions >= 0, i.parent_positions + b, i.parent_positions) for i, b in zip(indices, node_bases))),
        child_offsets=concatenate_offsets(tuple(i.child_offsets for i in indices)),
        child_positions=torch.cat(tuple(i.child_positions + b for i, b in zip(indices, node_bases))),
        edge_digit_values=torch.cat(tuple(i.edge_digit_values for i in indices)),
        edge_digit_offsets=concatenate_offsets(tuple(i.edge_digit_offsets for i in indices)),
        coefficient_row_positions=torch.cat(tuple(i.coefficient_row_positions + b for i, b in zip(indices, coeff_bases))),
        coefficient_node_positions=torch.cat(tuple(i.coefficient_node_positions + b for i, b in zip(indices, node_bases))),
        node_coefficient_offsets=concatenate_offsets(tuple(i.node_coefficient_offsets for i in indices)),
    )


def refinement_schedule_event_rows(schedule: ProductRefinementSchedule) -> torch.Tensor:
    """Materialize the literal five-column stage/event metadata relation."""
    stage_ids = packed_owner_ids(schedule.stage_event_offsets)
    ordinals = torch.arange(schedule.stage_event_axis_ids.shape[0], dtype=torch.int64, device=stage_ids.device) - schedule.stage_event_offsets.index_select(0, stage_ids)
    return torch.stack((stage_ids, ordinals, schedule.stage_event_axis_ids, schedule.stage_event_axis_digit_ordinals, schedule.stage_event_radices), dim=1)


def dyadic_product_morton_ranks(coordinates: torch.Tensor, axis_extents: torch.Tensor) -> torch.Tensor:
    """Rank rows in row-varying rectangular dyadic product schedules."""
    values = torch.as_tensor(coordinates, dtype=torch.int64)
    extents = torch.as_tensor(axis_extents, dtype=torch.int64, device=values.device)
    if values.ndim != 2 or values.shape[1] == 0:
        raise TypeError("dyadic product coordinates must have shape [N, R>0]")
    match extents.ndim:
        case 1 if extents.shape == (values.shape[1],): row_ext, ext_rs = False, 0
        case 2 if extents.shape == values.shape: row_ext, ext_rs = True, extents.stride(0)
        case _: raise TypeError("dyadic product extents must have shape [R] or [N, R]")
    ranks = values.new_empty(values.shape[0])
    if values.shape[0] == 0:
        return ranks
    block = 128
    _dyadic_product_morton_ranks_kernel[(triton.cdiv(values.shape[0], block),)](
        values, extents, ranks, values.shape[0],
        coordinate_row_stride=values.stride(0), coordinate_axis_stride=values.stride(1),
        extent_row_stride=ext_rs, extent_axis_stride=extents.stride(-1),
        ROW_EXTENTS=row_ext, AXIS_COUNT=values.shape[1],
        AXIS_BLOCK=triton.next_power_of_2(values.shape[1]), BLOCK=block, num_warps=4,
    )
    return ranks


def construct_product_refinement_index(
    coefficient_root_span_positions, root_spans, refinement_coordinate_values,
    refinement_coordinate_offsets, coefficient_stages, schedules,
    axis_counts, declared_stage_counts, coefficient_addresses,
) -> ProductRefinementIndex:
    """Construct one packed occupied prefix forest for ragged documents."""
    coord_vals = torch.as_tensor(refinement_coordinate_values, dtype=torch.int64)
    dev = coord_vals.device
    as_i64 = lambda x: torch.as_tensor(x, dtype=torch.int64, device=dev)
    coord_offs, root_pos, stages = as_i64(refinement_coordinate_offsets), as_i64(coefficient_root_span_positions), as_i64(coefficient_stages)
    packed_roots = PackedCausalRootSpans(*(as_i64(v) for v in root_spans))
    packed_sched = PackedProductRefinementSchedules(*(as_i64(v) for v in schedules))
    doc_count = packed_roots.document_offsets.shape[0] - 1
    packed_axes, packed_stages = as_i64(axis_counts), as_i64(declared_stage_counts)
    max_axes, max_stage, event_cap, digit_ord_count = _packed_schedule_working_shape(packed_axes, packed_stages, packed_sched)
    coeff_docs = packed_roots.document_ids.index_select(0, root_pos)
    suffix_div, event_docs, event_local, prefix_ext = _packed_schedule_suffix_divisors(
        packed_sched, document_count=doc_count, maximum_axis_count=max_axes,
        maximum_stage=max_stage, event_capacity=event_cap, digit_ordinal_count=digit_ord_count,
    )
    stage_caps = torch.bincount(event_docs * max_stage + packed_sched.event_stages, minlength=doc_count * max_stage).reshape(doc_count, max_stage).amax(0).to("cpu").tolist()

    root_parts, stage_parts, rep_parts, edge_val_parts, edge_cnt_parts, parent_parts, stage_bases = [], [], [], [], [], [], []
    coeff_nodes_old = torch.full_like(root_pos, -1)
    node_count, child_reps = 0, root_pos.new_empty(0)
    for stage in reversed(range(max_stage + 1)):
        coeff_pos = stages.eq(stage).nonzero().flatten()
        candidates = torch.cat((coeff_pos, child_reps))
        occ = _occupied_coordinate_prefix_runs(candidates, stage, root_pos, coeff_docs, coord_vals, coord_offs, stages, packed_axes, prefix_ext)
        reps = occ.representative_coefficient_positions
        cand_nodes = torch.empty_like(candidates)
        cand_nodes.scatter_(0, occ.candidate_order, occ.node_positions_by_ordered_candidate + node_count)
        own = coeff_pos.shape[0]
        coeff_nodes_old.index_copy_(0, coeff_pos, cand_nodes[:own])
        if parent_parts:
            parent_parts[-1].copy_(cand_nodes[own:])
        del candidates, cand_nodes, occ, coeff_pos
        local_roots = root_pos.index_select(0, reps)
        root_parts.append(local_roots)
        stage_parts.append(torch.full_like(local_roots, stage))
        rep_parts.append(reps)
        if stage == 0:
            edge_val_parts.append(reps.new_empty(0))
            edge_cnt_parts.append(torch.zeros_like(reps))
        else:
            ev, ec = _packed_stage_edge_digits(reps, stage, coeff_docs, coord_vals, coord_offs, stages, packed_sched, suffix_div, event_docs, event_local, document_count=doc_count, event_capacity=stage_caps[stage - 1])
            edge_val_parts.append(ev)
            edge_cnt_parts.append(ec)
        parent_parts.append(torch.full_like(local_roots, -1))
        stage_bases.append(node_count)
        child_reps = reps
        node_count += reps.shape[0]

    path_ranks = torch.empty(node_count, dtype=torch.int64, device=dev)
    ord_parts = [None] * len(rep_parts)
    for part in reversed(range(len(rep_parts))):
        stage, reps = max_stage - part, rep_parts[part]
        order = torch.arange(reps.shape[0], device=dev)
        if stage:
            ev_pos, ev_cnt = _packed_stage_event_relation(stage, packed_sched, event_docs, document_count=doc_count, event_capacity=stage_caps[stage - 1])
            for col in reversed(range(stage_caps[stage - 1])):
                digits = _packed_stage_digit(reps, col, coeff_docs, coord_vals, coord_offs, stages, packed_sched, suffix_div, event_local, ev_pos, ev_cnt)
                order = order.index_select(0, torch.argsort(digits.index_select(0, order), stable=True))
                del digits
            parents = path_ranks.index_select(0, parent_parts[part])
        else:
            parents = root_parts[part]
        order = order.index_select(0, torch.argsort(parents.index_select(0, order), stable=True))
        path_ranks.index_copy_(0, order + stage_bases[part], torch.arange(order.shape[0], device=dev))
        ordinals = torch.empty_like(order)
        ordinals.index_copy_(0, order, _ordinals_within_span(root_parts[part].index_select(0, order)))
        ord_parts[part] = ordinals
    del path_ranks, rep_parts, child_reps, reps, parents, order, ordinals

    roots_old, stages_old, ords_old = torch.cat(root_parts), torch.cat(stage_parts), torch.cat(ord_parts)
    edge_vals_old, edge_offs_old = torch.cat(edge_val_parts), exclusive_prefix_offsets(torch.cat(edge_cnt_parts))
    parents_old = torch.cat(parent_parts)
    del root_parts, stage_parts, ord_parts, edge_val_parts, edge_cnt_parts, parent_parts
    src_root_ords_old = packed_roots.source_root_ordinals.index_select(0, roots_old)
    node_order = _causal_product_order(packed_roots, roots_old, src_root_ords_old, stages_old, ords_old, packed_roots.document_ids.index_select(0, roots_old)[:, None])
    old_to_new = torch.empty_like(node_order)
    old_to_new.scatter_(0, node_order, torch.arange(node_order.shape[0], device=dev))
    mapped_parents = torch.where(parents_old >= 0, old_to_new.index_select(0, parents_old.clamp_min(0)), parents_old)
    node_roots, node_src_ords = roots_old.index_select(0, node_order), src_root_ords_old.index_select(0, node_order)
    node_stages, node_morton = stages_old.index_select(0, node_order), ords_old.index_select(0, node_order)
    parent_positions, coeff_nodes = mapped_parents.index_select(0, node_order), old_to_new.index_select(0, coeff_nodes_old)
    del roots_old, src_root_ords_old, stages_old, ords_old, parents_old, mapped_parents, old_to_new, coeff_nodes_old

    coeff_row_pos = torch.argsort(coeff_nodes, stable=True)
    coeff_node_pos = coeff_nodes.index_select(0, coeff_row_pos)
    del coeff_nodes
    node_coeff_cnt = torch.bincount(coeff_node_pos, minlength=node_stages.shape[0])
    node_coeff_offs = exclusive_prefix_offsets(node_coeff_cnt)
    tied_pos = (node_coeff_cnt.index_select(0, coeff_node_pos) > 1).nonzero().flatten()
    tied_rows = coeff_row_pos.index_select(0, tied_pos)
    tied_order = lexicographic_relation_order(coefficient_addresses.index_select(0, tied_rows))
    tied_order = tied_order.index_select(0, torch.argsort(coeff_node_pos.index_select(0, tied_pos).index_select(0, tied_order), stable=True))
    coeff_row_pos.index_copy_(0, tied_pos, tied_rows.index_select(0, tied_order))
    del tied_pos, tied_rows, tied_order, node_coeff_cnt

    child_offsets, child_positions = _present_child_relation(parent_positions, node_morton)
    edge_values, edge_offsets = select_ragged_rows(edge_vals_old, edge_offs_old, node_order.index_select(0, child_positions))
    return ProductRefinementIndex(
        root_spans=packed_roots, schedules=packed_sched,
        original_node_positions=torch.arange(node_stages.shape[0], dtype=torch.int64, device=dev),
        node_root_span_positions=node_roots, node_source_root_ordinals=node_src_ords,
        node_stages=node_stages, node_morton_ordinals=node_morton, parent_positions=parent_positions,
        child_offsets=child_offsets, child_positions=child_positions,
        edge_digit_values=edge_values, edge_digit_offsets=edge_offsets,
        coefficient_row_positions=coeff_row_pos, coefficient_node_positions=coeff_node_pos,
        node_coefficient_offsets=node_coeff_offs,
    )


__all__ = [
    "PackedCausalRootSpans", "PackedProductRefinementSchedules", "ProductRefinementIndex",
    "ProductRefinementSchedule", "close_product_refinement_nodes", "concatenate_offsets",
    "construct_product_refinement_index", "dyadic_product_morton_ranks", "dyadic_product_schedule",
    "leading_bases", "lexicographic_relation_order", "mixed_radix_coordinates", "mixed_radix_ordinals",
    "pack_product_refinement_indices", "refinement_schedule_event_rows", "refinement_subtree_maximum",
    "reindex_product_refinement", "schedule_morton_ranks", "select_ragged_rows",
]
