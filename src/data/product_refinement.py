"""One causal product-refinement reduction over arbitrary finite axes.

The source declares ``R > 0`` refinable axes, ``0 <= T <= R`` temporal axes,
one mixed-radix refinement schedule, and a table of causal root spans.  Every
span has a ragged temporal precedence key and a stable source root ordinal.
An empty key is the ordinary empty product used when ``T = 0``; it is not a
sentinel or modality case.

Nodes and coefficient rows are ordered by causal precedence key, refinement
stage, stable root ordinal, and unpacked generalized-Morton prefix.  Equal-key
roots share one stage-major frontier, while every row under an earlier key
precedes every row under a later key.  Paths and edges remain ragged relations:
there is no scalar packed Morton code, fixed arity, dense Cartesian child
product, or machine-word successor mask.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .source_sampling import (
    exclusive_prefix_offsets,
    packed_owner_ids,
)


class ProductRefinementSchedule(NamedTuple):
    """One source-declared sequence of product-axis refinement events."""

    axis_extents: torch.Tensor
    temporal_axis_count: torch.Tensor
    stage_event_axis_ids: torch.Tensor
    stage_event_axis_digit_ordinals: torch.Tensor
    stage_event_radices: torch.Tensor
    stage_event_offsets: torch.Tensor


class PackedProductRefinementSchedules(NamedTuple):
    """Per-document literal schedule events retained beside the graph."""

    event_stages: torch.Tensor
    event_axis_ids: torch.Tensor
    event_axis_digit_ordinals: torch.Tensor
    event_radices: torch.Tensor
    document_event_offsets: torch.Tensor


class PackedCausalRootSpans(NamedTuple):
    """Source-declared root spans in stable identity order.

    Temporal precedence keys are ragged rows.  With no temporal axes, every
    row has length zero and all offsets are zero.  ``source_root_ordinals``
    provide the stable order among roots with equal keys.  ``document_ids``
    and ``document_offsets`` are the sole document-ownership relation for the
    roots and every node derives its document through its root-span position.
    """

    temporal_precedence_key_values: torch.Tensor
    temporal_precedence_key_offsets: torch.Tensor
    source_root_ordinals: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor


class ProductRefinementIndex(NamedTuple):
    """One occupied causal prefix forest and its coefficient-row alignment.

    Root-span positions are dense rows in the source-owned ``root_spans``
    relation.  Every node carries that identity and its source root ordinal
    explicitly.  ``schedules`` retains every document's literal stage, axis,
    axis-local digit, and radix event; a flattened path therefore has no
    authority apart from the schedule that produced it.
    ``original_node_positions`` is minted by complete index construction or
    document packing and remains unchanged by every reindex or induced-graph
    restriction.

    Present children are CSR edges with one packed incoming digit tuple per
    child. A node's path is the transitive parent/edge relation, never a second
    materialized copy of every ancestor digit. Each input coefficient's source
    position and graph node are retained in causal row order.
    ``node_coefficient_offsets`` maps any contiguous node interval directly to
    its contiguous serialized coefficient-row interval; connector nodes
    therefore need not invent coefficient rows. Stable input order is the
    source-declared non-refinable-address order within one graph node.
    """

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




def concatenate_offsets(
    relations: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    total = relations[0].new_zeros(())
    parts = [relations[0].new_zeros(1)]
    for offsets in relations:
        parts.append(offsets[1:] + total)
        total = total + offsets[-1]
    return torch.cat(parts)


def leading_bases(sizes: tuple[int, ...]) -> tuple[int, ...]:
    bases: list[int] = []
    total = 0
    for size in sizes:
        bases.append(total)
        total += size
    return tuple(bases)


def _stable_lexicographic_order(
    columns: tuple[torch.Tensor, ...],
    order: torch.Tensor,
) -> torch.Tensor:
    refined = order
    for column in reversed(columns):
        refined = refined.index_select(
            0,
            torch.argsort(
                column.index_select(0, refined),
                stable=True,
            ),
        )
    return refined


def source_order_values(
    serialized_values: torch.Tensor,
    serialized_source_positions: torch.Tensor,
) -> torch.Tensor:
    """Scatter serialized-order values back to source-authored row order."""

    source_values = torch.empty_like(serialized_values)
    source_values.index_copy_(
        0,
        serialized_source_positions,
        serialized_values,
    )
    return source_values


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
    # A lane continues only when it completes a parent's last child. There
    # is no polling: all other lanes retire, and each edge is processed once.
    while tl.sum(active.to(tl.int32), 0) > 0:
        parent = tl.load(parents + node * PARENT_STRIDE, active, other=-1)
        contribute = active & (parent >= 0)
        value = tl.load(maximum + node * VALUE_STRIDE, contribute, other=0, cache_modifier=".cg")
        tl.atomic_max(maximum + parent * VALUE_STRIDE, value, contribute, sem="relaxed", scope="gpu")
        # Publish the maximum before completing this child. The last child's
        # acquire observes contributions from the other SMs before continuing.
        remaining = tl.atomic_add(pending_children + parent, -1, contribute, sem="acq_rel", scope="gpu")
        active = contribute & (remaining == 1)
        node = parent


def refinement_subtree_maximum(
    values: torch.Tensor,
    index: ProductRefinementIndex,
) -> torch.Tensor:
    """Inclusive descendant maximum over the present forest, one visit per edge.

    Float fields and Boolean ancestor closure share this reduction. Boolean
    fields use integer atomics internally and return their original dtype.
    CSR child counts provide completion state; depth and arity need no host
    reads, stage scans, fixed dimensionality, or synchronization loop.
    """

    maximum = values.to(torch.int32) if values.dtype == torch.bool else values.clone()
    pending_children = index.child_offsets.diff()
    if values.numel():
        _refinement_subtree_maximum_kernel[(triton.cdiv(values.numel(), 256),)](
            index.parent_positions, index.child_offsets, pending_children, maximum, values.numel(),
            PARENT_STRIDE=index.parent_positions.stride(0),
            OFFSET_STRIDE=index.child_offsets.stride(0),
            VALUE_STRIDE=maximum.stride(0), BLOCK=256,
        )
    return maximum.to(values.dtype)


def bounded_maximum_stage(node_stages: torch.Tensor) -> int:
    """The empty-safe maximum stage of one node relation."""

    return int(
        torch.cat((node_stages, node_stages.new_zeros(1))).max().to("cpu")
    )


def mixed_radix_coordinates(
    ordinals: torch.Tensor,
    extents: torch.Tensor,
) -> torch.Tensor:
    """THE row-batched mixed-radix ordinal decomposition in C-order."""

    match extents.ndim:
        case 1:
            row_extents = extents[None].expand(ordinals.shape[0], -1)
        case 2:
            row_extents = extents
        case unsupported:
            raise ValueError(
                f"mixed-radix extents have unsupported rank {unsupported}"
            )
    remaining = ordinals
    coordinate_columns: list[torch.Tensor] = []
    for axis in reversed(range(row_extents.shape[1])):
        extent = row_extents[:, axis]
        coordinate_columns.append(torch.remainder(remaining, extent))
        remaining = torch.div(remaining, extent, rounding_mode="floor")
    match coordinate_columns:
        case []:
            return ordinals.new_empty((ordinals.shape[0], 0))
        case _:
            return torch.stack(tuple(reversed(coordinate_columns)), dim=1)


def mixed_radix_ordinals(
    coordinates: torch.Tensor,
    extents: torch.Tensor,
) -> torch.Tensor:
    """THE row-batched mixed-radix coordinate composition in C-order."""

    match extents.ndim:
        case 1:
            row_extents = extents[None].expand(coordinates.shape[0], -1)
        case 2:
            row_extents = extents
        case unsupported:
            raise ValueError(
                f"mixed-radix extents have unsupported rank {unsupported}"
            )
    ordinals = coordinates.new_zeros(coordinates.shape[0])
    for axis in range(row_extents.shape[1]):
        ordinals = ordinals * row_extents[:, axis] + coordinates[:, axis]
    return ordinals


def lexicographic_relation_order(values: torch.Tensor) -> torch.Tensor:
    """Return stable lexicographic row order for a dense finite relation."""

    return _stable_lexicographic_order(
        values.unbind(1),
        torch.arange(
            values.shape[0],
            dtype=torch.int64,
            device=values.device,
        ),
    )


def _packed_schedule_working_shape(
    axis_counts: torch.Tensor,
    declared_stage_counts: torch.Tensor,
    schedules: PackedProductRefinementSchedules,
) -> tuple[int, int, int, int]:
    """Transfer the complete compact schedule high-water relation once."""

    event_counts = schedules.document_event_offsets.diff()
    digit_ordinals = schedules.event_axis_digit_ordinals
    maxima = torch.stack(
        (
            torch.cat((axis_counts, axis_counts.new_zeros(1))).max(),
            torch.cat(
                (declared_stage_counts, declared_stage_counts.new_zeros(1))
            ).max(),
            torch.cat((event_counts, event_counts.new_zeros(1))).max(),
            torch.cat(
                (digit_ordinals, digit_ordinals.new_full((1,), -1))
            ).max()
            + 1,
        )
    )
    return tuple(int(value) for value in maxima.to(device="cpu").tolist())


def _packed_schedule_suffix_divisors(
    schedules: PackedProductRefinementSchedules,
    *,
    document_count: int,
    maximum_axis_count: int,
    maximum_stage: int,
    event_capacity: int,
    digit_ordinal_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Factor every document's event digits in one compact packed program."""

    device = schedules.event_stages.device
    event_documents = packed_owner_ids(schedules.document_event_offsets, row_count=schedules.event_stages.shape[0])
    event_positions = torch.arange(
        schedules.event_stages.shape[0],
        dtype=torch.int64,
        device=device,
    )
    event_local_positions = event_positions - (
        schedules.document_event_offsets.index_select(0, event_documents)
    )
    divisors = torch.ones(
        (document_count, maximum_stage + 1, event_capacity),
        dtype=torch.int64,
        device=device,
    )
    running = torch.ones(
        (document_count, maximum_stage + 1, maximum_axis_count),
        dtype=torch.int64,
        device=device,
    )
    stages = torch.arange(
        maximum_stage + 1,
        dtype=torch.int64,
        device=device,
    )
    for digit_ordinal in reversed(range(digit_ordinal_count)):
        events = torch.nonzero(
            schedules.event_axis_digit_ordinals.eq(digit_ordinal)
        ).flatten()
        documents = event_documents.index_select(0, events)
        axes = schedules.event_axis_ids.index_select(0, events)
        local_events = event_local_positions.index_select(0, events)
        suffix = running[documents, :, axes]
        divisors[documents, :, local_events] = suffix
        running[documents, :, axes] = torch.where(
            stages[None, :]
            > schedules.event_stages.index_select(0, events)[:, None],
            suffix
            * schedules.event_radices.index_select(0, events)[:, None],
            suffix,
        )
    return divisors, event_documents, event_local_positions, running


def _packed_stage_event_relation(
    graph_stage: int,
    schedules: PackedProductRefinementSchedules,
    event_documents: torch.Tensor,
    *,
    document_count: int,
    event_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve one schedule stage to compact document-local event rows."""

    source_stage = graph_stage - 1
    stage_events = torch.nonzero(
        schedules.event_stages.eq(source_stage)
    ).flatten()
    stage_event_documents = event_documents.index_select(0, stage_events)
    stage_event_counts = torch.bincount(
        stage_event_documents,
        minlength=document_count,
    )
    stage_event_offsets = exclusive_prefix_offsets(stage_event_counts)
    stage_event_local_positions = torch.arange(
        stage_events.shape[0],
        dtype=torch.int64,
        device=stage_events.device,
    ) - stage_event_offsets.index_select(0, stage_event_documents)
    event_positions = torch.full(
        (document_count, event_capacity),
        -1,
        dtype=torch.int64,
        device=stage_events.device,
    )
    event_positions[
        stage_event_documents,
        stage_event_local_positions,
    ] = stage_events
    return event_positions, stage_event_counts


_DIGIT_RUNTIME_OPERANDS = ("count", "COLUMN", "CAPACITY", "STAGES", "EVENTS")


@triton.jit(
    do_not_specialize=_DIGIT_RUNTIME_OPERANDS,
    do_not_specialize_on_alignment=_DIGIT_RUNTIME_OPERANDS,
)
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
    if PACKED:
        destination = tl.load(output_offsets + row, live, other=0)
        begin, end = 0, CAPACITY
    else:
        destination = row
        begin, end = COLUMN, COLUMN + 1
    for column in range(begin, end):
        present = live & (column < event_count)
        event = tl.load(events + document * CAPACITY + column, present, other=0)
        axis = tl.load(axes + event * STRIDES[3], present, other=0)
        radix = tl.load(radices + event * STRIDES[4], present, other=1)
        ordinal = tl.load(event_ordinals + event, present, other=0)
        divisor = tl.load(divisors + (document * STAGES + stage) * EVENTS + ordinal, present, other=1)
        coordinate = tl.load(coordinates + (coordinate_offset + axis) * STRIDES[0], present, other=0)
        digit = (coordinate // divisor) % radix
        if PACKED:
            tl.store(output + destination + column, digit, present)
        else:
            tl.store(output + destination, digit, live)


def _packed_stage_digit(
    coefficient_positions: torch.Tensor,
    local_stage_event: int,
    coefficient_documents: torch.Tensor,
    coordinate_values: torch.Tensor,
    coordinate_offsets: torch.Tensor,
    coefficient_stages: torch.Tensor,
    schedules: PackedProductRefinementSchedules,
    suffix_divisors: torch.Tensor,
    event_local_positions: torch.Tensor,
    event_positions: torch.Tensor,
    stage_event_counts: torch.Tensor,
) -> torch.Tensor:
    """Decode one event column without a coefficient-by-event allocation."""

    digits = torch.empty_like(coefficient_positions)
    if digits.numel():
        _packed_stage_digit_kernel[(triton.cdiv(digits.numel(), 256),)](
            coefficient_positions, coefficient_documents, coordinate_values,
            coordinate_offsets, coefficient_stages, schedules.event_axis_ids,
            schedules.event_radices, suffix_divisors, event_local_positions,
            event_positions, stage_event_counts, None, digits, digits.numel(),
            COLUMN=local_stage_event, CAPACITY=event_positions.shape[1],
            STAGES=suffix_divisors.shape[1], EVENTS=suffix_divisors.shape[2],
            STRIDES=(coordinate_values.stride(0), coordinate_offsets.stride(0), coefficient_stages.stride(0),
                     schedules.event_axis_ids.stride(0), schedules.event_radices.stride(0)),
            PACKED=False, BLOCK=256,
        )
    return digits


def _packed_stage_edge_digits(
    coefficient_positions: torch.Tensor,
    graph_stage: int,
    coefficient_documents: torch.Tensor,
    coordinate_values: torch.Tensor,
    coordinate_offsets: torch.Tensor,
    coefficient_stages: torch.Tensor,
    schedules: PackedProductRefinementSchedules,
    suffix_divisors: torch.Tensor,
    event_documents: torch.Tensor,
    event_local_positions: torch.Tensor,
    *,
    document_count: int,
    event_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack the exact incoming digit rows retained by occupied nodes."""

    event_positions, stage_event_counts = _packed_stage_event_relation(
        graph_stage,
        schedules,
        event_documents,
        document_count=document_count,
        event_capacity=event_capacity,
    )
    documents = coefficient_documents.index_select(
        0,
        coefficient_positions,
    )
    counts = stage_event_counts.index_select(0, documents)
    del documents
    match event_capacity:
        case 0:
            return coefficient_positions.new_empty(0), counts
        case _:
            pass
    offsets = exclusive_prefix_offsets(counts)
    values = coefficient_positions.new_empty(int(offsets[-1]))
    if values.numel():
        _packed_stage_digit_kernel[(triton.cdiv(coefficient_positions.numel(), 256),)](
            coefficient_positions, coefficient_documents, coordinate_values,
            coordinate_offsets, coefficient_stages, schedules.event_axis_ids,
            schedules.event_radices, suffix_divisors, event_local_positions,
            event_positions, stage_event_counts, offsets, values, coefficient_positions.numel(),
            COLUMN=0, CAPACITY=event_capacity, STAGES=suffix_divisors.shape[1],
            EVENTS=suffix_divisors.shape[2], PACKED=True, BLOCK=256,
            STRIDES=(coordinate_values.stride(0), coordinate_offsets.stride(0), coefficient_stages.stride(0),
                     schedules.event_axis_ids.stride(0), schedules.event_radices.stride(0)),
        )
    return values, counts


_PREFIX_RUNTIME_OPERANDS = ("count", "AXES", "STAGES", "AXIS", "STAGE")


@triton.jit(
    do_not_specialize=_PREFIX_RUNTIME_OPERANDS,
    do_not_specialize_on_alignment=_PREFIX_RUNTIME_OPERANDS,
)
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
    source_extent = tl.load(
        extents + (document * STAGES + source_stage) * AXES + AXIS,
        present, other=1,
    )
    prefix_extent = tl.load(
        extents + (document * STAGES + STAGE) * AXES + AXIS,
        present, other=1,
    )
    offset = tl.load(offsets + coefficient * STRIDES[1], present, other=0)
    coordinate = tl.load(coordinates + (offset + AXIS) * STRIDES[0], present, other=0)
    tl.store(output + row, (coordinate // (source_extent // prefix_extent)) % prefix_extent, live)


def _coordinate_prefix_column(
    coefficient_positions: torch.Tensor,
    graph_stage: int,
    coefficient_documents: torch.Tensor,
    coordinate_values: torch.Tensor,
    coordinate_offsets: torch.Tensor,
    coefficient_stages: torch.Tensor,
    axis_counts: torch.Tensor,
    prefix_extents: torch.Tensor,
    axis: int,
) -> torch.Tensor:
    """Decode one declared ancestor coordinate without a wide scratch table."""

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
    coefficient_positions: torch.Tensor,
    graph_stage: int,
    root_positions: torch.Tensor,
    coefficient_documents: torch.Tensor,
    coordinate_values: torch.Tensor,
    coordinate_offsets: torch.Tensor,
    coefficient_stages: torch.Tensor,
    axis_counts: torch.Tensor,
    prefix_extents: torch.Tensor,
) -> _OccupiedStageRuns:
    """Coalesce own rows and distinct child requests by declared prefix.

    Numeric per-axis prefixes establish equality here. The separate shared
    causal order uses actual incoming event digits, never this grouping order.
    """

    operands = (
        coefficient_positions, graph_stage, coefficient_documents,
        coordinate_values, coordinate_offsets, coefficient_stages,
        axis_counts, prefix_extents,
    )
    active_axes = 0 if graph_stage == 0 else prefix_extents.shape[2]
    order = torch.arange(
        coefficient_positions.shape[0],
        dtype=torch.int64,
        device=coefficient_positions.device,
    )
    for column in reversed(range(active_axes)):
        digits = _coordinate_prefix_column(*operands, column)
        order = order.index_select(
            0,
            torch.argsort(
                digits.index_select(0, order),
                stable=True,
            ),
        )
    group_positions = root_positions.index_select(0, coefficient_positions)
    order = order.index_select(
        0,
        torch.argsort(
            group_positions.index_select(0, order),
            stable=True,
        ),
    )
    changed = torch.zeros(
        order.shape[0],
        dtype=torch.bool,
        device=order.device,
    )
    changed[:1] = True
    ordered_groups = group_positions.index_select(0, order)
    changed[1:].logical_or_(ordered_groups[1:].ne(ordered_groups[:-1]))
    for column in range(active_axes):
        ordered_digits = _coordinate_prefix_column(*operands, column).index_select(0, order)
        changed[1:].logical_or_(
            ordered_digits[1:].ne(ordered_digits[:-1])
        )
    starts = torch.nonzero(changed).flatten()
    return _OccupiedStageRuns(
        representative_coefficient_positions=(
            coefficient_positions.index_select(
                0,
                order.index_select(0, starts),
            )
        ),
        candidate_order=order,
        node_positions_by_ordered_candidate=(
            changed.to(torch.int64).cumsum(0) - 1
        ),
    )


def _stable_ragged_lexicographic_order(
    values: torch.Tensor,
    offsets: torch.Tensor,
    row_ids: torch.Tensor,
    order: torch.Tensor,
) -> torch.Tensor:
    """Make one ragged integer key the primary stable ordering operand."""

    lengths = offsets.diff().index_select(0, row_ids)
    maximum_length = int(
        torch.cat((lengths, lengths.new_zeros(1))).max().to("cpu")
    )
    refined = order
    for position in reversed(range(maximum_length)):
        present = lengths > position
        present_rows = torch.nonzero(present).flatten()
        digits = torch.zeros_like(lengths)
        source_positions = (
            offsets.index_select(0, row_ids.index_select(0, present_rows))
            + position
        )
        digits.index_copy_(
            0,
            present_rows,
            values.index_select(0, source_positions),
        )
        refined = refined.index_select(
            0,
            torch.argsort(digits.index_select(0, refined), stable=True),
        )
        refined = refined.index_select(
            0,
            torch.argsort(
                present.index_select(0, refined).to(torch.int64),
                stable=True,
            ),
        )
    return refined


def _ordinals_within_span(root_span_positions: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(
        root_span_positions.shape[0],
        dtype=torch.int64,
        device=root_span_positions.device,
    )
    changed = torch.cat(
        (
            torch.ones_like(root_span_positions[:1], dtype=torch.bool),
            root_span_positions[1:].ne(root_span_positions[:-1]),
        )
    )
    starts = torch.where(changed, positions, torch.zeros_like(positions))
    return positions - torch.cummax(starts, dim=0).values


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
        value = tl.load(values + (source_begin + column) * STRIDES[0], present, other=0)
        tl.store(output + begin + column, value, present)


def select_ragged_rows(
    values: torch.Tensor,
    offsets: torch.Tensor,
    rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather packed integer edge rows without one index per edge digit."""

    output_offsets = exclusive_prefix_offsets(offsets.diff().index_select(0, rows))
    output = values.new_empty(int(output_offsets[-1]))
    if output.numel():
        _select_ragged_rows_kernel[(triton.cdiv(rows.numel(), 256),)](
            values, offsets, rows, output_offsets, output, rows.numel(),
            STRIDES=(values.stride(0), offsets.stride(0), rows.stride(0)), BLOCK=256,
        )
    return output, output_offsets


def _present_child_relation(
    parent_positions: torch.Tensor,
    node_morton_ordinals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    child_positions = torch.nonzero(parent_positions >= 0).flatten()
    child_positions = _stable_lexicographic_order(
        (parent_positions, node_morton_ordinals),
        child_positions,
    )
    child_offsets = exclusive_prefix_offsets(
        torch.bincount(
            parent_positions.index_select(0, child_positions),
            minlength=parent_positions.shape[0],
        )
    )
    return child_offsets, child_positions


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
        candidate = tl.load(children + middle * STRIDES[2], searching, other=0)
        before = candidate < child
        low = tl.where(searching & before, middle + 1, low)
        high = tl.where(searching & ~before, middle, high)
        searching = live & (low < high)
    tl.store(edge_rows + row, low, live)


def _edge_digits_for_old_children(
    index: ProductRefinementIndex,
    old_child_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Siblings retain their causal/Morton order inside the parent's CSR segment.
    # Search that segment, without constructing a complete-node inverse table.
    edge_rows = torch.empty_like(old_child_positions)
    operands = (
        index.parent_positions, index.child_offsets,
        index.child_positions, old_child_positions,
    )
    if old_child_positions.shape[0]:
        _child_edge_rows_kernel[(triton.cdiv(old_child_positions.shape[0], 256),)](
            *operands, edge_rows, old_child_positions.shape[0],
            STRIDES=tuple(value.stride(0) for value in operands), BLOCK=256,
        )
    return select_ragged_rows(index.edge_digit_values, index.edge_digit_offsets, edge_rows)


def _causal_product_order(
    root_spans: PackedCausalRootSpans,
    node_root_span_positions: torch.Tensor,
    node_source_root_ordinals: torch.Tensor,
    node_stages: torch.Tensor,
    node_morton_ordinals: torch.Tensor,
    leading_coordinates: torch.Tensor,
) -> torch.Tensor:
    order = _stable_lexicographic_order(
        (node_stages, node_source_root_ordinals, node_morton_ordinals, node_root_span_positions),
        torch.arange(node_stages.shape[0], dtype=torch.int64, device=node_stages.device),
    )
    order = _stable_ragged_lexicographic_order(
        root_spans.temporal_precedence_key_values,
        root_spans.temporal_precedence_key_offsets,
        node_root_span_positions,
        order,
    )
    return _stable_lexicographic_order(leading_coordinates.unbind(1), order)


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
        node = tl.load(
            parents + node * STRIDES[0],
            active & (node >= 0) & (distance + 1 < length), other=-1,
        )


def close_product_refinement_nodes(
    index: ProductRefinementIndex,
    node_positions: torch.Tensor,
) -> torch.Tensor:
    """Close requested nodes through actual CSR parents, including connectors.

    Source stages bound each path length. Scratch storage follows requested
    paths rather than the complete-node namespace; one device walk emits them
    before causal coalescing. No full-domain mask or inverse map is constructed.
    """

    offsets = exclusive_prefix_offsets(index.node_stages.index_select(0, node_positions) + 1)
    ancestors = torch.empty(
        int(offsets[-1]), dtype=torch.int64, device=node_positions.device,
    )
    if node_positions.shape[0]:
        _requested_ancestor_nodes_kernel[(triton.cdiv(node_positions.shape[0], 256),)](
            index.parent_positions, node_positions, offsets, ancestors, node_positions.shape[0],
            STRIDES=(index.parent_positions.stride(0), node_positions.stride(0)), BLOCK=256,
        )
    closed = torch.unique(ancestors, sorted=True)
    return closed[closed >= 0]


def reindex_product_refinement(
    index: ProductRefinementIndex,
    causal_node_positions: torch.Tensor,
) -> ProductRefinementIndex:
    """Apply a causal-order-preserving ancestor-closed node restriction.

    ``causal_node_positions`` is a subsequence of the existing causal/Morton
    order and retains every selected node's ancestors.  This transformation does
    not sort, insert, or validate nodes: an arbitrary permutation cannot preserve
    the contiguous descendant-frontier interval law.  Stable causal-span tables,
    root ordinals, Morton ordinals, and original coefficient row positions are
    never renumbered.
    """

    old_parents = index.parent_positions.index_select(0, causal_node_positions)
    parent_positions = torch.where(
        old_parents >= 0,
        torch.searchsorted(causal_node_positions, old_parents),
        old_parents,
    )
    node_root_span_positions = index.node_root_span_positions.index_select(
        0,
        causal_node_positions,
    )
    node_source_root_ordinals = index.node_source_root_ordinals.index_select(
        0,
        causal_node_positions,
    )
    node_stages = index.node_stages.index_select(0, causal_node_positions)
    node_morton_ordinals = index.node_morton_ordinals.index_select(
        0,
        causal_node_positions,
    )
    child_offsets, child_positions = _present_child_relation(
        parent_positions,
        node_morton_ordinals,
    )
    old_child_positions = causal_node_positions.index_select(0, child_positions)
    edge_values, edge_offsets = _edge_digits_for_old_children(
        index,
        old_child_positions,
    )
    coefficient_row_positions, node_coefficient_offsets = select_ragged_rows(
        index.coefficient_row_positions,
        index.node_coefficient_offsets,
        causal_node_positions,
    )
    coefficient_node_positions = torch.repeat_interleave(node_coefficient_offsets.diff())
    return ProductRefinementIndex(
        root_spans=index.root_spans,
        schedules=index.schedules,
        original_node_positions=index.original_node_positions.index_select(
            0,
            causal_node_positions,
        ),
        node_root_span_positions=node_root_span_positions,
        node_source_root_ordinals=node_source_root_ordinals,
        node_stages=node_stages,
        node_morton_ordinals=node_morton_ordinals,
        parent_positions=parent_positions,
        child_offsets=child_offsets,
        child_positions=child_positions,
        edge_digit_values=edge_values,
        edge_digit_offsets=edge_offsets,
        coefficient_row_positions=coefficient_row_positions,
        coefficient_node_positions=coefficient_node_positions,
        node_coefficient_offsets=node_coefficient_offsets,
    )


def pack_product_refinement_indices(
    indices: tuple[ProductRefinementIndex, ...],
    *,
    original_node_namespace_sizes: tuple[int, ...],
    original_coefficient_namespace_sizes: tuple[int, ...],
) -> ProductRefinementIndex:
    """Concatenate local document indices and translate every position relation.

    Input order is output document order.  Local structural node positions use
    the packed restricted sizes, while stable ``original_node_positions`` use
    the explicit complete namespace sizes.  This is what permits independently
    restricted coefficient relations to pack without colliding or renumbering
    their source identities. Stable ``coefficient_row_positions`` likewise use
    the explicit complete coefficient namespace sizes rather than the number
    of retained rows. Root, document, local node, original node,
    coefficient-row, and ragged digit relations are translated together.
    """

    root_sizes = tuple(
        index.root_spans.source_root_ordinals.shape[0] for index in indices
    )
    document_sizes = tuple(
        index.root_spans.document_offsets.shape[0] - 1 for index in indices
    )
    node_sizes = tuple(index.node_stages.shape[0] for index in indices)
    root_bases = leading_bases(root_sizes)
    document_bases = leading_bases(document_sizes)
    node_bases = leading_bases(node_sizes)
    original_node_bases = leading_bases(original_node_namespace_sizes)
    coefficient_bases = leading_bases(
        original_coefficient_namespace_sizes
    )
    root_spans = PackedCausalRootSpans(
        temporal_precedence_key_values=torch.cat(
            tuple(
                index.root_spans.temporal_precedence_key_values
                for index in indices
            )
        ),
        temporal_precedence_key_offsets=concatenate_offsets(
            tuple(
                index.root_spans.temporal_precedence_key_offsets
                for index in indices
            )
        ),
        source_root_ordinals=torch.cat(
            tuple(index.root_spans.source_root_ordinals for index in indices)
        ),
        document_ids=torch.cat(
            tuple(
                index.root_spans.document_ids + document_base
                for index, document_base in zip(indices, document_bases)
            )
        ),
        document_offsets=concatenate_offsets(
            tuple(index.root_spans.document_offsets for index in indices)
        ),
    )
    schedules = PackedProductRefinementSchedules(
        event_stages=torch.cat(
            tuple(index.schedules.event_stages for index in indices)
        ),
        event_axis_ids=torch.cat(
            tuple(index.schedules.event_axis_ids for index in indices)
        ),
        event_axis_digit_ordinals=torch.cat(
            tuple(
                index.schedules.event_axis_digit_ordinals for index in indices
            )
        ),
        event_radices=torch.cat(
            tuple(index.schedules.event_radices for index in indices)
        ),
        document_event_offsets=concatenate_offsets(
            tuple(index.schedules.document_event_offsets for index in indices)
        ),
    )
    parent_positions = torch.cat(
        tuple(
            torch.where(
                index.parent_positions >= 0,
                index.parent_positions + node_base,
                index.parent_positions,
            )
            for index, node_base in zip(indices, node_bases)
        )
    )
    return ProductRefinementIndex(
        root_spans=root_spans,
        schedules=schedules,
        original_node_positions=torch.cat(
            tuple(
                index.original_node_positions + original_node_base
                for index, original_node_base in zip(
                    indices,
                    original_node_bases,
                    strict=True,
                )
            )
        ),
        node_root_span_positions=torch.cat(
            tuple(
                index.node_root_span_positions + root_base
                for index, root_base in zip(indices, root_bases)
            )
        ),
        node_source_root_ordinals=torch.cat(
            tuple(index.node_source_root_ordinals for index in indices)
        ),
        node_stages=torch.cat(tuple(index.node_stages for index in indices)),
        node_morton_ordinals=torch.cat(
            tuple(index.node_morton_ordinals for index in indices)
        ),
        parent_positions=parent_positions,
        child_offsets=concatenate_offsets(
            tuple(index.child_offsets for index in indices)
        ),
        child_positions=torch.cat(
            tuple(
                index.child_positions + node_base
                for index, node_base in zip(indices, node_bases)
            )
        ),
        edge_digit_values=torch.cat(
            tuple(index.edge_digit_values for index in indices)
        ),
        edge_digit_offsets=concatenate_offsets(
            tuple(index.edge_digit_offsets for index in indices)
        ),
        coefficient_row_positions=torch.cat(
            tuple(
                index.coefficient_row_positions + coefficient_base
                for index, coefficient_base in zip(indices, coefficient_bases)
            )
        ),
        coefficient_node_positions=torch.cat(
            tuple(
                index.coefficient_node_positions + node_base
                for index, node_base in zip(indices, node_bases)
            )
        ),
        node_coefficient_offsets=concatenate_offsets(
            tuple(index.node_coefficient_offsets for index in indices)
        ),
    )


def dyadic_product_schedule(
    axis_extents: torch.Tensor,
    temporal_axis_count: int | torch.Tensor,
) -> ProductRefinementSchedule:
    """Build synchronized MSB-first dyadic stages for arbitrary ``R``/``T``."""

    extents = torch.as_tensor(axis_extents, dtype=torch.int64)
    temporal_count = torch.as_tensor(
        temporal_axis_count,
        dtype=torch.int64,
        device=extents.device,
    )
    maximum_extent = int(
        torch.cat((extents, extents.new_ones(1))).max().to("cpu")
    )
    stage_count = max(maximum_extent - 1, 0).bit_length()
    remaining = (extents - 1).clamp_min(0)
    widths = torch.zeros_like(extents)
    for _ in range(stage_count):
        widths = widths + remaining.gt(0).to(torch.int64)
        remaining = torch.bitwise_right_shift(remaining, 1)
    stages = torch.arange(
        stage_count,
        dtype=torch.int64,
        device=extents.device,
    )
    axes = torch.arange(
        extents.shape[0],
        dtype=torch.int64,
        device=extents.device,
    )
    active = stages[:, None] < widths[None, :]
    event_axis_ids = axes[None, :].expand(stage_count, -1)[active]
    event_axis_digit_ordinals = stages[:, None].expand(
        -1,
        extents.shape[0],
    )[active]
    event_counts = active.to(torch.int64).sum(1)
    return ProductRefinementSchedule(
        axis_extents=extents,
        temporal_axis_count=temporal_count,
        stage_event_axis_ids=event_axis_ids,
        stage_event_axis_digit_ordinals=event_axis_digit_ordinals,
        stage_event_radices=torch.full_like(event_axis_ids, 2),
        stage_event_offsets=exclusive_prefix_offsets(event_counts),
    )


def refinement_schedule_event_rows(
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Materialize the literal five-column stage/event metadata relation."""

    event_counts = schedule.stage_event_offsets.diff()
    stage_ids = packed_owner_ids(schedule.stage_event_offsets)
    event_ordinals = (
        torch.arange(
            schedule.stage_event_axis_ids.shape[0],
            dtype=torch.int64,
            device=event_counts.device,
        )
        - schedule.stage_event_offsets.index_select(0, stage_ids)
    )
    return torch.stack(
        (
            stage_ids,
            event_ordinals,
            schedule.stage_event_axis_ids,
            schedule.stage_event_axis_digit_ordinals,
            schedule.stage_event_radices,
        ),
        dim=1,
    )


def _schedule_event_suffix_divisors(
    schedule: ProductRefinementSchedule,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve one schedule's event operands without a dense child product."""

    axes = schedule.stage_event_axis_ids.to(device)
    radices = schedule.stage_event_radices.to(device)
    divisors = torch.ones_like(radices)
    running = torch.ones(
        schedule.axis_extents.shape[0],
        dtype=torch.int64,
        device=device,
    )
    for event in reversed(range(axes.shape[0])):
        axis = axes[event : event + 1]
        suffix = running.index_select(0, axis)
        divisors[event : event + 1] = suffix
        running.index_copy_(
            0,
            axis,
            suffix * radices[event : event + 1],
        )
    return axes, radices, divisors


def _schedule_digit_relation(
    coordinates: torch.Tensor,
    axes: torch.Tensor,
    radices: torch.Tensor,
    divisors: torch.Tensor,
) -> torch.Tensor:
    return torch.remainder(
        torch.div(
            coordinates[:, axes],
            divisors[None, :],
            rounding_mode="floor",
        ),
        radices[None, :],
    )


def schedule_morton_ranks(
    coordinates: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Rank rows in one finite rectangular generalized-Morton domain.

    The result is the contiguous position among coordinates inside
    ``schedule.axis_extents``, not a packed representation of a graph path.
    At each literal schedule event, the reduction counts only rectangular
    suffixes compatible with the already-fixed prefix.  It therefore handles
    non-power-of-radix extents without enumerating absent children or the
    complete coordinate product.
    """

    values = torch.as_tensor(coordinates, dtype=torch.int64)
    extents = schedule.axis_extents.to(values.device)
    axes, radices, divisors = _schedule_event_suffix_divisors(
        schedule,
        values.device,
    )
    digits = _schedule_digit_relation(values, axes, radices, divisors)
    prefix_lower_bounds = torch.zeros_like(values)
    compatible_axis_counts = extents[None, :].expand_as(values).clone()
    compatible_product_counts = extents.prod().expand(values.shape[0]).clone()
    ranks = values.new_zeros(values.shape[0])
    event_axes = axes.to(device="cpu").tolist()
    for event, axis in enumerate(event_axes):
        parent_lower = prefix_lower_bounds[:, axis]
        child_extent = divisors[event]
        child_lower = (
            parent_lower + digits[:, event] * child_extent
        )
        smaller_axis_count = (
            torch.minimum(extents[axis], child_lower) - parent_lower
        ).clamp_min(0)
        parent_axis_count = compatible_axis_counts[:, axis]
        other_axis_count = torch.div(
            compatible_product_counts,
            parent_axis_count,
            rounding_mode="floor",
        )
        ranks = ranks + smaller_axis_count * other_axis_count
        child_axis_count = (
            torch.minimum(extents[axis], child_lower + child_extent)
            - child_lower
        ).clamp_min(0)
        compatible_axis_counts[:, axis] = child_axis_count
        compatible_product_counts = other_axis_count * child_axis_count
        prefix_lower_bounds[:, axis] = child_lower
    return ranks


@triton.jit
def _dyadic_product_morton_ranks_kernel(
    coordinates,
    axis_extents,
    ranks,
    row_count,
    coordinate_row_stride: tl.constexpr,
    coordinate_axis_stride: tl.constexpr,
    extent_row_stride: tl.constexpr,
    extent_axis_stride: tl.constexpr,
    ROW_EXTENTS: tl.constexpr,
    AXIS_COUNT: tl.constexpr,
    AXIS_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live_rows = rows < row_count
    axes = tl.arange(0, AXIS_BLOCK)
    live_axes = axes < AXIS_COUNT
    coordinates_by_axis = tl.load(
        coordinates
        + rows[:, None] * coordinate_row_stride
        + axes[None, :] * coordinate_axis_stride,
        mask=live_rows[:, None] & live_axes[None, :],
        other=0,
    ).to(tl.int64)
    if ROW_EXTENTS:
        extent_row_offsets = rows[:, None] * extent_row_stride
    else:
        extent_row_offsets = 0
    extents_by_axis = tl.load(
        axis_extents
        + extent_row_offsets
        + axes[None, :] * extent_axis_stride,
        mask=live_rows[:, None] & live_axes[None, :],
        other=1,
    ).to(tl.int64)

    leading_zeros = tl.inline_asm_elementwise(
        "clz.b64 $0, $1;", constraints="=r,l",
        args=[extents_by_axis - 1], dtype=tl.int32, is_pure=True, pack=1,
    )
    digit_counts = (64 - leading_zeros).to(tl.int64)
    maximum_digit_count = tl.max(tl.max(digit_counts, 1), 0)

    prefix_lower_bounds = tl.zeros((BLOCK, AXIS_BLOCK), tl.int64)
    compatible_axis_counts = extents_by_axis
    compatible_product_counts = tl.full((BLOCK,), 1, tl.int64)
    for axis in range(AXIS_COUNT):
        compatible_product_counts *= tl.sum(
            tl.where(axes[None, :] == axis, extents_by_axis, 0),
            axis=1,
        )
    morton_ranks = tl.zeros((BLOCK,), tl.int64)

    for digit_ordinal in range(maximum_digit_count):
        for axis in range(AXIS_COUNT):
            selected_axis = axes[None, :] == axis
            extent = tl.sum(
                tl.where(selected_axis, extents_by_axis, 0), axis=1
            )
            coordinate = tl.sum(
                tl.where(selected_axis, coordinates_by_axis, 0), axis=1
            )
            digit_count = tl.sum(
                tl.where(selected_axis, digit_counts, 0), axis=1
            )
            active = digit_ordinal < digit_count
            digit_shift = tl.maximum(
                digit_count - digit_ordinal - 1,
                0,
            )
            child_extent = 1 << digit_shift
            digit = (coordinate // child_extent) & 1
            parent_lower = tl.sum(
                tl.where(selected_axis, prefix_lower_bounds, 0), axis=1
            )
            child_lower = parent_lower + digit * child_extent
            smaller_axis_count = tl.maximum(
                tl.minimum(extent, child_lower) - parent_lower,
                0,
            )
            parent_axis_count = tl.sum(
                tl.where(selected_axis, compatible_axis_counts, 0), axis=1
            )
            other_axis_count = compatible_product_counts // parent_axis_count
            morton_ranks += tl.where(
                active,
                smaller_axis_count * other_axis_count,
                0,
            )
            child_axis_count = tl.maximum(
                tl.minimum(extent, child_lower + child_extent) - child_lower,
                0,
            )
            compatible_axis_counts = tl.where(
                selected_axis & active[:, None],
                child_axis_count[:, None],
                compatible_axis_counts,
            )
            prefix_lower_bounds = tl.where(
                selected_axis & active[:, None],
                child_lower[:, None],
                prefix_lower_bounds,
            )
            compatible_product_counts = tl.where(
                active,
                other_axis_count * child_axis_count,
                compatible_product_counts,
            )

    tl.store(ranks + rows, morton_ranks, mask=live_rows)


def dyadic_product_morton_ranks(
    coordinates: torch.Tensor,
    axis_extents: torch.Tensor,
) -> torch.Tensor:
    """Rank rows in row-varying rectangular dyadic product schedules.

    This is the packed execution form of ``schedule_morton_ranks`` for the
    canonical MSB-first schedule authored by ``dyadic_product_schedule``.
    Axes remain arbitrary and extents may be shared ``[R]`` data or a
    row-aligned ``[N, R]`` relation. The kernel evaluates all literal digit
    events in registers, so heterogeneous rectangles do not require grouping,
    host scalar reads, or per-event tensor programs.
    """

    values = torch.as_tensor(coordinates, dtype=torch.int64)
    extents = torch.as_tensor(
        axis_extents,
        dtype=torch.int64,
        device=values.device,
    )
    if values.ndim != 2 or values.shape[1] == 0:
        raise TypeError("dyadic product coordinates must have shape [N, R>0]")
    match extents.ndim:
        case 1 if extents.shape == (values.shape[1],):
            row_extents = False
            extent_row_stride = 0
            extent_axis_stride = extents.stride(0)
        case 2 if extents.shape == values.shape:
            row_extents = True
            extent_row_stride = extents.stride(0)
            extent_axis_stride = extents.stride(1)
        case _:
            raise TypeError(
                "dyadic product extents must have shape [R] or [N, R]"
            )
    ranks = values.new_empty(values.shape[0])
    if values.shape[0] == 0:
        return ranks
    block = 128
    _dyadic_product_morton_ranks_kernel[(triton.cdiv(values.shape[0], block),)](
        values,
        extents,
        ranks,
        values.shape[0],
        coordinate_row_stride=values.stride(0),
        coordinate_axis_stride=values.stride(1),
        extent_row_stride=extent_row_stride,
        extent_axis_stride=extent_axis_stride,
        ROW_EXTENTS=row_extents,
        AXIS_COUNT=values.shape[1],
        AXIS_BLOCK=triton.next_power_of_2(values.shape[1]),
        BLOCK=block,
        num_warps=4,
    )
    return ranks


def plane_morton_order(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return rank-to-plane and plane-to-rank synchronized dyadic orders."""

    schedule = dyadic_product_schedule(torch.tensor([height, width]), 0)
    rows, columns = torch.meshgrid(
        torch.arange(height, dtype=torch.int64, device=device),
        torch.arange(width, dtype=torch.int64, device=device),
        indexing="ij",
    )
    coordinates = torch.stack(
        (rows.reshape(-1), columns.reshape(-1)),
        dim=1,
    )
    inverse = schedule_morton_ranks(coordinates, schedule)
    order = torch.empty_like(inverse)
    order.scatter_(
        0,
        inverse,
        torch.arange(
            inverse.shape[0],
            dtype=torch.int64,
            device=inverse.device,
        ),
    )
    return order, inverse


def construct_product_refinement_index(
    coefficient_root_span_positions: torch.Tensor,
    root_spans: PackedCausalRootSpans,
    refinement_coordinate_values: torch.Tensor,
    refinement_coordinate_offsets: torch.Tensor,
    coefficient_stages: torch.Tensor,
    schedules: PackedProductRefinementSchedules,
    axis_counts: torch.Tensor,
    declared_stage_counts: torch.Tensor,
    coefficient_addresses: torch.Tensor,
) -> ProductRefinementIndex:
    """Construct one packed occupied prefix forest for ragged documents.

    ``coefficient_root_span_positions`` maps input coefficient rows to the
    explicit ``root_spans`` relation.  Lower coordinate digits are ignored for
    a coefficient at an earlier stage.  Duplicate rows may share a graph node;
    their address order breaks ties beneath the declared causal/Morton keys.
    Only rows sharing a node need that address sort; neither source addresses
    nor refinement coordinates are globally copied into a preliminary order.
    Refinement coordinates remain
    row-offset-framed and schedules retain exact document-local event
    namespaces; high-water tensors below are bounded schedule scratch only.
    """

    coordinate_values = torch.as_tensor(
        refinement_coordinate_values,
        dtype=torch.int64,
    )
    coordinate_offsets = torch.as_tensor(
        refinement_coordinate_offsets,
        dtype=torch.int64,
        device=coordinate_values.device,
    )
    root_positions = torch.as_tensor(
        coefficient_root_span_positions,
        dtype=torch.int64,
        device=coordinate_values.device,
    )
    stages = torch.as_tensor(
        coefficient_stages,
        dtype=torch.int64,
        device=coordinate_values.device,
    )
    packed_root_spans = PackedCausalRootSpans(
        *(
            torch.as_tensor(
                value,
                dtype=torch.int64,
                device=coordinate_values.device,
            )
            for value in root_spans
        )
    )
    packed_schedules = PackedProductRefinementSchedules(
        *(
            torch.as_tensor(
                value,
                dtype=torch.int64,
                device=coordinate_values.device,
            )
            for value in schedules
        )
    )
    document_count = packed_root_spans.document_offsets.shape[0] - 1
    packed_axis_counts = torch.as_tensor(
        axis_counts,
        dtype=torch.int64,
        device=coordinate_values.device,
    )
    packed_stage_counts = torch.as_tensor(
        declared_stage_counts,
        dtype=torch.int64,
        device=coordinate_values.device,
    )
    (
        maximum_axis_count,
        maximum_stage,
        event_capacity,
        digit_ordinal_count,
    ) = _packed_schedule_working_shape(
        packed_axis_counts,
        packed_stage_counts,
        packed_schedules,
    )
    coefficient_documents = packed_root_spans.document_ids.index_select(
        0,
        root_positions,
    )
    (
        suffix_divisors,
        event_documents,
        event_local_positions,
        prefix_extents,
    ) = _packed_schedule_suffix_divisors(
        packed_schedules,
        document_count=document_count,
        maximum_axis_count=maximum_axis_count,
        maximum_stage=maximum_stage,
        event_capacity=event_capacity,
        digit_ordinal_count=digit_ordinal_count,
    )
    stage_event_capacities = torch.bincount(
        event_documents * maximum_stage + packed_schedules.event_stages,
        minlength=document_count * maximum_stage,
    ).reshape(document_count, maximum_stage).amax(0).to(device="cpu").tolist()

    node_root_position_parts: list[torch.Tensor] = []
    node_stage_parts: list[torch.Tensor] = []
    node_representative_parts: list[torch.Tensor] = []
    node_edge_value_parts: list[torch.Tensor] = []
    node_edge_count_parts: list[torch.Tensor] = []
    parent_parts: list[torch.Tensor] = []
    coefficient_nodes_old = torch.full_like(root_positions, -1)
    node_count = 0
    child_representatives = root_positions.new_empty(0)
    stage_bases = []

    for stage in reversed(range(maximum_stage + 1)):
        coefficient_positions = torch.nonzero(stages.eq(stage)).flatten()
        candidates = torch.cat((coefficient_positions, child_representatives))
        occupied = _occupied_coordinate_prefix_runs(
            candidates,
            stage,
            root_positions,
            coefficient_documents,
            coordinate_values,
            coordinate_offsets,
            stages,
            packed_axis_counts,
            prefix_extents,
        )
        representatives = occupied.representative_coefficient_positions
        candidate_nodes = torch.empty_like(candidates)
        candidate_nodes.scatter_(
            0, occupied.candidate_order,
            occupied.node_positions_by_ordered_candidate + node_count,
        )
        own_count = coefficient_positions.shape[0]
        coefficient_nodes_old.index_copy_(0, coefficient_positions, candidate_nodes[:own_count])
        if parent_parts:
            parent_parts[-1].copy_(candidate_nodes[own_count:])
        del candidates, candidate_nodes, occupied, coefficient_positions
        count = representatives.shape[0]
        local_root_positions = root_positions.index_select(
            0,
            representatives,
        )
        node_root_position_parts.append(local_root_positions)
        node_stage_parts.append(torch.full_like(local_root_positions, stage))
        node_representative_parts.append(representatives)
        match stage:
            case 0:
                node_edge_value_parts.append(representatives.new_empty(0))
                node_edge_count_parts.append(
                    torch.zeros_like(representatives)
                )
            case _:
                representative_edge_values, representative_digit_counts = (
                    _packed_stage_edge_digits(
                        representatives,
                        stage,
                        coefficient_documents,
                        coordinate_values,
                        coordinate_offsets,
                        stages,
                        packed_schedules,
                        suffix_divisors,
                        event_documents,
                        event_local_positions,
                        document_count=document_count,
                        event_capacity=stage_event_capacities[stage - 1],
                    )
                )
                node_edge_value_parts.append(
                    representative_edge_values
                )
                node_edge_count_parts.append(
                    representative_digit_counts
                )
        parent_parts.append(torch.full_like(local_root_positions, -1))
        stage_bases.append(node_count)
        child_representatives = representatives
        node_count += count

    # Order each occupied frontier once by its parent path and incoming digits.
    # Global ranks retain root grouping; local ordinals are the shared Morton
    # order beneath each root. No fine coefficient is replayed through ancestors.
    path_ranks = torch.empty(node_count, dtype=torch.int64, device=root_positions.device)
    node_ordinal_parts = [None] * len(node_representative_parts)
    for part in reversed(range(len(node_representative_parts))):
        stage = maximum_stage - part
        representatives = node_representative_parts[part]
        order = torch.arange(representatives.shape[0], device=representatives.device)
        if stage:
            event_positions, event_counts = _packed_stage_event_relation(
                stage, packed_schedules, event_documents,
                document_count=document_count, event_capacity=stage_event_capacities[stage - 1],
            )
            for column in reversed(range(stage_event_capacities[stage - 1])):
                digits = _packed_stage_digit(
                    representatives, column, coefficient_documents, coordinate_values,
                    coordinate_offsets, stages, packed_schedules, suffix_divisors,
                    event_local_positions, event_positions, event_counts,
                )
                order = order.index_select(0, torch.argsort(digits.index_select(0, order), stable=True))
                del digits
            parents = path_ranks.index_select(0, parent_parts[part])
        else:
            parents = node_root_position_parts[part]
        order = order.index_select(0, torch.argsort(parents.index_select(0, order), stable=True))
        path_ranks.index_copy_(0, order + stage_bases[part], torch.arange(order.shape[0], device=order.device))
        ordinals = torch.empty_like(order)
        ordinals.index_copy_(0, order, _ordinals_within_span(node_root_position_parts[part].index_select(0, order)))
        node_ordinal_parts[part] = ordinals
    del path_ranks, node_representative_parts, child_representatives, representatives, parents, order, ordinals

    node_root_positions_old = torch.cat(node_root_position_parts)
    node_stages_old = torch.cat(node_stage_parts)
    node_ordinals_old = torch.cat(node_ordinal_parts)
    node_edge_values_old = torch.cat(node_edge_value_parts)
    node_edge_offsets_old = exclusive_prefix_offsets(
        torch.cat(node_edge_count_parts)
    )
    del node_root_position_parts, node_stage_parts, node_ordinal_parts
    del node_edge_value_parts, node_edge_count_parts
    node_source_root_ordinals_old = (
        packed_root_spans.source_root_ordinals.index_select(
            0,
            node_root_positions_old,
        )
    )
    parent_positions_old = torch.cat(parent_parts)
    del parent_parts
    node_order = _causal_product_order(
        packed_root_spans,
        node_root_positions_old,
        node_source_root_ordinals_old,
        node_stages_old,
        node_ordinals_old,
        packed_root_spans.document_ids.index_select(
            0,
            node_root_positions_old,
        )[:, None],
    )
    old_to_new = torch.empty_like(node_order)
    old_to_new.scatter_(
        0,
        node_order,
        torch.arange(node_order.shape[0], device=node_order.device),
    )
    mapped_parents_old = torch.where(
        parent_positions_old >= 0,
        old_to_new.index_select(0, parent_positions_old.clamp_min(0)),
        parent_positions_old,
    )
    node_root_span_positions = node_root_positions_old.index_select(
        0,
        node_order,
    )
    node_source_root_ordinals = node_source_root_ordinals_old.index_select(
        0,
        node_order,
    )
    node_stages = node_stages_old.index_select(0, node_order)
    node_morton_ordinals = node_ordinals_old.index_select(0, node_order)
    parent_positions = mapped_parents_old.index_select(0, node_order)
    coefficient_nodes = old_to_new.index_select(0, coefficient_nodes_old)
    del node_root_positions_old, node_source_root_ordinals_old, node_stages_old, node_ordinals_old
    del parent_positions_old, mapped_parents_old, old_to_new, coefficient_nodes_old
    coefficient_row_positions = torch.argsort(coefficient_nodes, stable=True)
    coefficient_node_positions = coefficient_nodes.index_select(
        0,
        coefficient_row_positions,
    )
    del coefficient_nodes
    node_coefficient_counts = torch.bincount(
        coefficient_node_positions,
        minlength=node_stages.shape[0],
    )
    node_coefficient_offsets = exclusive_prefix_offsets(node_coefficient_counts)
    tied_positions = torch.nonzero(
        node_coefficient_counts.index_select(0, coefficient_node_positions) > 1
    ).flatten()
    tied_rows = coefficient_row_positions.index_select(0, tied_positions)
    tied_order = lexicographic_relation_order(
        coefficient_addresses.index_select(0, tied_rows)
    )
    tied_nodes = coefficient_node_positions.index_select(0, tied_positions)
    tied_order = tied_order.index_select(
        0, torch.argsort(tied_nodes.index_select(0, tied_order), stable=True)
    )
    coefficient_row_positions.index_copy_(
        0, tied_positions, tied_rows.index_select(0, tied_order)
    )
    del tied_positions, tied_rows, tied_order, tied_nodes, node_coefficient_counts
    child_offsets, child_positions = _present_child_relation(
        parent_positions,
        node_morton_ordinals,
    )
    old_child_positions = node_order.index_select(0, child_positions)
    del node_order
    edge_values, edge_offsets = select_ragged_rows(
        node_edge_values_old,
        node_edge_offsets_old,
        old_child_positions,
    )
    return ProductRefinementIndex(
        root_spans=packed_root_spans,
        schedules=packed_schedules,
        original_node_positions=torch.arange(
            node_stages.shape[0],
            dtype=torch.int64,
            device=node_stages.device,
        ),
        node_root_span_positions=node_root_span_positions,
        node_source_root_ordinals=node_source_root_ordinals,
        node_stages=node_stages,
        node_morton_ordinals=node_morton_ordinals,
        parent_positions=parent_positions,
        child_offsets=child_offsets,
        child_positions=child_positions,
        edge_digit_values=edge_values,
        edge_digit_offsets=edge_offsets,
        coefficient_row_positions=coefficient_row_positions,
        coefficient_node_positions=coefficient_node_positions,
        node_coefficient_offsets=node_coefficient_offsets,
    )


__all__ = [
    "PackedCausalRootSpans",
    "bounded_maximum_stage",
    "refinement_subtree_maximum",
    "concatenate_offsets",
    "leading_bases",
    "mixed_radix_coordinates",
    "mixed_radix_ordinals",
    "source_order_values",
    "PackedProductRefinementSchedules",
    "ProductRefinementIndex",
    "ProductRefinementSchedule",
    "construct_product_refinement_index",
    "dyadic_product_morton_ranks",
    "dyadic_product_schedule",
    "lexicographic_relation_order",
    "pack_product_refinement_indices",
    "plane_morton_order",
    "refinement_schedule_event_rows",
    "reindex_product_refinement",
    "close_product_refinement_nodes",
    "schedule_morton_ranks",
    "select_ragged_rows",
]
