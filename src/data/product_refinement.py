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

    Prefix and edge digits are unpacked ragged relations.  Present children
    are CSR edges.  Descendant-frontier entries are framed by node and name
    half-open intervals in the causally ordered node relation.  Each input
    coefficient's source position and graph node are retained in causal row
    order.  ``node_coefficient_offsets`` maps any contiguous node interval
    directly to its contiguous serialized coefficient-row interval; connector
    nodes therefore need not invent coefficient rows.  Stable input order is
    the source-declared non-refinable-address order within one graph node.
    """

    root_spans: PackedCausalRootSpans
    schedules: PackedProductRefinementSchedules
    original_node_positions: torch.Tensor
    node_root_span_positions: torch.Tensor
    node_source_root_ordinals: torch.Tensor
    node_stages: torch.Tensor
    node_morton_ordinals: torch.Tensor
    node_prefix_digit_values: torch.Tensor
    node_prefix_digit_offsets: torch.Tensor
    parent_positions: torch.Tensor
    child_offsets: torch.Tensor
    child_positions: torch.Tensor
    edge_digit_values: torch.Tensor
    edge_digit_offsets: torch.Tensor
    coefficient_row_positions: torch.Tensor
    coefficient_node_positions: torch.Tensor
    node_coefficient_offsets: torch.Tensor
    descendant_frontier_stages: torch.Tensor
    descendant_frontier_starts: torch.Tensor
    descendant_frontier_stops: torch.Tensor
    descendant_frontier_offsets: torch.Tensor


class _OccupiedPrefixRuns(NamedTuple):
    representative_coefficient_positions: torch.Tensor
    node_positions_by_coefficient: torch.Tensor


def _exclusive_offsets(counts: torch.Tensor) -> torch.Tensor:
    return torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def _concatenate_offsets(
    relations: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    total = relations[0].new_zeros(())
    parts = [relations[0].new_zeros(1)]
    for offsets in relations:
        parts.append(offsets[1:] + total)
        total = total + offsets[-1]
    return torch.cat(parts)


def _leading_bases(sizes: tuple[int, ...]) -> tuple[int, ...]:
    bases: list[int] = []
    total = 0
    for size in sizes:
        bases.append(total)
        total += size
    return tuple(bases)


def _stable_lexicographic_order(
    values: torch.Tensor,
    order: torch.Tensor,
) -> torch.Tensor:
    refined = order
    for column in reversed(range(values.shape[1])):
        refined = refined.index_select(
            0,
            torch.argsort(
                values[:, column].index_select(0, refined),
                stable=True,
            ),
        )
    return refined


def lexicographic_relation_order(values: torch.Tensor) -> torch.Tensor:
    """Return stable lexicographic row order for a dense finite relation."""

    return _stable_lexicographic_order(
        values,
        torch.arange(
            values.shape[0],
            dtype=torch.int64,
            device=values.device,
        ),
    )


def _occupied_prefix_runs(
    root_positions: torch.Tensor,
    digits: torch.Tensor,
    owners: torch.Tensor,
    prefix_length: int,
) -> _OccupiedPrefixRuns:
    """Group occupied root/prefix rows with one-dimensional sort scratch."""

    ordered = _stable_lexicographic_order(
        digits[:, :prefix_length],
        owners,
    )
    ordered = _stable_lexicographic_order(
        root_positions[:, None],
        ordered,
    )
    changed = torch.zeros(
        ordered.shape[0],
        dtype=torch.bool,
        device=ordered.device,
    )
    changed[:1] = True
    ordered_roots = root_positions.index_select(0, ordered)
    changed[1:].logical_or_(ordered_roots[1:].ne(ordered_roots[:-1]))
    for column in range(prefix_length):
        ordered_column = digits[:, column].index_select(0, ordered)
        changed[1:].logical_or_(
            ordered_column[1:].ne(ordered_column[:-1])
        )
    starts = torch.nonzero(changed).flatten()
    sorted_groups = changed.to(torch.int64).cumsum(0) - 1
    node_positions_by_coefficient = torch.full_like(root_positions, -1)
    node_positions_by_coefficient.index_copy_(
        0,
        ordered,
        sorted_groups,
    )
    return _OccupiedPrefixRuns(
        representative_coefficient_positions=ordered.index_select(0, starts),
        node_positions_by_coefficient=node_positions_by_coefficient,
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


def _take_ragged_rows(
    values: torch.Tensor,
    offsets: torch.Tensor,
    rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = offsets.diff().index_select(0, rows)
    output_offsets = _exclusive_offsets(lengths)
    output_rows = torch.repeat_interleave(
        torch.arange(rows.shape[0], dtype=torch.int64, device=rows.device),
        lengths,
    )
    source_rows = rows.index_select(0, output_rows)
    local_positions = (
        torch.arange(output_rows.shape[0], dtype=torch.int64, device=rows.device)
        - output_offsets.index_select(0, output_rows)
    )
    source_positions = offsets.index_select(0, source_rows) + local_positions
    return values.index_select(0, source_positions), output_offsets


def _take_ragged_ranges(
    values: torch.Tensor,
    row_offsets: torch.Tensor,
    rows: torch.Tensor,
    relative_starts: torch.Tensor,
    relative_stops: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = relative_stops - relative_starts
    output_offsets = _exclusive_offsets(lengths)
    output_rows = torch.repeat_interleave(
        torch.arange(rows.shape[0], dtype=torch.int64, device=rows.device),
        lengths,
    )
    source_rows = rows.index_select(0, output_rows)
    local_positions = (
        torch.arange(output_rows.shape[0], dtype=torch.int64, device=rows.device)
        - output_offsets.index_select(0, output_rows)
    )
    source_positions = (
        row_offsets.index_select(0, source_rows)
        + relative_starts.index_select(0, output_rows)
        + local_positions
    )
    return values.index_select(0, source_positions), output_offsets


def _present_child_relation(
    parent_positions: torch.Tensor,
    node_morton_ordinals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    child_positions = torch.nonzero(parent_positions >= 0).flatten()
    child_order = lexicographic_relation_order(
        torch.stack(
            (
                parent_positions.index_select(0, child_positions),
                node_morton_ordinals.index_select(0, child_positions),
            ),
            dim=1,
        )
    )
    child_positions = child_positions.index_select(0, child_order)
    child_offsets = _exclusive_offsets(
        torch.bincount(
            parent_positions.index_select(0, child_positions),
            minlength=parent_positions.shape[0],
        )
    )
    return child_offsets, child_positions


def _edge_digits_for_old_children(
    index: ProductRefinementIndex,
    old_child_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    edge_rows_by_child = torch.full(
        (index.node_stages.shape[0],),
        -1,
        dtype=torch.int64,
        device=index.node_stages.device,
    )
    edge_rows_by_child.scatter_(
        0,
        index.child_positions,
        torch.arange(
            index.child_positions.shape[0],
            dtype=torch.int64,
            device=index.child_positions.device,
        ),
    )
    return _take_ragged_rows(
        index.edge_digit_values,
        index.edge_digit_offsets,
        edge_rows_by_child.index_select(0, old_child_positions),
    )


def _descendant_frontier_intervals(
    parent_positions: torch.Tensor,
    node_stages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    owner_parts = [node_stages.new_empty(0)]
    stage_parts = [node_stages.new_empty(0)]
    start_parts = [node_stages.new_empty(0)]
    stop_parts = [node_stages.new_empty(0)]
    maximum_stage = int(
        torch.cat((node_stages, node_stages.new_zeros(1))).max().to("cpu")
    )
    for frontier_stage in range(maximum_stage + 1):
        frontier_positions = torch.nonzero(
            node_stages.eq(frontier_stage)
        ).flatten()
        match frontier_positions.shape[0]:
            case 0:
                continue
            case _:
                pass
        ancestors = frontier_positions
        for _ in reversed(range(frontier_stage + 1)):
            changed = torch.cat(
                (
                    torch.ones_like(ancestors[:1], dtype=torch.bool),
                    ancestors[1:].ne(ancestors[:-1]),
                )
            )
            group_starts = torch.nonzero(changed).flatten()
            group_stops = torch.cat(
                (
                    group_starts[1:],
                    group_starts.new_tensor((frontier_positions.shape[0],)),
                )
            )
            owner_parts.append(ancestors.index_select(0, group_starts))
            stage_parts.append(torch.full_like(group_starts, frontier_stage))
            start_parts.append(
                frontier_positions.index_select(0, group_starts)
            )
            stop_parts.append(
                frontier_positions.index_select(0, group_stops - 1) + 1
            )
            ancestors = parent_positions.index_select(0, ancestors).clamp_min(0)

    owners = torch.cat(owner_parts)
    stages = torch.cat(stage_parts)
    starts = torch.cat(start_parts)
    stops = torch.cat(stop_parts)
    order = lexicographic_relation_order(torch.stack((owners, stages), dim=1))
    owners = owners.index_select(0, order)
    stages = stages.index_select(0, order)
    starts = starts.index_select(0, order)
    stops = stops.index_select(0, order)
    offsets = _exclusive_offsets(
        torch.bincount(owners, minlength=node_stages.shape[0])
    )
    return stages, starts, stops, offsets


def _causal_product_order(
    root_spans: PackedCausalRootSpans,
    node_root_span_positions: torch.Tensor,
    node_source_root_ordinals: torch.Tensor,
    node_stages: torch.Tensor,
    node_morton_ordinals: torch.Tensor,
    leading_coordinates: torch.Tensor,
) -> torch.Tensor:
    order = lexicographic_relation_order(
        torch.stack(
            (
                node_stages,
                node_source_root_ordinals,
                node_morton_ordinals,
                node_root_span_positions,
            ),
            dim=1,
        )
    )
    order = _stable_ragged_lexicographic_order(
        root_spans.temporal_precedence_key_values,
        root_spans.temporal_precedence_key_offsets,
        node_root_span_positions,
        order,
    )
    return _stable_lexicographic_order(leading_coordinates, order)


def causal_product_order(
    index: ProductRefinementIndex,
) -> torch.Tensor:
    """Order nodes by document, causal key, stage, root, then Morton prefix.

    Roots with one temporal precedence key become available together.  Stage
    therefore precedes stable root ordinal inside that availability class, so
    its complete coarse frontier precedes every finer frontier.  A later key
    remains outside all stages of every earlier key.
    """

    return _causal_product_order(
        index.root_spans,
        index.node_root_span_positions,
        index.node_source_root_ordinals,
        index.node_stages,
        index.node_morton_ordinals,
        index.root_spans.document_ids.index_select(
            0,
            index.node_root_span_positions,
        )[:, None],
    )


def descendant_frontiers_for_nodes(
    index: ProductRefinementIndex,
    node_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather precomputed per-stage descendant intervals for selected nodes."""

    lengths = index.descendant_frontier_offsets.diff().index_select(
        0,
        node_positions,
    )
    output_offsets = _exclusive_offsets(lengths)
    output_rows = torch.repeat_interleave(
        torch.arange(
            node_positions.shape[0],
            dtype=torch.int64,
            device=node_positions.device,
        ),
        lengths,
    )
    source_rows = node_positions.index_select(0, output_rows)
    local_positions = (
        torch.arange(
            output_rows.shape[0],
            dtype=torch.int64,
            device=node_positions.device,
        )
        - output_offsets.index_select(0, output_rows)
    )
    source_positions = (
        index.descendant_frontier_offsets.index_select(0, source_rows)
        + local_positions
    )
    return (
        index.descendant_frontier_stages.index_select(0, source_positions),
        index.descendant_frontier_starts.index_select(0, source_positions),
        index.descendant_frontier_stops.index_select(0, source_positions),
        output_offsets,
    )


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

    old_to_new = torch.full(
        (index.node_stages.shape[0],),
        -1,
        dtype=torch.int64,
        device=index.node_stages.device,
    )
    old_to_new.scatter_(
        0,
        causal_node_positions,
        torch.arange(
            causal_node_positions.shape[0],
            dtype=torch.int64,
            device=causal_node_positions.device,
        ),
    )
    old_parents = index.parent_positions.index_select(0, causal_node_positions)
    parent_positions = torch.where(
        old_parents >= 0,
        old_to_new.index_select(0, old_parents.clamp_min(0)),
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
    prefix_values, prefix_offsets = _take_ragged_rows(
        index.node_prefix_digit_values,
        index.node_prefix_digit_offsets,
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
    mapped_coefficient_nodes = torch.where(
        index.coefficient_node_positions >= 0,
        old_to_new.index_select(
            0,
            index.coefficient_node_positions.clamp_min(0),
        ),
        index.coefficient_node_positions,
    )
    retained_coefficients = mapped_coefficient_nodes >= 0
    coefficient_row_positions = index.coefficient_row_positions[
        retained_coefficients
    ]
    coefficient_node_positions = mapped_coefficient_nodes[retained_coefficients]
    coefficient_order = torch.argsort(
        coefficient_node_positions,
        stable=True,
    )
    coefficient_row_positions = coefficient_row_positions.index_select(
        0,
        coefficient_order,
    )
    coefficient_node_positions = coefficient_node_positions.index_select(
        0,
        coefficient_order,
    )
    node_coefficient_offsets = _exclusive_offsets(
        torch.bincount(
            coefficient_node_positions,
            minlength=node_stages.shape[0],
        )
    )
    (
        descendant_stages,
        descendant_starts,
        descendant_stops,
        descendant_offsets,
    ) = _descendant_frontier_intervals(parent_positions, node_stages)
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
        node_prefix_digit_values=prefix_values,
        node_prefix_digit_offsets=prefix_offsets,
        parent_positions=parent_positions,
        child_offsets=child_offsets,
        child_positions=child_positions,
        edge_digit_values=edge_values,
        edge_digit_offsets=edge_offsets,
        coefficient_row_positions=coefficient_row_positions,
        coefficient_node_positions=coefficient_node_positions,
        node_coefficient_offsets=node_coefficient_offsets,
        descendant_frontier_stages=descendant_stages,
        descendant_frontier_starts=descendant_starts,
        descendant_frontier_stops=descendant_stops,
        descendant_frontier_offsets=descendant_offsets,
    )


def pack_product_refinement_indices(
    indices: tuple[ProductRefinementIndex, ...],
    *,
    original_node_namespace_sizes: tuple[int, ...],
) -> ProductRefinementIndex:
    """Concatenate local document indices and translate every position relation.

    Input order is output document order.  Local structural node positions use
    the packed restricted sizes, while stable ``original_node_positions`` use
    the explicit complete namespace sizes.  This is what permits independently
    restricted physical covers to pack without colliding or renumbering their
    source identities.  Root, document, local node, original node,
    coefficient-row, ragged digit, and descendant-frontier relations are
    translated together.
    """

    root_sizes = tuple(
        index.root_spans.source_root_ordinals.shape[0] for index in indices
    )
    document_sizes = tuple(
        index.root_spans.document_offsets.shape[0] - 1 for index in indices
    )
    node_sizes = tuple(index.node_stages.shape[0] for index in indices)
    coefficient_sizes = tuple(
        index.coefficient_row_positions.shape[0] for index in indices
    )
    root_bases = _leading_bases(root_sizes)
    document_bases = _leading_bases(document_sizes)
    node_bases = _leading_bases(node_sizes)
    original_node_bases = _leading_bases(original_node_namespace_sizes)
    coefficient_bases = _leading_bases(coefficient_sizes)
    root_spans = PackedCausalRootSpans(
        temporal_precedence_key_values=torch.cat(
            tuple(
                index.root_spans.temporal_precedence_key_values
                for index in indices
            )
        ),
        temporal_precedence_key_offsets=_concatenate_offsets(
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
        document_offsets=_concatenate_offsets(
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
        document_event_offsets=_concatenate_offsets(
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
        node_prefix_digit_values=torch.cat(
            tuple(index.node_prefix_digit_values for index in indices)
        ),
        node_prefix_digit_offsets=_concatenate_offsets(
            tuple(index.node_prefix_digit_offsets for index in indices)
        ),
        parent_positions=parent_positions,
        child_offsets=_concatenate_offsets(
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
        edge_digit_offsets=_concatenate_offsets(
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
        node_coefficient_offsets=_concatenate_offsets(
            tuple(index.node_coefficient_offsets for index in indices)
        ),
        descendant_frontier_stages=torch.cat(
            tuple(index.descendant_frontier_stages for index in indices)
        ),
        descendant_frontier_starts=torch.cat(
            tuple(
                index.descendant_frontier_starts + node_base
                for index, node_base in zip(indices, node_bases)
            )
        ),
        descendant_frontier_stops=torch.cat(
            tuple(
                index.descendant_frontier_stops + node_base
                for index, node_base in zip(indices, node_bases)
            )
        ),
        descendant_frontier_offsets=_concatenate_offsets(
            tuple(index.descendant_frontier_offsets for index in indices)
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
        stage_event_offsets=_exclusive_offsets(event_counts),
    )


def refinement_schedule_event_rows(
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Materialize the literal five-column stage/event metadata relation."""

    event_counts = schedule.stage_event_offsets.diff()
    stage_ids = torch.repeat_interleave(
        torch.arange(
            event_counts.shape[0],
            dtype=torch.int64,
            device=event_counts.device,
        ),
        event_counts,
    )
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


def generalized_morton_digits(
    coordinates: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Return every unpacked digit for finest-lattice coordinates."""

    stage_count = schedule.stage_event_offsets.shape[0] - 1
    return generalized_morton_prefix_digits(
        coordinates,
        torch.full(
            (coordinates.shape[0],),
            stage_count,
            dtype=torch.int64,
            device=coordinates.device,
        ),
        schedule,
    )


def generalized_morton_prefix_digits(
    coordinates: torch.Tensor,
    coefficient_stages: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Decode stage-local coordinate ranks into generalized-Morton digits.

    A row at refinement stage ``q`` carries coordinates on the lattice after
    the first ``q`` schedule stages, not coordinates artificially rescaled to
    the finest possible lattice.  Per-row suffix products therefore contain
    only later events that are also present in that row's declared prefix.
    Axis-local digit ordinals, rather than incidental packed event position,
    determine mixed-radix significance; packed stage/event order determines
    the inter-axis Morton tuple order.  This is the sole coordinate-to-path
    reduction used by graph construction.
    """

    coordinate_values = torch.as_tensor(coordinates, dtype=torch.int64)
    stages = torch.as_tensor(
        coefficient_stages,
        dtype=torch.int64,
        device=coordinate_values.device,
    )
    axis_ids = schedule.stage_event_axis_ids.to(coordinate_values.device)
    axis_digit_ordinals = schedule.stage_event_axis_digit_ordinals.to(
        coordinate_values.device
    )
    radices = schedule.stage_event_radices.to(coordinate_values.device)
    event_counts = schedule.stage_event_offsets.diff().to(
        coordinate_values.device
    )
    event_stages = torch.repeat_interleave(
        torch.arange(
            event_counts.shape[0],
            dtype=torch.int64,
            device=coordinate_values.device,
        ),
        event_counts,
    )
    divisors = torch.ones(
        (coordinate_values.shape[0], axis_ids.shape[0]),
        dtype=torch.int64,
        device=coordinate_values.device,
    )
    running = torch.ones(
        (coordinate_values.shape[0], schedule.axis_extents.shape[0]),
        dtype=torch.int64,
        device=coordinate_values.device,
    )
    descending_digit_order = torch.argsort(
        axis_digit_ordinals,
        descending=True,
        stable=True,
    )
    for ordered_event in range(axis_ids.shape[0]):
        event = descending_digit_order[ordered_event : ordered_event + 1]
        axis = axis_ids.index_select(0, event)
        suffix = running.index_select(1, axis)[:, 0]
        divisors.index_copy_(1, event, suffix[:, None])
        active = stages > event_stages.index_select(0, event)
        running.index_copy_(
            1,
            axis,
            torch.where(
                active,
                suffix * radices.index_select(0, event),
                suffix,
            )[:, None],
        )
    event_coordinates = coordinate_values.index_select(1, axis_ids)
    return torch.remainder(
        torch.div(
            event_coordinates,
            divisors,
            rounding_mode="floor",
        ),
        radices,
    )


def lexicographic_morton_order(
    coordinates: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> torch.Tensor:
    """Order coordinates by their unpacked MSB-first Morton digits."""

    return lexicographic_relation_order(
        generalized_morton_digits(coordinates, schedule)
    )


def construct_product_refinement_index(
    coefficient_root_span_positions: torch.Tensor,
    root_spans: PackedCausalRootSpans,
    refinement_coordinates: torch.Tensor,
    coefficient_stages: torch.Tensor,
    schedule: ProductRefinementSchedule,
) -> ProductRefinementIndex:
    """Construct occupied prefix closure and causal coefficient-row order.

    ``coefficient_root_span_positions`` maps input coefficient rows to the
    explicit ``root_spans`` relation.  Lower coordinate digits are ignored for
    a coefficient at an earlier stage.  Duplicate rows may share a graph node;
    their stable input order is retained beneath the declared causal/Morton
    keys through ``coefficient_row_positions``.
    """

    coordinates = torch.as_tensor(refinement_coordinates, dtype=torch.int64)
    root_positions = torch.as_tensor(
        coefficient_root_span_positions,
        dtype=torch.int64,
        device=coordinates.device,
    )
    stages = torch.as_tensor(
        coefficient_stages,
        dtype=torch.int64,
        device=coordinates.device,
    )
    packed_root_spans = PackedCausalRootSpans(
        temporal_precedence_key_values=torch.as_tensor(
            root_spans.temporal_precedence_key_values,
            dtype=torch.int64,
            device=coordinates.device,
        ),
        temporal_precedence_key_offsets=torch.as_tensor(
            root_spans.temporal_precedence_key_offsets,
            dtype=torch.int64,
            device=coordinates.device,
        ),
        source_root_ordinals=torch.as_tensor(
            root_spans.source_root_ordinals,
            dtype=torch.int64,
            device=coordinates.device,
        ),
        document_ids=torch.as_tensor(
            root_spans.document_ids,
            dtype=torch.int64,
            device=coordinates.device,
        ),
        document_offsets=torch.as_tensor(
            root_spans.document_offsets,
            dtype=torch.int64,
            device=coordinates.device,
        ),
    )
    digits = generalized_morton_prefix_digits(
        coordinates,
        stages,
        schedule,
    )
    stage_offsets = schedule.stage_event_offsets.to(coordinates.device)
    event_counts = stage_offsets.diff()
    event_stages = torch.repeat_interleave(
        torch.arange(
            event_counts.shape[0],
            dtype=torch.int64,
            device=coordinates.device,
        ),
        event_counts,
    )
    document_count = packed_root_spans.document_offsets.shape[0] - 1
    event_count = event_stages.shape[0]
    schedules = PackedProductRefinementSchedules(
        event_stages=event_stages.repeat(document_count),
        event_axis_ids=schedule.stage_event_axis_ids.to(
            coordinates.device
        ).repeat(document_count),
        event_axis_digit_ordinals=(
            schedule.stage_event_axis_digit_ordinals.to(
                coordinates.device
            ).repeat(document_count)
        ),
        event_radices=schedule.stage_event_radices.to(
            coordinates.device
        ).repeat(document_count),
        document_event_offsets=(
            torch.arange(
                document_count + 1,
                dtype=torch.int64,
                device=coordinates.device,
            )
            * event_count
        ),
    )
    maximum_stage = int(
        torch.cat((stages, stages.new_zeros(1))).max().to("cpu")
    )

    node_root_position_parts: list[torch.Tensor] = []
    node_stage_parts: list[torch.Tensor] = []
    node_ordinal_parts: list[torch.Tensor] = []
    node_prefix_parts: list[torch.Tensor] = []
    node_prefix_length_parts: list[torch.Tensor] = []
    parent_parts: list[torch.Tensor] = []
    coefficient_nodes_old = torch.full_like(root_positions, -1)
    previous_node_positions_by_coefficient = torch.full_like(
        root_positions,
        -1,
    )
    node_count = 0

    for stage in range(maximum_stage + 1):
        prefix_length = int(stage_offsets[stage].to("cpu"))
        owners = torch.nonzero(stages >= stage).flatten()
        occupied = _occupied_prefix_runs(
            root_positions,
            digits,
            owners,
            prefix_length,
        )
        representatives = occupied.representative_coefficient_positions
        count = representatives.shape[0]
        local_root_positions = root_positions.index_select(
            0,
            representatives,
        )
        node_root_position_parts.append(local_root_positions)
        node_stage_parts.append(torch.full_like(local_root_positions, stage))
        node_ordinal_parts.append(_ordinals_within_span(local_root_positions))
        node_prefix_parts.append(
            digits[:, :prefix_length]
            .index_select(0, representatives)
            .reshape(-1)
        )
        node_prefix_length_parts.append(
            torch.full_like(local_root_positions, prefix_length)
        )
        match stage:
            case 0:
                parents = torch.full_like(local_root_positions, -1)
            case _:
                parents = (
                    previous_node_positions_by_coefficient.index_select(
                        0,
                        representatives,
                    )
                )
        parent_parts.append(parents)
        current_node_positions_by_coefficient = torch.where(
            occupied.node_positions_by_coefficient >= 0,
            occupied.node_positions_by_coefficient + node_count,
            occupied.node_positions_by_coefficient,
        )
        coefficient_positions = torch.nonzero(stages.eq(stage)).flatten()
        coefficient_nodes_old.index_copy_(
            0,
            coefficient_positions,
            current_node_positions_by_coefficient.index_select(
                0,
                coefficient_positions,
            ),
        )
        previous_node_positions_by_coefficient = (
            current_node_positions_by_coefficient
        )
        node_count += count

    node_root_positions_old = torch.cat(node_root_position_parts)
    node_stages_old = torch.cat(node_stage_parts)
    node_ordinals_old = torch.cat(node_ordinal_parts)
    node_source_root_ordinals_old = (
        packed_root_spans.source_root_ordinals.index_select(
            0,
            node_root_positions_old,
        )
    )
    parent_positions_old = torch.cat(parent_parts)
    prefix_lengths_old = torch.cat(node_prefix_length_parts)
    prefix_offsets_old = _exclusive_offsets(prefix_lengths_old)
    prefix_values_old = torch.cat(node_prefix_parts)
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
    prefix_values, prefix_offsets = _take_ragged_rows(
        prefix_values_old,
        prefix_offsets_old,
        node_order,
    )
    coefficient_nodes = old_to_new.index_select(0, coefficient_nodes_old)
    coefficient_row_positions = torch.argsort(coefficient_nodes, stable=True)
    coefficient_node_positions = coefficient_nodes.index_select(
        0,
        coefficient_row_positions,
    )
    node_coefficient_offsets = _exclusive_offsets(
        torch.bincount(
            coefficient_node_positions,
            minlength=node_stages.shape[0],
        )
    )
    child_offsets, child_positions = _present_child_relation(
        parent_positions,
        node_morton_ordinals,
    )
    child_stages = node_stages.index_select(0, child_positions)
    edge_relative_starts = stage_offsets.index_select(0, child_stages - 1)
    edge_relative_stops = stage_offsets.index_select(0, child_stages)
    edge_values, edge_offsets = _take_ragged_ranges(
        prefix_values,
        prefix_offsets,
        child_positions,
        edge_relative_starts,
        edge_relative_stops,
    )
    (
        descendant_stages,
        descendant_starts,
        descendant_stops,
        descendant_offsets,
    ) = _descendant_frontier_intervals(parent_positions, node_stages)
    return ProductRefinementIndex(
        root_spans=packed_root_spans,
        schedules=schedules,
        original_node_positions=torch.arange(
            node_stages.shape[0],
            dtype=torch.int64,
            device=node_stages.device,
        ),
        node_root_span_positions=node_root_span_positions,
        node_source_root_ordinals=node_source_root_ordinals,
        node_stages=node_stages,
        node_morton_ordinals=node_morton_ordinals,
        node_prefix_digit_values=prefix_values,
        node_prefix_digit_offsets=prefix_offsets,
        parent_positions=parent_positions,
        child_offsets=child_offsets,
        child_positions=child_positions,
        edge_digit_values=edge_values,
        edge_digit_offsets=edge_offsets,
        coefficient_row_positions=coefficient_row_positions,
        coefficient_node_positions=coefficient_node_positions,
        node_coefficient_offsets=node_coefficient_offsets,
        descendant_frontier_stages=descendant_stages,
        descendant_frontier_starts=descendant_starts,
        descendant_frontier_stops=descendant_stops,
        descendant_frontier_offsets=descendant_offsets,
    )


__all__ = [
    "PackedCausalRootSpans",
    "PackedProductRefinementSchedules",
    "ProductRefinementIndex",
    "ProductRefinementSchedule",
    "causal_product_order",
    "construct_product_refinement_index",
    "descendant_frontiers_for_nodes",
    "dyadic_product_schedule",
    "generalized_morton_digits",
    "generalized_morton_prefix_digits",
    "lexicographic_morton_order",
    "lexicographic_relation_order",
    "pack_product_refinement_indices",
    "refinement_schedule_event_rows",
    "reindex_product_refinement",
]
