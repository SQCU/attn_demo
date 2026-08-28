"""Exact coefficient-node covers of one complete causal basis document."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from . import basis_geometry as geometry_schema
from .basis_rows import PackedBasisRefinementGraph, PackedBasisRows
from .product_refinement import lexicographic_relation_order
from .source_sampling import exclusive_prefix_offsets


class PackedBasisDocumentCovers(NamedTuple):
    """Atomic complete-target covers with explicit context and loss ownership.

    One body cover owns all serialized task-address rows attached to one
    coefficient-bearing graph node. A document with an empty body owns one
    ordinary zero-row cover and its literal geometry. The covers partition
    complete rows exactly. Ancestor nodes may be repeated as non-loss-bearing
    context, while every present edge and every literal geometry record has
    exactly one loss-bearing cover owner. Training executes the grouped covers
    of one sampled ragged document as separate physical calls; neither grouping
    nor execution may change ownership or the original-document join.
    """

    row_positions: torch.Tensor
    complete_row_identities: torch.Tensor
    cover_offsets: torch.Tensor
    coefficient_node_positions: torch.Tensor
    coefficient_node_offsets: torch.Tensor
    root_span_positions: torch.Tensor
    root_span_offsets: torch.Tensor
    context_node_positions: torch.Tensor
    context_node_offsets: torch.Tensor
    owned_edge_positions: torch.Tensor
    owned_edge_offsets: torch.Tensor
    owned_geometry_row_positions: torch.Tensor
    owned_geometry_row_offsets: torch.Tensor
    original_document_ids: torch.Tensor
    document_cover_offsets: torch.Tensor


def _pack_positions_by_owner(
    owners: torch.Tensor,
    owner_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    positions = torch.arange(
        owners.shape[0],
        dtype=torch.int64,
        device=owners.device,
    )
    order = torch.argsort(owners, stable=True)
    return (
        positions.index_select(0, order),
        exclusive_prefix_offsets(torch.bincount(owners, minlength=owner_count)),
    )


def _context_nodes(
    cover_nodes: torch.Tensor,
    cover_ids: torch.Tensor,
    cover_count: int,
    graph: PackedBasisRefinementGraph,
) -> tuple[torch.Tensor, torch.Tensor]:
    index = graph.index
    node_parts = [cover_nodes]
    owner_parts = [cover_ids]
    frontier_nodes = cover_nodes
    frontier_owners = cover_ids
    maximum_stage = int(
        torch.cat((index.node_stages, index.node_stages.new_zeros(1)))
        .max()
        .to("cpu")
    )
    for _ in range(maximum_stage):
        parents = index.parent_positions.index_select(0, frontier_nodes)
        present = parents >= 0
        frontier_nodes = parents[present]
        frontier_owners = frontier_owners[present]
        node_parts.append(frontier_nodes)
        owner_parts.append(frontier_owners)
    nodes = torch.cat(node_parts)
    owners = torch.cat(owner_parts)
    order = lexicographic_relation_order(torch.stack((owners, nodes), dim=1))
    ordered_owners = owners.index_select(0, order)
    return (
        nodes.index_select(0, order),
        exclusive_prefix_offsets(
            torch.bincount(ordered_owners, minlength=cover_count)
        ),
    )


def _first_descendant_cover_by_node(
    cover_nodes: torch.Tensor,
    cover_ids: torch.Tensor,
    cover_count: int,
    graph: PackedBasisRefinementGraph,
) -> torch.Tensor:
    index = graph.index
    owners = torch.full(
        (index.node_stages.shape[0],),
        cover_count,
        dtype=torch.int64,
        device=cover_nodes.device,
    )
    owners.scatter_(
        0,
        cover_nodes,
        cover_ids,
    )
    maximum_stage = int(
        torch.cat((index.node_stages, index.node_stages.new_zeros(1)))
        .max()
        .to("cpu")
    )
    for stage in reversed(range(1, maximum_stage + 1)):
        children = torch.nonzero(index.node_stages.eq(stage)).flatten()
        parents = index.parent_positions.index_select(0, children)
        owners.scatter_reduce_(
            0,
            parents,
            owners.index_select(0, children),
            reduce="amin",
            include_self=True,
        )
    return owners


def _geometry_owners(
    geometry: PackedIntegerDescriptorRows,
    graph: PackedBasisRefinementGraph,
    first_cover_by_root: torch.Tensor,
    document_cover_offsets: torch.Tensor,
) -> torch.Tensor:
    positions = torch.arange(
        geometry.values.shape[0],
        dtype=torch.int64,
        device=geometry.values.device,
    )
    documents = torch.searchsorted(
        geometry.document_row_offsets[1:],
        positions,
        right=True,
    )
    owners = document_cover_offsets.index_select(0, documents).clone()
    tags = geometry.values[:, geometry_schema.BASIS_GEOMETRY_RECORD_TAG_COLUMN]
    root_records = tags.eq(geometry_schema.BASIS_GEOMETRY_ROOT_SPAN_RECORD)
    root_record_documents = documents[root_records]
    root_record_positions = (
        graph.index.root_spans.document_offsets.index_select(
            0,
            root_record_documents,
        )
        + geometry.values[
            root_records,
            geometry_schema.ROOT_SPAN_LOCAL_POSITION_COLUMN,
        ]
    )
    owners[root_records] = first_cover_by_root.index_select(
        0,
        root_record_positions,
    )
    key_records = tags.eq(
        geometry_schema.BASIS_GEOMETRY_TEMPORAL_KEY_DIGIT_RECORD
    )
    key_record_documents = documents[key_records]
    key_root_positions = (
        graph.index.root_spans.document_offsets.index_select(
            0,
            key_record_documents,
        )
        + geometry.values[
            key_records,
            geometry_schema.TEMPORAL_KEY_DIGIT_ROOT_SPAN_POSITION_COLUMN,
        ]
    )
    owners[key_records] = first_cover_by_root.index_select(
        0,
        key_root_positions,
    )
    return owners


def coefficient_node_basis_document_covers(
    complete: PackedBasisRows,
    graph: PackedBasisRefinementGraph,
    geometry: PackedIntegerDescriptorRows,
) -> PackedBasisDocumentCovers:
    """Partition complete C without a rate, storage, or context-length cap."""

    nodes = complete.refinement_node_positions
    document_count = complete.document_offsets.shape[0] - 1
    match nodes.shape[0]:
        case 0:
            body_starts = nodes.new_empty(0)
            body_stops = nodes.new_empty(0)
        case _:
            body_starts = torch.nonzero(
                torch.cat(
                    (
                        torch.ones_like(nodes[:1], dtype=torch.bool),
                        nodes[1:].ne(nodes[:-1]),
                    )
                )
            ).flatten()
            body_stops = torch.cat(
                (
                    body_starts[1:],
                    nodes.new_tensor((nodes.shape[0],)),
                )
            )

    body_nodes = nodes.index_select(0, body_starts)
    body_roots = graph.index.node_root_span_positions.index_select(
        0,
        body_nodes,
    )
    body_documents = graph.index.root_spans.document_ids.index_select(
        0,
        body_roots,
    )
    body_counts_by_document = torch.bincount(
        body_documents,
        minlength=document_count,
    )
    empty_documents = torch.nonzero(
        complete.document_offsets.diff().eq(0)
    ).flatten()
    cover_counts_by_document = body_counts_by_document.clone()
    cover_counts_by_document[empty_documents] = 1
    document_cover_offsets = exclusive_prefix_offsets(
        cover_counts_by_document
    )
    cover_count = body_nodes.shape[0] + empty_documents.shape[0]
    cover_documents = torch.repeat_interleave(
        torch.arange(document_count, dtype=torch.int64, device=nodes.device),
        cover_counts_by_document,
    )
    body_ordinals = torch.arange(
        body_nodes.shape[0],
        dtype=torch.int64,
        device=nodes.device,
    )
    body_offsets = exclusive_prefix_offsets(body_counts_by_document)
    body_cover_ids = (
        document_cover_offsets.index_select(0, body_documents)
        + body_ordinals
        - body_offsets.index_select(0, body_documents)
    )
    body_order = torch.argsort(body_cover_ids, stable=True)
    ordered_body_nodes = body_nodes.index_select(0, body_order)
    ordered_body_roots = body_roots.index_select(0, body_order)
    ordered_body_cover_ids = body_cover_ids.index_select(0, body_order)
    body_row_counts = body_stops - body_starts
    cover_row_counts = nodes.new_zeros(cover_count)
    cover_row_counts.index_copy_(
        0,
        body_cover_ids,
        body_row_counts,
    )
    body_presence = nodes.new_zeros(cover_count)
    body_presence[ordered_body_cover_ids] = 1
    body_offsets_by_cover = exclusive_prefix_offsets(body_presence)
    context_nodes, context_offsets = _context_nodes(
        body_nodes,
        body_cover_ids,
        cover_count,
        graph,
    )
    first_cover_by_node = _first_descendant_cover_by_node(
        body_nodes,
        body_cover_ids,
        cover_count,
        graph,
    )
    edge_children = graph.index.child_positions
    edge_child_documents = graph.index.root_spans.document_ids.index_select(
        0,
        graph.index.node_root_span_positions.index_select(0, edge_children),
    )
    descendant_edge_owners = first_cover_by_node.index_select(
        0,
        edge_children,
    )
    edge_owners = torch.where(
        descendant_edge_owners < cover_count,
        descendant_edge_owners,
        document_cover_offsets.index_select(0, edge_child_documents),
    )
    owned_edges, owned_edge_offsets = _pack_positions_by_owner(
        edge_owners,
        cover_count,
    )
    root_documents = graph.index.root_spans.document_ids
    root_count = root_documents.shape[0]
    first_cover_by_root = torch.full(
        (root_count,),
        cover_count,
        dtype=torch.int64,
        device=nodes.device,
    )
    first_cover_by_root.scatter_reduce_(
        0,
        body_roots,
        body_cover_ids,
        reduce="amin",
        include_self=True,
    )
    first_cover_by_root = torch.where(
        first_cover_by_root < cover_count,
        first_cover_by_root,
        document_cover_offsets.index_select(0, root_documents),
    )
    geometry_owners = _geometry_owners(
        geometry,
        graph,
        first_cover_by_root,
        document_cover_offsets,
    )
    owned_geometry, owned_geometry_offsets = _pack_positions_by_owner(
        geometry_owners,
        cover_count,
    )
    return PackedBasisDocumentCovers(
        row_positions=torch.arange(
            complete.values.shape[0],
            dtype=torch.int64,
            device=complete.values.device,
        ),
        complete_row_identities=complete.complete_row_positions,
        cover_offsets=exclusive_prefix_offsets(cover_row_counts),
        coefficient_node_positions=ordered_body_nodes,
        coefficient_node_offsets=body_offsets_by_cover,
        root_span_positions=ordered_body_roots,
        root_span_offsets=body_offsets_by_cover,
        context_node_positions=context_nodes,
        context_node_offsets=context_offsets,
        owned_edge_positions=owned_edges,
        owned_edge_offsets=owned_edge_offsets,
        owned_geometry_row_positions=owned_geometry,
        owned_geometry_row_offsets=owned_geometry_offsets,
        original_document_ids=cover_documents,
        document_cover_offsets=document_cover_offsets,
    )


def _grouped_ragged_offsets(
    offsets: torch.Tensor,
    group_starts: torch.Tensor,
    group_stops: torch.Tensor,
) -> torch.Tensor:
    return exclusive_prefix_offsets(
        offsets.index_select(0, group_stops)
        - offsets.index_select(0, group_starts)
    )


def group_basis_document_covers(
    atoms: PackedBasisDocumentCovers,
    physical_row_capacity: int,
) -> PackedBasisDocumentCovers:
    """Combine consecutive node atoms without changing target or ownership.

    The capacity is a physical execution operand.  Normal atoms are grouped
    by cumulative row count.  For one document whose largest non-oversize
    atom has ``M`` rows, cumulative endpoints are partitioned into intervals
    of width ``capacity - M + 1``.  An interval can begin inside at most one
    atom, so every resulting normal cover contains at most ``capacity`` rows
    without a host-side greedy loop.  An indivisible atom larger than the
    requested capacity remains one cover and therefore reports its actual
    high-water row count rather than losing coefficient rows.
    """

    atomic_row_counts = atoms.cover_offsets.diff()
    atomic_documents = atoms.original_document_ids
    atomic_count = atomic_row_counts.shape[0]
    document_count = atoms.document_cover_offsets.shape[0] - 1
    capacity = atomic_row_counts.new_tensor(physical_row_capacity)
    oversize = atomic_row_counts > capacity
    normal_row_counts = torch.where(
        oversize,
        torch.zeros_like(atomic_row_counts),
        atomic_row_counts,
    )
    document_normal_high_water = normal_row_counts.new_zeros(
        document_count
    ).scatter_reduce(
        0,
        atomic_documents,
        normal_row_counts,
        reduce="amax",
        include_self=True,
    )
    document_starts = torch.cat(
        (
            torch.ones_like(atomic_documents[:1], dtype=torch.bool),
            atomic_documents[1:].ne(atomic_documents[:-1]),
        )
    )
    preceding_oversize = torch.cat(
        (oversize.new_zeros(1), oversize[:-1])
    )
    segment_starts = document_starts | oversize | preceding_oversize
    cumulative_rows = atomic_row_counts.cumsum(0)
    preceding_rows_at_segment_start = torch.where(
        segment_starts,
        cumulative_rows - atomic_row_counts,
        torch.zeros_like(cumulative_rows),
    ).cummax(0).values
    segment_cumulative_rows = cumulative_rows - preceding_rows_at_segment_start
    guaranteed_interval_width = (
        capacity - document_normal_high_water.clamp_min(1) + 1
    )
    local_group_ordinals = torch.div(
        segment_cumulative_rows.clamp_min(1) - 1,
        guaranteed_interval_width.index_select(0, atomic_documents),
        rounding_mode="floor",
    )
    group_starts_mask = segment_starts | torch.cat(
        (
            segment_starts.new_ones(1),
            local_group_ordinals[1:].ne(local_group_ordinals[:-1]),
        )
    )
    group_starts = torch.nonzero(group_starts_mask).flatten()
    group_stops = torch.cat(
        (group_starts[1:], group_starts.new_tensor((atomic_count,)))
    )
    group_documents = atomic_documents.index_select(0, group_starts)
    return PackedBasisDocumentCovers(
        row_positions=atoms.row_positions,
        complete_row_identities=atoms.complete_row_identities,
        cover_offsets=_grouped_ragged_offsets(
            atoms.cover_offsets,
            group_starts,
            group_stops,
        ),
        coefficient_node_positions=atoms.coefficient_node_positions,
        coefficient_node_offsets=_grouped_ragged_offsets(
            atoms.coefficient_node_offsets,
            group_starts,
            group_stops,
        ),
        root_span_positions=atoms.root_span_positions,
        root_span_offsets=_grouped_ragged_offsets(
            atoms.root_span_offsets,
            group_starts,
            group_stops,
        ),
        context_node_positions=atoms.context_node_positions,
        context_node_offsets=_grouped_ragged_offsets(
            atoms.context_node_offsets,
            group_starts,
            group_stops,
        ),
        owned_edge_positions=atoms.owned_edge_positions,
        owned_edge_offsets=_grouped_ragged_offsets(
            atoms.owned_edge_offsets,
            group_starts,
            group_stops,
        ),
        owned_geometry_row_positions=atoms.owned_geometry_row_positions,
        owned_geometry_row_offsets=_grouped_ragged_offsets(
            atoms.owned_geometry_row_offsets,
            group_starts,
            group_stops,
        ),
        original_document_ids=group_documents,
        document_cover_offsets=exclusive_prefix_offsets(
            torch.bincount(group_documents, minlength=document_count)
        ),
    )


def basis_document_cover_high_water_rows(
    covers: PackedBasisDocumentCovers,
) -> torch.Tensor:
    """Return the actual physical row high-water, including oversize atoms."""

    return torch.cat(
        (covers.cover_offsets.diff(), covers.cover_offsets.new_zeros(1))
    ).max()


def sum_basis_cover_values_by_document(
    values: torch.Tensor,
    covers: PackedBasisDocumentCovers,
) -> torch.Tensor:
    """Aggregate one cover-aligned metric relation to original documents."""

    output = values.new_zeros(
        (covers.document_cover_offsets.shape[0] - 1, *values.shape[1:])
    )
    return output.index_add(0, covers.original_document_ids, values)


__all__ = [
    "PackedBasisDocumentCovers",
    "basis_document_cover_high_water_rows",
    "coefficient_node_basis_document_covers",
    "group_basis_document_covers",
    "sum_basis_cover_values_by_document",
]
