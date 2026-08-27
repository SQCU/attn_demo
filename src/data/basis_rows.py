"""Literal compact coefficient rows shared by every selected task basis."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .product_refinement import ProductRefinementIndex


class PackedBasisRows(NamedTuple):
    """One ragged coefficient relation at the neural model boundary.

    ``values`` stores only the source coefficient's scalar coordinates.
    ``valid_counts`` names the meaningful prefix when documents have different
    channel counts.  Zero-extension to model rank belongs exclusively to the
    shared coefficient embedding; it is not source storage, a learned type,
    channel table, orientation pack, or task axis.  Addresses remain explicit
    and are never inferred by the model from values or width.
    ``complete_row_positions`` retains each selected row's ordinal in its
    source-authored complete relation. It is alignment storage, not a token,
    task address, refinement coordinate, or neural input.
    """

    values: torch.Tensor
    addresses: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor
    refinement_node_positions: torch.Tensor
    complete_row_positions: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor


class BasisRejectionPolicy(NamedTuple):
    """Two sampled coordinates inside one declared intrinsic graph envelope."""

    name: str
    critical_epsilon: float
    child_logit_tail_mass: float


class PackedBasisGraphField(NamedTuple):
    """One ragged field evaluated on source-authored refinement coordinates.

    ``field_node_positions`` aligns field rows with nodes in ``index``.  For
    epsilon-ZTC fields these are exactly the child nodes in the present CSR
    edge relation.  Missing logical children have no row or target.
    """

    values: torch.Tensor
    index: ProductRefinementIndex
    field_node_positions: torch.Tensor


def basis_graph_field_document_relation(
    field: PackedBasisGraphField,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive field-row document ownership from the sole root authority."""

    roots = field.index.node_root_span_positions.index_select(
        0,
        field.field_node_positions,
    )
    documents = field.index.root_spans.document_ids.index_select(0, roots)
    document_count = field.index.root_spans.document_offsets.shape[0] - 1
    counts = torch.bincount(documents, minlength=document_count)
    return documents, torch.cat((counts.new_zeros(1), counts.cumsum(0)))


class PackedBasisLayout(NamedTuple):
    """Source-authored body relation carried beside encoded latent rows.

    Metadata reconstruction may verify this relation but never infer, replace,
    or reorder it.  The shared decoder unembeds into these exact rows.
    """

    addresses: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor
    refinement_node_positions: torch.Tensor
    complete_row_positions: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    normalization_scales: torch.Tensor


class BasisLayoutValueJoin(NamedTuple):
    """Target-aligned values beside source rows outside that target."""

    target_values: torch.Tensor
    unmatched_source_positions: torch.Tensor


def align_basis_values_by_complete_row_identity(
    source_values: torch.Tensor,
    source_complete_row_positions: torch.Tensor,
    target_complete_row_positions: torch.Tensor,
) -> torch.Tensor:
    """Join values through stable source-authored complete-row identities."""

    values = source_values.new_zeros(
        target_complete_row_positions.shape[0],
        source_values.shape[1],
    )
    target_identities, target_order = torch.sort(
        target_complete_row_positions
    )
    insertion = torch.searchsorted(
        target_identities,
        source_complete_row_positions,
    )
    searchable = torch.cat(
        (target_identities, target_identities.new_full((1,), -1))
    )
    matched = searchable.index_select(
        0,
        insertion.clamp_max(target_identities.shape[0]),
    ).eq(source_complete_row_positions)
    source_positions = torch.nonzero(matched).flatten()
    target_positions = target_order.index_select(
        0,
        insertion.index_select(0, source_positions),
    )
    values.index_copy_(
        0,
        target_positions,
        source_values.index_select(0, source_positions),
    )
    return values


def align_basis_layout_values(
    source_values: torch.Tensor,
    source_layout: PackedBasisLayout,
    target_layout: PackedBasisLayout,
) -> torch.Tensor:
    """Align one covered subset through its stable complete-row identity."""

    return align_basis_values_by_complete_row_identity(
        source_values,
        source_layout.complete_row_positions,
        target_layout.complete_row_positions,
    )


def join_basis_layout_values(
    source_values: torch.Tensor,
    source_layout: PackedBasisLayout,
    target_layout: PackedBasisLayout,
) -> BasisLayoutValueJoin:
    """Join a bounded target subset while retaining context-only source rows.

    Complete-row identities are stable source authority.  A source row absent
    from the physical target is decoder context, not a request to index a
    nonexistent target position and not an all-zero target row.
    """

    target_identities, target_order = torch.sort(
        target_layout.complete_row_positions
    )
    insertion = torch.searchsorted(
        target_identities,
        source_layout.complete_row_positions,
    )
    safe_insertion = insertion.clamp_max(target_identities.shape[0])
    searchable = torch.cat(
        (
            target_identities,
            target_identities.new_full((1,), -1),
        )
    )
    matched = searchable.index_select(0, safe_insertion).eq(
        source_layout.complete_row_positions
    )
    matched_source_positions = torch.nonzero(matched).flatten()
    matched_target_positions = target_order.index_select(
        0,
        insertion.index_select(0, matched_source_positions),
    )
    target_values = source_values.new_zeros(
        target_layout.addresses.shape[0],
        source_values.shape[1],
    )
    target_values.index_copy_(
        0,
        matched_target_positions,
        source_values.index_select(0, matched_source_positions),
    )
    return BasisLayoutValueJoin(
        target_values=target_values,
        unmatched_source_positions=torch.nonzero(~matched).flatten(),
    )


def expand_basis_layout_values(
    source_values: torch.Tensor,
    source_layout: PackedBasisLayout,
    complete_layout: PackedBasisLayout,
) -> torch.Tensor:
    """Scatter a selected subset directly into its complete row relation."""

    values = source_values.new_zeros(
        complete_layout.addresses.shape[0],
        source_values.shape[1],
    )
    values.index_copy_(
        0,
        source_layout.complete_row_positions,
        source_values,
    )
    return values


def align_basis_rows(
    source: PackedBasisRows,
    layout: PackedBasisLayout,
) -> PackedBasisRows:
    """Join coefficient values to recovered basis coordinates by exact relation."""

    source_layout = PackedBasisLayout(
        addresses=source.addresses,
        root_span_positions=source.root_span_positions,
        refinement_stages=source.refinement_stages,
        refinement_node_positions=source.refinement_node_positions,
        complete_row_positions=source.complete_row_positions,
        valid_counts=source.valid_counts,
        document_ids=source.document_ids,
        document_offsets=source.document_offsets,
        normalization_scales=layout.normalization_scales,
    )
    values = align_basis_layout_values(source.values, source_layout, layout)
    return PackedBasisRows(
        values=values,
        addresses=layout.addresses,
        root_span_positions=layout.root_span_positions,
        refinement_stages=layout.refinement_stages,
        refinement_node_positions=layout.refinement_node_positions,
        complete_row_positions=layout.complete_row_positions,
        valid_counts=layout.valid_counts,
        document_ids=layout.document_ids,
        document_offsets=layout.document_offsets,
    )


def align_basis_rows_to_target(
    source: PackedBasisRows,
    target: PackedBasisRows,
) -> PackedBasisRows:
    """Join reanalyzed values onto one exact target coordinate authority."""

    return PackedBasisRows(
        values=align_basis_values_by_complete_row_identity(
            source.values,
            source.complete_row_positions,
            target.complete_row_positions,
        ),
        addresses=target.addresses,
        root_span_positions=target.root_span_positions,
        refinement_stages=target.refinement_stages,
        refinement_node_positions=target.refinement_node_positions,
        complete_row_positions=target.complete_row_positions,
        valid_counts=target.valid_counts,
        document_ids=target.document_ids,
        document_offsets=target.document_offsets,
    )


class BasisRefinementSelection(NamedTuple):
    """One accepted frontier and its pre-read subtree suppression relation.

    Descendant node and coefficient intervals are entrywise aligned and share
    ``rejected_descendant_frontier_offsets`` as the rejected-edge framing.
    """

    node_positions: torch.Tensor
    coefficient_positions: torch.Tensor
    accepted_edge_positions: torch.Tensor
    rejected_edge_positions: torch.Tensor
    rejected_descendant_frontier_stages: torch.Tensor
    rejected_descendant_frontier_starts: torch.Tensor
    rejected_descendant_frontier_stops: torch.Tensor
    rejected_descendant_frontier_offsets: torch.Tensor
    rejected_descendant_coefficient_starts: torch.Tensor
    rejected_descendant_coefficient_stops: torch.Tensor


class PackedBasisRefinementGraph(NamedTuple):
    """One explicit prefix-closed forest over coefficient rows.

    ``index`` owns every structural relation.  In particular, coefficient rows
    align through ``index.coefficient_node_positions``; connector-only nodes
    remain possible without inventing a coefficient value for them.  A graph
    contains no scalar packed path, fixed arity, child-slot table, or successor
    bitmask.
    """

    index: ProductRefinementIndex
    node_mandatory: torch.Tensor
    critical_log_epsilon: torch.Tensor
    child_log_priority: torch.Tensor


__all__ = [
    "BasisLayoutValueJoin",
    "PackedBasisGraphField",
    "PackedBasisLayout",
    "PackedBasisRefinementGraph",
    "PackedBasisRows",
    "BasisRejectionPolicy",
    "BasisRefinementSelection",
    "align_basis_layout_values",
    "align_basis_values_by_complete_row_identity",
    "align_basis_rows",
    "align_basis_rows_to_target",
    "basis_graph_field_document_relation",
    "expand_basis_layout_values",
    "join_basis_layout_values",
]
