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
    """

    values: torch.Tensor
    addresses: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor
    refinement_node_positions: torch.Tensor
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
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    normalization_scales: torch.Tensor


def align_basis_rows(
    source: PackedBasisRows,
    layout: PackedBasisLayout,
) -> PackedBasisRows:
    """Join coefficient values to recovered basis coordinates by exact relation."""

    values = source.values.new_zeros(
        layout.addresses.shape[0],
        source.values.shape[1],
    )
    document_count = layout.document_offsets.shape[0] - 1
    for document in range(document_count):
        source_begin = source.document_offsets[document]
        source_end = source.document_offsets[document + 1]
        output_begin = layout.document_offsets[document]
        output_end = layout.document_offsets[document + 1]
        source_addresses = torch.cat(
            (
                source.root_span_positions[source_begin:source_end, None],
                source.addresses[source_begin:source_end],
            ),
            dim=1,
        )
        output_addresses = torch.cat(
            (
                layout.root_span_positions[output_begin:output_end, None],
                layout.addresses[output_begin:output_end],
            ),
            dim=1,
        )
        combined = torch.cat((source_addresses, output_addresses), dim=0)
        _, groups = torch.unique(
            combined,
            dim=0,
            sorted=True,
            return_inverse=True,
        )
        source_groups = groups[: source_addresses.shape[0]]
        output_groups = groups[source_addresses.shape[0] :]
        group_count = int(
            torch.cat((groups, groups.new_zeros(1))).max().to("cpu")
        ) + 1
        source_positions = torch.full(
            (group_count,),
            -1,
            dtype=torch.int64,
            device=source.values.device,
        )
        source_positions.scatter_(
            0,
            source_groups,
            torch.arange(source_groups.shape[0], device=source.values.device),
        )
        positions = source_positions.index_select(0, output_groups)
        present = positions >= 0
        gathered = source.values[source_begin:source_end].index_select(
            0,
            positions.clamp_min(0),
        )
        values[output_begin:output_end] = torch.where(
            present[:, None],
            gathered,
            torch.zeros_like(gathered),
        )
    return PackedBasisRows(
        values=values,
        addresses=layout.addresses,
        root_span_positions=layout.root_span_positions,
        refinement_stages=layout.refinement_stages,
        refinement_node_positions=layout.refinement_node_positions,
        valid_counts=layout.valid_counts,
        document_ids=layout.document_ids,
        document_offsets=layout.document_offsets,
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


__all__ = [
    "PackedBasisGraphField",
    "PackedBasisLayout",
    "PackedBasisRefinementGraph",
    "PackedBasisRows",
    "BasisRejectionPolicy",
    "BasisRefinementSelection",
    "align_basis_rows",
    "basis_graph_field_document_relation",
]
