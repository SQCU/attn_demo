"""Literal compact coefficient rows shared by every selected task basis."""

from __future__ import annotations

from typing import NamedTuple

import torch

from typing import TYPE_CHECKING

from .product_refinement import ProductRefinementIndex

match TYPE_CHECKING:
    case True:
        # Annotation-only edge (postponed annotations): the runtime import
        # direction is preconditioning -> online -> basis_rows, so this
        # type reference must not create the reverse runtime edge.
        from .coefficient_population_preconditioning import (
            PackedCoefficientPopulationSigma,
        )
    case False:
        pass


COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID = 0
REFINED_BASIS_ROW_PROJECTION_FAMILY_ID = 1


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


def live_scalar_mask(
    values: torch.Tensor,
    live_scalar_counts: torch.Tensor,
) -> torch.Tensor:
    """Per-row Boolean lane mask: lane < that row's live scalar count."""

    return (
        torch.arange(
            values.shape[1],
            dtype=torch.int64,
            device=values.device,
        )[None, :]
        < live_scalar_counts[:, None]
    )


def live_row_energy(
    values: torch.Tensor,
    live_scalar_counts: torch.Tensor,
) -> torch.Tensor:
    """Summed squared value mass over each row's live scalar lanes."""

    return (
        values.to(torch.float32).square()
        * live_scalar_mask(values, live_scalar_counts).to(torch.float32)
    ).sum(1)


def document_coefficient_row_l2_rms(
    row_energy: torch.Tensor,
    document_ids: torch.Tensor,
    document_count: int,
    row_counts: torch.Tensor,
) -> torch.Tensor:
    """THE ``document_coefficient_row_l2_rms_v1`` law: sqrt(sum E / rows)."""

    energy = torch.zeros(
        document_count,
        dtype=torch.float32,
        device=row_energy.device,
    ).index_add(0, document_ids, row_energy.to(torch.float32))
    return torch.sqrt(
        energy / row_counts.to(torch.float32).clamp_min(1.0)
    ).clamp_min(torch.finfo(torch.float32).tiny)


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
    """Coefficient body relation plus shared model-boundary operands.

    Coefficient coordinates and identities remain source-authored. Projection
    family is derived solely from their graph stage at the shared packet
    boundary, while population-sigma positions bind source-declared statistical
    coordinates. Metadata reconstruction may verify this relation but never
    infer, replace, or reorder it. The shared decoder unembeds into these exact
    rows.
    """

    addresses: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor
    refinement_node_positions: torch.Tensor
    complete_row_positions: torch.Tensor
    valid_counts: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    projection_family_ids: torch.Tensor
    population_sigma_positions: torch.Tensor
    population_sigma: PackedCoefficientPopulationSigma


def coefficient_row_projection_family_ids(
    rows: PackedBasisRows,
) -> torch.Tensor:
    """Scatter the admitted coarse/refined affine pair by graph stage."""

    return torch.where(
        rows.refinement_stages.eq(0),
        rows.refinement_stages.new_full(
            rows.refinement_stages.shape,
            COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID,
        ),
        rows.refinement_stages.new_full(
            rows.refinement_stages.shape,
            REFINED_BASIS_ROW_PROJECTION_FAMILY_ID,
        ),
    )


def select_basis_layout_rows(
    complete_layout: PackedBasisLayout,
    rows: PackedBasisRows,
) -> PackedBasisLayout:
    """Select row operands through stable complete-row positions.

    Projection family and population-sigma position are explicit columns of
    the already lowered complete relation. Conditioning-row selection
    transports both with coefficient identity and reuses the compact
    population table verbatim. The packet boundary, not this selection, has
    already derived projection family from graph stage and bound population
    coordinates from the source declaration.
    """

    positions = rows.complete_row_positions
    return PackedBasisLayout(
        addresses=rows.addresses,
        root_span_positions=rows.root_span_positions,
        refinement_stages=rows.refinement_stages,
        refinement_node_positions=rows.refinement_node_positions,
        complete_row_positions=rows.complete_row_positions,
        valid_counts=rows.valid_counts,
        document_ids=rows.document_ids,
        document_offsets=rows.document_offsets,
        projection_family_ids=(
            complete_layout.projection_family_ids.index_select(0, positions)
        ),
        population_sigma_positions=(
            complete_layout.population_sigma_positions.index_select(
                0,
                positions,
            )
        ),
        population_sigma=complete_layout.population_sigma,
    )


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
    """Align one selected subset through its stable complete-row identity."""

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

    values = align_basis_values_by_complete_row_identity(
        source.values,
        source.complete_row_positions,
        layout.complete_row_positions,
    )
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
    "COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID",
    "PackedBasisGraphField",
    "PackedBasisLayout",
    "PackedBasisRefinementGraph",
    "PackedBasisRows",
    "BasisRejectionPolicy",
    "BasisRefinementSelection",
    "REFINED_BASIS_ROW_PROJECTION_FAMILY_ID",
    "align_basis_layout_values",
    "align_basis_values_by_complete_row_identity",
    "align_basis_rows",
    "document_coefficient_row_l2_rms",
    "live_row_energy",
    "live_scalar_mask",
    "basis_graph_field_document_relation",
    "coefficient_row_projection_family_ids",
    "expand_basis_layout_values",
    "join_basis_layout_values",
    "select_basis_layout_rows",
]
