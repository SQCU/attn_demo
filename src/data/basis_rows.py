"""Literal compact coefficient rows shared by every selected task basis."""

from __future__ import annotations

from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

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
    rows. ``complete_row_positions`` is the immutable document-local source
    ordinal; ``complete_row_storage_positions`` is the distinct packed physical
    position used only for storage gathers and scatters.
    """

    addresses: torch.Tensor
    root_span_positions: torch.Tensor
    refinement_stages: torch.Tensor
    refinement_node_positions: torch.Tensor
    complete_row_positions: torch.Tensor
    complete_row_storage_positions: torch.Tensor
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

    positions = basis_complete_row_storage_positions(
        complete_layout,
        rows.document_ids,
        rows.complete_row_positions,
    )
    return PackedBasisLayout(
        addresses=rows.addresses,
        root_span_positions=rows.root_span_positions,
        refinement_stages=rows.refinement_stages,
        refinement_node_positions=rows.refinement_node_positions,
        complete_row_positions=rows.complete_row_positions,
        complete_row_storage_positions=positions,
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


class BasisCompleteRowIdentityJoin(NamedTuple):
    """Matched positions for the ``(document, local ordinal)`` identity."""

    matched_source_positions: torch.Tensor
    matched_target_positions: torch.Tensor
    unmatched_source_positions: torch.Tensor


def basis_complete_row_storage_positions(
    complete_layout: PackedBasisLayout,
    document_ids: torch.Tensor,
    complete_row_positions: torch.Tensor,
) -> torch.Tensor:
    """Resolve local ordinals into the layout's distinct storage namespace."""

    layout_positions = complete_layout.document_offsets.index_select(
        0,
        document_ids,
    ) + complete_row_positions
    return complete_layout.complete_row_storage_positions.index_select(
        0,
        layout_positions,
    )


def join_basis_complete_row_identity_positions(
    source_document_ids: torch.Tensor,
    source_complete_row_positions: torch.Tensor,
    target_document_ids: torch.Tensor,
    target_complete_row_positions: torch.Tensor,
) -> BasisCompleteRowIdentityJoin:
    """Join compact rows without globalizing their document-local ordinals."""

    target_count = target_document_ids.shape[0]
    identities = torch.cat(
        (
            torch.stack(
                (target_document_ids, target_complete_row_positions),
                dim=1,
            ),
            torch.stack(
                (source_document_ids, source_complete_row_positions),
                dim=1,
            ),
        )
    )
    unique_identities, inverse = torch.unique(
        identities,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    target_identity_positions = inverse[:target_count]
    source_identity_positions = inverse[target_count:]
    target_positions_by_identity = target_document_ids.new_full(
        (unique_identities.shape[0],),
        -1,
    )
    target_positions_by_identity.index_copy_(
        0,
        target_identity_positions,
        torch.arange(
            target_count,
            dtype=torch.int64,
            device=target_document_ids.device,
        ),
    )
    source_target_positions = target_positions_by_identity.index_select(
        0,
        source_identity_positions,
    )
    matched = source_target_positions.ge(0)
    return BasisCompleteRowIdentityJoin(
        matched_source_positions=torch.nonzero(matched).flatten(),
        matched_target_positions=source_target_positions[matched],
        unmatched_source_positions=torch.nonzero(~matched).flatten(),
    )


def align_basis_values_by_complete_row_identity(
    source_values: torch.Tensor,
    source_document_ids: torch.Tensor,
    source_complete_row_positions: torch.Tensor,
    target_document_ids: torch.Tensor,
    target_complete_row_positions: torch.Tensor,
) -> torch.Tensor:
    """Join values through stable document-local complete-row identities."""

    values = source_values.new_zeros(
        target_complete_row_positions.shape[0],
        source_values.shape[1],
    )
    identity_join = join_basis_complete_row_identity_positions(
        source_document_ids,
        source_complete_row_positions,
        target_document_ids,
        target_complete_row_positions,
    )
    values.index_copy_(
        0,
        identity_join.matched_target_positions,
        source_values.index_select(
            0,
            identity_join.matched_source_positions,
        ),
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
        source_layout.document_ids,
        source_layout.complete_row_positions,
        target_layout.document_ids,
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

    identity_join = join_basis_complete_row_identity_positions(
        source_layout.document_ids,
        source_layout.complete_row_positions,
        target_layout.document_ids,
        target_layout.complete_row_positions,
    )
    target_values = source_values.new_zeros(
        target_layout.addresses.shape[0],
        source_values.shape[1],
    )
    target_values.index_copy_(
        0,
        identity_join.matched_target_positions,
        source_values.index_select(
            0,
            identity_join.matched_source_positions,
        ),
    )
    return BasisLayoutValueJoin(
        target_values=target_values,
        unmatched_source_positions=identity_join.unmatched_source_positions,
    )


def expand_basis_layout_values(
    source_values: torch.Tensor,
    source_layout: PackedBasisLayout,
    complete_layout: PackedBasisLayout,
) -> torch.Tensor:
    """Scatter a selected subset through its packed physical row positions."""

    values = source_values.new_zeros(
        complete_layout.addresses.shape[0],
        source_values.shape[1],
    )
    values.index_copy_(
        0,
        source_layout.complete_row_storage_positions,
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
        source.document_ids,
        source.complete_row_positions,
        layout.document_ids,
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
    """One accepted frontier and its downstream subtree suppression relation.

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


class CompleteTaskBasisDocuments(NamedTuple):
    """One source-independent complete coefficient analysis relation."""

    rows: PackedBasisRows
    geometry: PackedIntegerDescriptorRows
    intrinsic_graph: PackedBasisRefinementGraph
    address_column_counts: torch.Tensor
    coefficient_counts: torch.Tensor
    coefficient_energy: torch.Tensor
    support_rms: torch.Tensor


class SelectedTaskBasisDocuments(NamedTuple):
    """One source-independent complete target and realized conditioning relation."""

    rows: PackedBasisRows
    complete: CompleteTaskBasisDocuments
    geometry: PackedIntegerDescriptorRows
    realized_graph: PackedBasisRefinementGraph
    retained_coefficient_energy: torch.Tensor


class PackedBasisRateObservations(NamedTuple):
    """One structural observation slot per packet document.

    ``observed`` selects the document slots containing a swept outcome. The
    aligned dense relation makes duplicate document observations
    unrepresentable and removes document-id search joins from the estimator.
    """

    observed: torch.Tensor
    sampled_log_epsilon: torch.Tensor


class RealizedTaskBasisSelectionRateReceipt(NamedTuple):
    """Document-aligned selection realization and intrinsic rate coordinate."""

    coefficient_row_budgets: torch.Tensor
    achieved_conditioning_rows: torch.Tensor
    mandatory_row_floor: torch.Tensor
    rate_observations: PackedBasisRateObservations
    achieved_intrinsic_rows: torch.Tensor


__all__ = [
    "BasisCompleteRowIdentityJoin",
    "BasisLayoutValueJoin",
    "COARSEST_BASIS_ROW_PROJECTION_FAMILY_ID",
    "PackedBasisGraphField",
    "PackedBasisLayout",
    "PackedBasisRefinementGraph",
    "PackedBasisRows",
    "PackedBasisRateObservations",
    "BasisRefinementSelection",
    "CompleteTaskBasisDocuments",
    "REFINED_BASIS_ROW_PROJECTION_FAMILY_ID",
    "RealizedTaskBasisSelectionRateReceipt",
    "SelectedTaskBasisDocuments",
    "align_basis_layout_values",
    "align_basis_values_by_complete_row_identity",
    "align_basis_rows",
    "document_coefficient_row_l2_rms",
    "live_row_energy",
    "live_scalar_mask",
    "basis_graph_field_document_relation",
    "basis_complete_row_storage_positions",
    "coefficient_row_projection_family_ids",
    "expand_basis_layout_values",
    "join_basis_layout_values",
    "join_basis_complete_row_identity_positions",
    "select_basis_layout_rows",
]
