"""Physical cover targets and exhaustive reconstruction stitching."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .basis_document_covers import PackedBasisDocumentCovers
from .basis_rows import (
    PackedBasisGraphField,
    PackedBasisLayout,
    PackedBasisRows,
    basis_graph_field_document_relation,
    select_basis_layout_rows,
)
from .model_tensor_packets import (
    BasisEncoderTensorPacket,
    BasisPacketCoverOwnership,
)
from .coefficient_population_preconditioning import (
    coefficient_population_sigmas,
    precondition_coefficient_values,
)
from .product_refinement import (
    ProductRefinementIndex,
    reindex_product_refinement,
)
from .task_basis_cover_schedule import BasisDocumentCoverCursor
from .task_basis_types import PreparedTaskBasisAutoencoding
from .task_metric_relation import basis_coefficient_union, sum_by


class PackedTaskBasisCoverSelection(NamedTuple):
    """Physical visits joined to untouched original-document authority.

    ``covered_complete_row_identities`` contains stable source-authored
    coefficient-row identities, not graph-node positions or transient tensor
    offsets.  Multiple task addresses occupying one refinement node therefore
    remain distinct rows.  None of these values are sequence tokens or model
    dispatch operands.
    """

    original_document_ids: torch.Tensor
    original_source_identities: torch.Tensor
    visit_ordinals: torch.Tensor
    cover_ordinals: torch.Tensor
    cover_counts: torch.Tensor
    covered_complete_row_positions: torch.Tensor
    covered_complete_row_identities: torch.Tensor
    covered_complete_row_offsets: torch.Tensor
    original_complete_row_counts: torch.Tensor
    original_complete_scalar_counts: torch.Tensor
    original_selected_scalar_counts: torch.Tensor


class PackedTaskBasisCoverOwnership(NamedTuple):
    """Explicit context and disjoint loss ownership for selected cover atoms."""

    cover_positions: torch.Tensor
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


class PreparedTaskBasisCoverTargets(NamedTuple):
    """One full prepared source result beside its exact physical target rows."""

    full: PreparedTaskBasisAutoencoding
    selection: PackedTaskBasisCoverSelection
    ownership: PackedTaskBasisCoverOwnership
    covered_complete_rows: PackedBasisRows


class TaskBasisCoverOutput(NamedTuple):
    """One decoder result aligned with one packed physical cover selection."""

    selection: PackedTaskBasisCoverSelection
    rows: PackedBasisRows


class TaskBasisCoverReceiptRelation(NamedTuple):
    """Unmaterialized values and receipts accumulated across a cover sweep.

    Full-document metric names are licensed only when every row receipt and
    every ragged cover-slot receipt equals one.  The receipt relations are
    retained instead of hiding missing or duplicate cover execution.  This
    product deliberately does not expose ``PackedBasisRows``: an arbitrary
    partial or duplicated collection is not a stitched complete document.
    """

    summed_values: torch.Tensor
    row_receipt_counts: torch.Tensor
    cover_receipt_counts: torch.Tensor
    document_cover_offsets: torch.Tensor
    original_source_identities: torch.Tensor


class TaskBasisSelectedAutoembeddingContribution(NamedTuple):
    """One cover's affine-pair loss beside its exact matched cardinalities.

    The objective contribution retains the complete selected-document
    denominator so disjoint covers compose into the configured document loss.
    The matched squared error and exact int64 cardinalities let the document
    sweep form one finite MSE only after all disjoint covers are accumulated.
    """

    normalized_objective_contribution: torch.Tensor
    matched_normalized_squared_error: torch.Tensor
    matched_row_counts: torch.Tensor
    matched_scalar_counts: torch.Tensor


def _exclusive_offsets(counts: torch.Tensor) -> torch.Tensor:
    return torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def _document_scalar_counts(
    rows: PackedBasisRows,
    document_count: int,
) -> torch.Tensor:
    return rows.valid_counts.new_zeros(document_count).index_add(
        0,
        rows.document_ids,
        rows.valid_counts,
    )


def _selected_cover_rows(
    covers: PackedBasisDocumentCovers,
    cover_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    row_counts = (
        covers.cover_offsets.index_select(0, cover_positions + 1)
        - covers.cover_offsets.index_select(0, cover_positions)
    )
    row_offsets = _exclusive_offsets(row_counts)
    output_documents = torch.repeat_interleave(
        torch.arange(
            cover_positions.shape[0],
            dtype=torch.int64,
            device=cover_positions.device,
        ),
        row_counts,
    )
    local_positions = (
        torch.arange(
            row_counts.sum(),
            dtype=torch.int64,
            device=cover_positions.device,
        )
        - row_offsets.index_select(0, output_documents)
    )
    packed_cover_positions = (
        covers.cover_offsets.index_select(
            0,
            cover_positions.index_select(0, output_documents),
        )
        + local_positions
    )
    return (
        covers.row_positions.index_select(0, packed_cover_positions),
        covers.complete_row_identities.index_select(
            0,
            packed_cover_positions,
        ),
        row_offsets,
    )


def _select_cover_ragged_rows(
    values: torch.Tensor,
    offsets: torch.Tensor,
    cover_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    row_counts = offsets.diff().index_select(0, cover_positions)
    output_offsets = _exclusive_offsets(row_counts)
    output_documents = torch.repeat_interleave(
        torch.arange(
            cover_positions.shape[0],
            dtype=torch.int64,
            device=cover_positions.device,
        ),
        row_counts,
    )
    local_positions = (
        torch.arange(
            row_counts.sum(),
            dtype=torch.int64,
            device=cover_positions.device,
        )
        - output_offsets.index_select(0, output_documents)
    )
    source_positions = (
        offsets.index_select(
            0,
            cover_positions.index_select(0, output_documents),
        )
        + local_positions
    )
    return values.index_select(0, source_positions), output_offsets


def select_task_basis_document_cover_ownership(
    covers: PackedBasisDocumentCovers,
    cover_positions: torch.Tensor,
) -> PackedTaskBasisCoverOwnership:
    """Gather only source-declared context and ownership for selected atoms."""

    coefficient_nodes, coefficient_node_offsets = _select_cover_ragged_rows(
        covers.coefficient_node_positions,
        covers.coefficient_node_offsets,
        cover_positions,
    )
    root_spans, root_span_offsets = _select_cover_ragged_rows(
        covers.root_span_positions,
        covers.root_span_offsets,
        cover_positions,
    )
    context_nodes, context_offsets = _select_cover_ragged_rows(
        covers.context_node_positions,
        covers.context_node_offsets,
        cover_positions,
    )
    owned_edges, owned_edge_offsets = _select_cover_ragged_rows(
        covers.owned_edge_positions,
        covers.owned_edge_offsets,
        cover_positions,
    )
    owned_geometry, owned_geometry_offsets = _select_cover_ragged_rows(
        covers.owned_geometry_row_positions,
        covers.owned_geometry_row_offsets,
        cover_positions,
    )
    return PackedTaskBasisCoverOwnership(
        cover_positions=cover_positions,
        coefficient_node_positions=coefficient_nodes,
        coefficient_node_offsets=coefficient_node_offsets,
        root_span_positions=root_spans,
        root_span_offsets=root_span_offsets,
        context_node_positions=context_nodes,
        context_node_offsets=context_offsets,
        owned_edge_positions=owned_edges,
        owned_edge_offsets=owned_edge_offsets,
        owned_geometry_row_positions=owned_geometry,
        owned_geometry_row_offsets=owned_geometry_offsets,
    )


def _covered_basis_rows(
    complete: PackedBasisRows,
    row_positions: torch.Tensor,
    row_offsets: torch.Tensor,
) -> PackedBasisRows:
    physical_document_ids = torch.repeat_interleave(
        torch.arange(
            row_offsets.shape[0] - 1,
            dtype=torch.int64,
            device=row_offsets.device,
        ),
        row_offsets.diff(),
    )
    return PackedBasisRows(
        values=complete.values.index_select(0, row_positions),
        addresses=complete.addresses.index_select(0, row_positions),
        root_span_positions=complete.root_span_positions.index_select(
            0,
            row_positions,
        ),
        refinement_stages=complete.refinement_stages.index_select(
            0,
            row_positions,
        ),
        refinement_node_positions=(
            complete.refinement_node_positions.index_select(0, row_positions)
        ),
        complete_row_positions=complete.complete_row_positions.index_select(
            0,
            row_positions,
        ),
        valid_counts=complete.valid_counts.index_select(0, row_positions),
        document_ids=physical_document_ids,
        document_offsets=row_offsets,
    )


def select_task_basis_document_cover_rows(
    complete: PackedBasisRows,
    selected: PackedBasisRows,
    covers: PackedBasisDocumentCovers,
    visits: tuple[BasisDocumentCoverCursor, ...],
) -> tuple[PackedBasisRows, PackedTaskBasisCoverSelection]:
    """Select one exact cover from every prepared original document.

    Selection changes only physical execution.  ``complete`` remains the
    scientific target relation, and the returned row identities retain the
    join needed to stitch that relation without inference from graph nodes.
    """

    document_count = complete.document_offsets.shape[0] - 1
    cover_ordinals = complete.document_offsets.new_tensor(
        tuple(visit.cover_ordinal for visit in visits)
    )
    all_cover_counts = covers.document_cover_offsets.diff()
    cover_positions = covers.document_cover_offsets[:-1] + cover_ordinals
    row_positions, row_identities, row_offsets = _selected_cover_rows(
        covers,
        cover_positions,
    )
    original_document_ids = covers.original_document_ids.index_select(
        0,
        cover_positions,
    )
    return (
        _covered_basis_rows(complete, row_positions, row_offsets),
        PackedTaskBasisCoverSelection(
            original_document_ids=original_document_ids,
            original_source_identities=complete.document_offsets.new_tensor(
                tuple(visit.source_identity for visit in visits)
            ),
            visit_ordinals=complete.document_offsets.new_tensor(
                tuple(visit.visit_ordinal for visit in visits)
            ),
            cover_ordinals=cover_ordinals,
            cover_counts=all_cover_counts.index_select(
                0,
                original_document_ids,
            ),
            covered_complete_row_positions=row_positions,
            covered_complete_row_identities=row_identities,
            covered_complete_row_offsets=row_offsets,
            original_complete_row_counts=(
                complete.document_offsets.diff().index_select(
                    0,
                    original_document_ids,
                )
            ),
            original_complete_scalar_counts=_document_scalar_counts(
                complete,
                document_count,
            ).index_select(0, original_document_ids),
            original_selected_scalar_counts=_document_scalar_counts(
                selected,
                document_count,
            ).index_select(0, original_document_ids),
        ),
    )


def prepare_task_basis_cover_targets(
    full: PreparedTaskBasisAutoencoding,
    complete: PackedBasisRows,
    covers: PackedBasisDocumentCovers,
    visits: tuple[BasisDocumentCoverCursor, ...],
) -> PreparedTaskBasisCoverTargets:
    """Retain full source authority beside one exact physical target cover."""

    covered_rows, selection = select_task_basis_document_cover_rows(
        complete,
        full.encoder.rows,
        covers,
        visits,
    )
    return PreparedTaskBasisCoverTargets(
        full=full,
        selection=selection,
        ownership=select_task_basis_document_cover_ownership(
            covers,
            covers.document_cover_offsets[:-1]
            + selection.cover_ordinals,
        ),
        covered_complete_rows=covered_rows,
    )


def _ancestor_closed_node_positions(
    index: ProductRefinementIndex,
    seed_positions: torch.Tensor,
) -> torch.Tensor:
    """Retain explicit causal ancestors without deriving a source kind."""

    positions = torch.unique(seed_positions, sorted=True)
    frontier = positions
    maximum_stage = int(
        torch.cat((index.node_stages, index.node_stages.new_zeros(1)))
        .max()
        .to("cpu")
    )
    for _ in range(maximum_stage):
        parents = index.parent_positions.index_select(0, frontier)
        frontier = parents[parents >= 0]
        positions = torch.unique(torch.cat((positions, frontier)), sorted=True)
    return positions


def _ragged_range_positions(
    starts: torch.Tensor,
    stops: torch.Tensor,
) -> torch.Tensor:
    counts = stops - starts
    rows = torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=counts.device,
        ),
        counts,
    )
    offsets = _exclusive_offsets(counts)
    local = (
        torch.arange(rows.shape[0], dtype=torch.int64, device=rows.device)
        - offsets.index_select(0, rows)
    )
    return starts.index_select(0, rows) + local


def _local_edge_positions(
    index: ProductRefinementIndex,
    causal_node_positions: torch.Tensor,
) -> torch.Tensor:
    candidate_positions = _ragged_range_positions(
        index.child_offsets.index_select(0, causal_node_positions),
        index.child_offsets.index_select(0, causal_node_positions + 1),
    )
    candidate_children = index.child_positions.index_select(
        0,
        candidate_positions,
    )
    insertion = torch.searchsorted(causal_node_positions, candidate_children)
    searchable = torch.cat(
        (causal_node_positions, causal_node_positions.new_full((1,), -1))
    )
    present = searchable.index_select(
        0,
        insertion.clamp_max(causal_node_positions.shape[0]),
    ).eq(candidate_children)
    return candidate_positions[present]


def _basis_rows_at_positions(
    rows: PackedBasisRows,
    row_positions: torch.Tensor,
    causal_node_positions: torch.Tensor,
    document_count: int,
) -> PackedBasisRows:
    documents = rows.document_ids.index_select(0, row_positions)
    return PackedBasisRows(
        values=rows.values.index_select(0, row_positions),
        addresses=rows.addresses.index_select(0, row_positions),
        root_span_positions=rows.root_span_positions.index_select(
            0,
            row_positions,
        ),
        refinement_stages=rows.refinement_stages.index_select(
            0,
            row_positions,
        ),
        refinement_node_positions=torch.searchsorted(
            causal_node_positions,
            rows.refinement_node_positions.index_select(0, row_positions),
        ),
        complete_row_positions=rows.complete_row_positions.index_select(
            0,
            row_positions,
        ),
        valid_counts=rows.valid_counts.index_select(0, row_positions),
        document_ids=documents,
        document_offsets=_exclusive_offsets(
            torch.bincount(documents, minlength=document_count)
        ),
    )


def _conditioning_row_positions(
    rows: PackedBasisRows,
    causal_node_positions: torch.Tensor,
) -> torch.Tensor:
    nodes = rows.refinement_node_positions
    return _ragged_range_positions(
        torch.searchsorted(nodes, causal_node_positions),
        torch.searchsorted(nodes, causal_node_positions, right=True),
    )


def _cover_graph_field(
    field: PackedBasisGraphField,
    local_index: ProductRefinementIndex,
    original_edge_positions: torch.Tensor,
) -> PackedBasisGraphField:
    return PackedBasisGraphField(
        values=field.values.index_select(0, original_edge_positions),
        index=local_index,
        field_node_positions=local_index.child_positions,
    )


def task_basis_cover_encoder_packet(
    prepared: PreparedTaskBasisCoverTargets,
    physical_row_capacity: int,
) -> BasisEncoderTensorPacket:
    """Lower one physical cover visit without changing scientific authority.

    Every visit transmits the complete literal metadata-img header.  Geometry
    loss ownership remains disjoint through ``metadata_owned_*``; it does not
    turn the transmitted source records into a partial header.
    """

    full = prepared.full.encoder
    full_ownership = full.cover_ownership
    full_index = full.intrinsic_sparsity.index
    owned_children = full_index.child_positions.index_select(
        0,
        prepared.ownership.owned_edge_positions,
    )
    causal_nodes = _ancestor_closed_node_positions(
        full_index,
        torch.cat(
            (prepared.ownership.context_node_positions, owned_children)
        ),
    )
    local_index = reindex_product_refinement(full_index, causal_nodes)
    original_edge_positions = _local_edge_positions(
        full_index,
        causal_nodes,
    )
    conditioning_positions = _conditioning_row_positions(
        full.rows,
        causal_nodes,
    )
    document_count = full.rows.document_offsets.shape[0] - 1
    rows = _basis_rows_at_positions(
        full.rows,
        conditioning_positions,
        causal_nodes,
        document_count,
    )
    covered_positions = torch.arange(
        prepared.covered_complete_rows.values.shape[0],
        dtype=torch.int64,
        device=prepared.covered_complete_rows.values.device,
    )
    covered_rows = _basis_rows_at_positions(
        prepared.covered_complete_rows,
        covered_positions,
        causal_nodes,
        document_count,
    )
    owned_local_fields = torch.searchsorted(
        original_edge_positions,
        prepared.ownership.owned_edge_positions,
    )
    local_children = local_index.child_positions.index_select(
        0,
        owned_local_fields,
    )
    owned_full_parents = full_index.parent_positions.index_select(
        0,
        owned_children,
    )
    owned_complete_sibling_ordinals = (
        prepared.ownership.owned_edge_positions
        - full_index.child_offsets.index_select(0, owned_full_parents)
    )
    _, complete_edge_document_offsets = basis_graph_field_document_relation(
        full.intrinsic_sparsity
    )
    return BasisEncoderTensorPacket(
        rows=rows,
        content_layout=select_basis_layout_rows(
            full.complete_layout,
            rows,
        ),
        complete_layout=select_basis_layout_rows(
            full.complete_layout,
            covered_rows,
        ),
        metadata_img_values=full.metadata_img_values,
        metadata_img_document_row_offsets=(
            full.metadata_img_document_row_offsets
        ),
        intrinsic_sparsity=_cover_graph_field(
            full.intrinsic_sparsity,
            local_index,
            original_edge_positions,
        ),
        realized_sparsity=_cover_graph_field(
            full.realized_sparsity,
            local_index,
            original_edge_positions,
        ),
        rate_observations=full.rate_observations,
        cover_ownership=BasisPacketCoverOwnership(
            cover_counts=prepared.selection.cover_counts,
            original_complete_scalar_counts=(
                prepared.selection.original_complete_scalar_counts
            ),
            original_selected_scalar_counts=(
                prepared.selection.original_selected_scalar_counts
            ),
            metadata_owned_row_positions=(
                prepared.ownership.owned_geometry_row_positions
            ),
            metadata_owned_document_offsets=(
                prepared.ownership.owned_geometry_row_offsets
            ),
            complete_candidate_child_counts_by_node=(
                full_index.child_offsets.diff().index_select(0, causal_nodes)
            ),
            edge_owned_field_positions=owned_local_fields,
            edge_owned_complete_positions=(
                prepared.ownership.owned_edge_positions
            ),
            edge_owned_complete_sibling_ordinals=(
                owned_complete_sibling_ordinals
            ),
            edge_owned_parent_node_positions=(
                local_index.parent_positions.index_select(0, local_children)
            ),
            edge_owned_document_offsets=(
                prepared.ownership.owned_edge_offsets
            ),
            original_complete_metadata_counts=(
                full.metadata_img_document_row_offsets.diff()
            ),
            original_complete_edge_counts=(
                complete_edge_document_offsets.diff()
            ),
            original_complete_intrinsic_field_fit_denominators=(
                full_ownership.original_complete_intrinsic_field_fit_denominators
            ),
            original_complete_realized_field_fit_denominators=(
                full_ownership.original_complete_realized_field_fit_denominators
            ),
            complete_row_namespace_size=(
                prepared.full.encoder.complete_layout.addresses.shape[0]
            ),
            complete_node_namespace_size=(
                full_index.original_node_positions.shape[0]
            ),
            complete_edge_namespace_size=(
                full.intrinsic_sparsity.values.shape[0]
            ),
            requested_row_capacities=(
                prepared.selection.cover_counts.new_full(
                    prepared.selection.cover_counts.shape,
                    physical_row_capacity,
                )
            ),
            achieved_row_high_water=(
                prepared.selection.covered_complete_row_offsets.diff()
            ),
        ),
    )


def _population_normalized_target_rows(
    target: PackedBasisRows,
    layout: PackedBasisLayout,
) -> PackedBasisRows:
    """Apply the exact target-row ``c_in`` relation used by the model."""

    population_sigmas = coefficient_population_sigmas(
        layout.population_sigma,
        layout.population_sigma_positions,
        target.values,
    )
    return target._replace(
        values=precondition_coefficient_values(
            target.values,
            population_sigmas,
        )
    )


def task_basis_cover_contribution_population_normalized_coefficient_mse(
    target: PackedBasisRows,
    normalized_reconstruction: PackedBasisRows,
    target_layout: PackedBasisLayout,
    selection: PackedTaskBasisCoverSelection,
) -> torch.Tensor:
    """Return one before-``c_out`` document objective contribution per cover.

    If document ``d`` has ``K_d`` covers and complete scalar count ``N_d``,
    one visit contributes ``K_d * SSE[d, cover] / N_d``.  Averaging the
    deterministic cycle over all ``K_d`` cover ordinals recovers
    ``sum_cover SSE[d, cover] / N_d``.  A single returned value is therefore
    a cover contribution, never a complete-document metric claim.
    """

    scalar_capacity = target.values.shape[1]
    union = basis_coefficient_union(
        _population_normalized_target_rows(target, target_layout),
        normalized_reconstruction,
        scalar_capacity=scalar_capacity,
    )
    cover_squared_error = sum_by(
        union.squared_error,
        union.document_ids,
        selection.original_document_ids.shape[0],
    )
    return (
        selection.cover_counts.to(cover_squared_error.dtype)
        * cover_squared_error
        / selection.original_complete_scalar_counts.clamp_min(1).to(
            cover_squared_error.dtype
        )
    )


def task_basis_cover_contribution_population_normalized_selected_autoembedding_mse(
    target: PackedBasisRows,
    normalized_autoembedding: PackedBasisRows,
    target_layout: PackedBasisLayout,
    selection: PackedTaskBasisCoverSelection,
) -> TaskBasisSelectedAutoembeddingContribution:
    """Return the disjoint affine-pair contribution and exact matched counts."""

    normalized_target = _population_normalized_target_rows(
        target,
        target_layout,
    )
    source_identities = normalized_autoembedding.complete_row_positions
    target_identities = target.complete_row_positions
    insertion = torch.searchsorted(source_identities, target_identities)
    searchable = torch.cat(
        (source_identities, source_identities.new_full((1,), -1))
    )
    matched = searchable.index_select(
        0,
        insertion.clamp_max(source_identities.shape[0]),
    ).eq(target_identities)
    target_positions = torch.nonzero(matched).flatten()
    source_positions = insertion.index_select(0, target_positions)
    scalar_capacity = target.values.shape[1]
    lanes = torch.arange(scalar_capacity, device=target.values.device)
    valid_counts = target.valid_counts.index_select(0, target_positions)
    live = lanes[None, :] < valid_counts[:, None]
    squared_error = (
        (
            normalized_target.values.index_select(0, target_positions)
            - normalized_autoembedding.values.index_select(
                0,
                source_positions,
            )
        ).square()
        * live
    ).sum(1)
    documents = target.document_ids.index_select(0, target_positions)
    document_count = selection.original_document_ids.shape[0]
    cover_sse = sum_by(
        squared_error,
        documents,
        document_count,
    )
    matched_scalar_counts = sum_by(
        valid_counts,
        documents,
        document_count,
    )
    return TaskBasisSelectedAutoembeddingContribution(
        normalized_objective_contribution=(
            selection.cover_counts.to(cover_sse.dtype)
            * cover_sse
            / selection.original_selected_scalar_counts.clamp_min(1).to(
                cover_sse.dtype
            )
        ),
        matched_normalized_squared_error=cover_sse,
        matched_row_counts=torch.bincount(
            documents,
            minlength=document_count,
        ),
        matched_scalar_counts=matched_scalar_counts,
    )


def allocate_task_basis_cover_receipt_relation(
    first: TaskBasisCoverOutput,
    complete_layout: PackedBasisLayout,
) -> TaskBasisCoverReceiptRelation:
    """Allocate the one complete-document receipt owned by a cover sweep."""

    cover_counts = first.selection.cover_counts
    document_cover_offsets = _exclusive_offsets(cover_counts)
    return TaskBasisCoverReceiptRelation(
        summed_values=first.rows.values.new_zeros(
            complete_layout.addresses.shape[0],
            first.rows.values.shape[1],
        ),
        row_receipt_counts=(
            first.selection.covered_complete_row_positions.new_zeros(
                complete_layout.addresses.shape[0]
            )
        ),
        cover_receipt_counts=first.selection.cover_ordinals.new_zeros(
            document_cover_offsets[-1]
        ),
        document_cover_offsets=document_cover_offsets,
        original_source_identities=first.selection.original_source_identities,
    )


def accumulate_task_basis_cover_receipt_relation(
    receipts: TaskBasisCoverReceiptRelation,
    output: TaskBasisCoverOutput,
) -> None:
    """Record one physical cover without retaining its packet or H-rank state."""

    row_positions = output.selection.covered_complete_row_positions
    receipts.summed_values.index_add_(
        0,
        row_positions,
        output.rows.values,
    )
    receipts.row_receipt_counts.index_add_(
        0,
        row_positions,
        torch.ones_like(row_positions),
    )
    cover_slots = (
        receipts.document_cover_offsets.index_select(
            0,
            output.selection.original_document_ids,
        )
        + output.selection.cover_ordinals
    )
    receipts.cover_receipt_counts.index_add_(
        0,
        cover_slots,
        torch.ones_like(cover_slots),
    )


def materialize_exhaustive_task_basis_cover_rows(
    receipts: TaskBasisCoverReceiptRelation,
    complete_layout: PackedBasisLayout,
) -> PackedBasisRows:
    """Materialize only an exactly-once canonical cover sweep."""

    exact_rows = bool(receipts.row_receipt_counts.eq(1).all().to("cpu"))
    exact_covers = bool(receipts.cover_receipt_counts.eq(1).all().to("cpu"))
    match exact_rows, exact_covers:
        case True, True:
            return PackedBasisRows(
                values=receipts.summed_values,
                addresses=complete_layout.addresses,
                root_span_positions=complete_layout.root_span_positions,
                refinement_stages=complete_layout.refinement_stages,
                refinement_node_positions=(
                    complete_layout.refinement_node_positions
                ),
                complete_row_positions=complete_layout.complete_row_positions,
                valid_counts=complete_layout.valid_counts,
                document_ids=complete_layout.document_ids,
                document_offsets=complete_layout.document_offsets,
            )
        case receipt_state:
            raise ValueError(
                "cover sweep is not an exactly-once complete document "
                f"receipt relation: {receipt_state!r}"
            )


__all__ = [
    "PackedTaskBasisCoverSelection",
    "PackedTaskBasisCoverOwnership",
    "PreparedTaskBasisCoverTargets",
    "TaskBasisCoverReceiptRelation",
    "TaskBasisCoverOutput",
    "TaskBasisSelectedAutoembeddingContribution",
    "prepare_task_basis_cover_targets",
    "accumulate_task_basis_cover_receipt_relation",
    "allocate_task_basis_cover_receipt_relation",
    "materialize_exhaustive_task_basis_cover_rows",
    "select_task_basis_document_cover_rows",
    "select_task_basis_document_cover_ownership",
    "task_basis_cover_encoder_packet",
    "task_basis_cover_contribution_population_normalized_coefficient_mse",
    "task_basis_cover_contribution_population_normalized_selected_autoembedding_mse",
]
