"""Tensor-only public packets crossing the spectral codec boundary."""

from typing import NamedTuple

import torch

from .basis_refinement_graph import (
    intrinsic_refinement_field,
    realized_refinement_field,
)
from .basis_rows import (
    PackedBasisGraphField,
    PackedBasisLayout,
    PackedBasisRows,
    basis_graph_field_document_relation,
    select_basis_layout_rows,
)
from .coefficient_population_preconditioning import (
    PackedCoefficientPopulationSigma,
    PackedCoefficientPreconditioning,
)


def explicit_basis_layout(
    rows: PackedBasisRows,
    projection_family_ids: torch.Tensor,
    population_sigma_positions: torch.Tensor,
    population_sigma: PackedCoefficientPopulationSigma,
) -> PackedBasisLayout:
    """Retain the source-authored coefficient coordinate relation verbatim."""

    return PackedBasisLayout(
        addresses=rows.addresses,
        root_span_positions=rows.root_span_positions,
        refinement_stages=rows.refinement_stages,
        refinement_node_positions=rows.refinement_node_positions,
        complete_row_positions=rows.complete_row_positions,
        valid_counts=rows.valid_counts,
        document_ids=rows.document_ids,
        document_offsets=rows.document_offsets,
        projection_family_ids=projection_family_ids,
        population_sigma_positions=population_sigma_positions,
        population_sigma=population_sigma,
    )


class BasisPacketCoverOwnership(NamedTuple):
    """Physical-cover ownership retained outside the neural sequence."""

    cover_counts: torch.Tensor
    original_complete_scalar_counts: torch.Tensor
    original_selected_scalar_counts: torch.Tensor
    metadata_owned_row_positions: torch.Tensor
    metadata_owned_document_offsets: torch.Tensor
    complete_candidate_child_counts_by_node: torch.Tensor
    edge_owned_field_positions: torch.Tensor
    edge_owned_complete_positions: torch.Tensor
    edge_owned_complete_sibling_ordinals: torch.Tensor
    edge_owned_parent_node_positions: torch.Tensor
    edge_owned_document_offsets: torch.Tensor
    original_complete_metadata_counts: torch.Tensor
    original_complete_edge_counts: torch.Tensor
    original_complete_intrinsic_field_fit_denominators: torch.Tensor
    original_complete_realized_field_fit_denominators: torch.Tensor
    complete_row_namespace_size: int
    complete_node_namespace_size: int
    complete_edge_namespace_size: int
    requested_row_capacities: torch.Tensor
    achieved_row_high_water: torch.Tensor


class PackedBasisRateObservations(NamedTuple):
    """One structural observation slot per packet document.

    ``observed`` selects the document slots containing a swept outcome.  The
    aligned dense relation makes duplicate document observations
    unrepresentable and removes document-id search joins from the estimator.
    """

    observed: torch.Tensor
    sampled_log_epsilon: torch.Tensor


def empty_basis_rate_observations(
    document_offsets: torch.Tensor,
    critical_log_epsilon: torch.Tensor,
) -> PackedBasisRateObservations:
    """Construct the ordinary empty observation relation without a sentinel."""

    document_count = document_offsets.shape[0] - 1
    return PackedBasisRateObservations(
        observed=torch.zeros(
            document_count,
            dtype=torch.bool,
            device=critical_log_epsilon.device,
        ),
        sampled_log_epsilon=critical_log_epsilon.new_zeros(document_count),
    )


def _document_scalar_counts(rows: PackedBasisRows) -> torch.Tensor:
    document_count = rows.document_offsets.shape[0] - 1
    return rows.valid_counts.new_zeros(document_count).index_add(
        0,
        rows.document_ids,
        rows.valid_counts,
    )


def graph_field_fit_denominators(
    field: PackedBasisGraphField,
) -> torch.Tensor:
    """Return context-invariant full-document RVQ fit denominators."""

    documents, offsets = basis_graph_field_document_relation(field)
    source = field.values.detach().to(torch.float32)
    square_sums = source.new_zeros(offsets.shape[0] - 1).index_add(
        0,
        documents,
        source.square().sum(1),
    )
    scalar_counts = offsets.diff().to(torch.float32) * source.shape[1]
    return torch.maximum(square_sums, scalar_counts).clamp_min(1.0)


def task_basis_encoder_packet(
    documents,
    rate_observations: PackedBasisRateObservations,
    complete_row_projection_family_ids: torch.Tensor,
    coefficient_preconditioning: PackedCoefficientPreconditioning,
) -> "BasisEncoderTensorPacket":
    """Apply the one production header/body packet construction."""

    rows = documents.rows._replace(
        refinement_node_positions=(
            documents.realized_graph.index.original_node_positions.index_select(
                0,
                documents.rows.refinement_node_positions,
            )
        )
    )
    intrinsic = intrinsic_refinement_field(documents.intrinsic_graph)
    realized = realized_refinement_field(
        documents.intrinsic_graph,
        documents.realized_graph,
    )
    _, edge_document_offsets = basis_graph_field_document_relation(intrinsic)
    document_count = documents.rows.document_offsets.shape[0] - 1
    complete_row_counts = documents.complete_rows.document_offsets.diff()
    edge_positions = torch.arange(
        intrinsic.values.shape[0],
        dtype=torch.int64,
        device=intrinsic.values.device,
    )
    edge_parents = intrinsic.index.parent_positions.index_select(
        0,
        intrinsic.field_node_positions,
    )
    complete_layout = explicit_basis_layout(
        documents.complete_rows,
        complete_row_projection_family_ids,
        coefficient_preconditioning.complete_row_sigma_positions,
        coefficient_preconditioning.population,
    )
    return BasisEncoderTensorPacket(
        rows=rows,
        content_layout=select_basis_layout_rows(
            complete_layout,
            rows,
        ),
        complete_layout=complete_layout,
        metadata_img_values=documents.geometry.values,
        metadata_img_document_row_offsets=(
            documents.geometry.document_row_offsets
        ),
        intrinsic_sparsity=intrinsic,
        realized_sparsity=realized,
        rate_observations=rate_observations,
        cover_ownership=BasisPacketCoverOwnership(
            cover_counts=complete_row_counts.new_ones(document_count),
            original_complete_scalar_counts=_document_scalar_counts(
                documents.complete_rows
            ),
            original_selected_scalar_counts=_document_scalar_counts(
                documents.rows
            ),
            metadata_owned_row_positions=torch.arange(
                documents.geometry.values.shape[0],
                dtype=torch.int64,
                device=documents.geometry.values.device,
            ),
            metadata_owned_document_offsets=(
                documents.geometry.document_row_offsets
            ),
            complete_candidate_child_counts_by_node=(
                intrinsic.index.child_offsets.diff()
            ),
            edge_owned_field_positions=edge_positions,
            edge_owned_complete_positions=edge_positions,
            edge_owned_complete_sibling_ordinals=(
                edge_positions
                - intrinsic.index.child_offsets.index_select(
                    0,
                    edge_parents,
                )
            ),
            edge_owned_parent_node_positions=edge_parents,
            edge_owned_document_offsets=edge_document_offsets,
            original_complete_metadata_counts=(
                documents.geometry.document_row_offsets.diff()
            ),
            original_complete_edge_counts=edge_document_offsets.diff(),
            original_complete_intrinsic_field_fit_denominators=(
                graph_field_fit_denominators(intrinsic)
            ),
            original_complete_realized_field_fit_denominators=(
                graph_field_fit_denominators(realized)
            ),
            complete_row_namespace_size=(
                documents.complete_rows.values.shape[0]
            ),
            complete_node_namespace_size=(
                intrinsic.index.original_node_positions.shape[0]
            ),
            complete_edge_namespace_size=intrinsic.values.shape[0],
            requested_row_capacities=complete_row_counts,
            achieved_row_high_water=complete_row_counts,
        ),
    )


class BasisEncoderTensorPacket(NamedTuple):
    """Literal metadata-img prefix followed by compact coefficient rows.

    The shared encoder zero-extends ``values`` to H immediately before its
    ordinary coefficient projection.  The packet therefore does not make
    source storage scale with model hidden rank. ``content_layout`` and
    ``complete_layout`` are selections of one source-owned complete relation:
    the former aligns encoder rows and the latter aligns decoder-output and
    synthesis rows.  Both reuse one compact population-sigma relation.  They
    are never tokenized and are not another header span.
    """

    rows: PackedBasisRows
    content_layout: PackedBasisLayout
    complete_layout: PackedBasisLayout
    metadata_img_values: torch.Tensor
    metadata_img_document_row_offsets: torch.Tensor
    intrinsic_sparsity: PackedBasisGraphField
    realized_sparsity: PackedBasisGraphField
    rate_observations: PackedBasisRateObservations
    cover_ownership: BasisPacketCoverOwnership


__all__ = [
    "BasisEncoderTensorPacket",
    "BasisPacketCoverOwnership",
    "PackedBasisRateObservations",
    "empty_basis_rate_observations",
    "explicit_basis_layout",
    "graph_field_fit_denominators",
    "task_basis_encoder_packet",
]
