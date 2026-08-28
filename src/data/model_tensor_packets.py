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
    coefficient_row_projection_family_ids,
    select_basis_layout_rows,
)
from .coefficient_population_preconditioning import (
    PackedCoefficientPopulationSigma,
    PackedCoefficientPreconditioning,
)


def _complete_basis_layout(
    rows: PackedBasisRows,
    population_sigma_positions: torch.Tensor,
    population_sigma: PackedCoefficientPopulationSigma,
) -> PackedBasisLayout:
    """Bind source rows to shared graph-stage and population operands."""

    return PackedBasisLayout(
        addresses=rows.addresses,
        root_span_positions=rows.root_span_positions,
        refinement_stages=rows.refinement_stages,
        refinement_node_positions=rows.refinement_node_positions,
        complete_row_positions=rows.complete_row_positions,
        valid_counts=rows.valid_counts,
        document_ids=rows.document_ids,
        document_offsets=rows.document_offsets,
        projection_family_ids=coefficient_row_projection_family_ids(rows),
        population_sigma_positions=population_sigma_positions,
        population_sigma=population_sigma,
    )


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


def task_basis_encoder_packet(
    documents,
    rate_observations: PackedBasisRateObservations,
    coefficient_preconditioning: PackedCoefficientPreconditioning,
) -> "BasisEncoderTensorPacket":
    """Apply graph-stage projection scatter in the one packet construction."""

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
    complete_layout = _complete_basis_layout(
        documents.complete_rows,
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


__all__ = [
    "BasisEncoderTensorPacket",
    "PackedBasisRateObservations",
    "empty_basis_rate_observations",
    "task_basis_encoder_packet",
]
