"""The ONE task-basis preparation for declared ``(T, R)`` documents.

Every member — regardless of sampler — flows through exactly this path:

    sampled fields  ->  analyze_declared_documents (the one functional)
                    ->  realize_task_basis_selection (the one law)
                    ->  bind_configured_coefficient_preconditioning
                    ->  task_basis_encoder_packet

Nothing in this module matches on a member, a sampler, or a kind: the only
operands are the declared ``(T, R)`` member configuration and the packed
sampled fields.  The metric relation below is likewise the one relation for
every declared member; address columns are the declared ``(root_ordinal,
emission_slot)`` coordinates shared by all of them.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from . import basis_geometry as geometry_schema
from .basis_rejection import (
    TaskBasisSelection,
    realize_task_basis_selection,
)
from .basis_rows import (
    PackedBasisLayout,
    PackedBasisRefinementGraph,
    PackedBasisRows,
)
from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    PackedCoefficientRowBoundary,
    PackedCoefficientRowStatisticalCoordinates,
    bind_configured_coefficient_preconditioning,
)
from .declared_documents import (
    CHIRP_RATE_Q16_DENOMINATOR,
    PackedDeclaredFieldDocuments,
    analyze_declared_documents,
)
from .field_sources import PackedFieldSamples
from .model_tensor_packets import (
    PackedBasisRateObservations,
    empty_basis_rate_observations,
    task_basis_encoder_packet,
)
from .task_basis_source_case import DeclaredDocumentConfig
from .task_basis_types import PreparedTaskBasisAutoencoding
from .task_metric_relation import (
    TaskMetricRelation,
    TaskMetricTable,
    basis_coefficient_document_metrics,
    basis_coefficient_union,
    basis_coefficient_union_population_sigmas,
    basis_coordinate_error_covariance,
    basis_scalar_histogram_kl,
    sum_by,
)


class PackedDeclaredTaskDocuments(NamedTuple):
    """Complete or selected declared-document rows with shared operands."""

    rows: PackedBasisRows
    complete_rows: PackedBasisRows
    geometry: object
    intrinsic_graph: PackedBasisRefinementGraph
    realized_graph: PackedBasisRefinementGraph
    complete_coefficient_counts: torch.Tensor
    complete_coefficient_energy: torch.Tensor
    retained_coefficient_energy: torch.Tensor
    support_rms: torch.Tensor
    source_identities: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    domain_extents: torch.Tensor
    temporal_axis_counts: torch.Tensor


class AnalyzedDeclaredTaskSource(NamedTuple):
    """Sampled fields beside their complete declared-document analysis."""

    samples: PackedFieldSamples
    complete: PackedDeclaredTaskDocuments


def declared_document_coefficient_row_boundary(
    rows: PackedBasisRows,
) -> PackedCoefficientRowBoundary:
    """The one declared analysis-band boundary shared by every member.

    Under the online per-refinement-stage law sigma positions ARE the
    refinement stages; these statistical coordinates are provenance only.
    """

    zeros = rows.addresses.new_zeros(rows.values.shape[0])
    return PackedCoefficientRowBoundary(
        coordinate_law="declared_finite_product_analysis_band",
        statistical_coordinates=PackedCoefficientRowStatisticalCoordinates(
            statistical_class_ids=zeros,
            resolution_band_ids=zeros,
        ),
    )


def declared_field_documents(
    samples: PackedFieldSamples,
    basis: DeclaredDocumentConfig,
) -> PackedDeclaredFieldDocuments:
    """Bind sampled fields to the member's declared ``(T, R)`` operands."""

    device = samples.values.device
    document_count = samples.document_offsets.shape[0] - 1
    axis_count = int(samples.domain_extents.shape[1])
    match axis_count == basis.total_axis_count:
        case True:
            pass
        case False:
            raise TypeError(
                f"sampled fields have rank {axis_count}, member declares "
                f"total_axis_count {basis.total_axis_count}"
            )
    temporal_axis_count = basis.temporal_axis_count
    window_extents = torch.tensor(
        basis.window_extents,
        dtype=torch.int64,
        device=device,
    )
    root_extents = torch.tensor(
        basis.temporal_root_extents,
        dtype=torch.int64,
        device=device,
    )
    chirp_rates_q16 = torch.round(
        torch.tensor(
            basis.chirp_rates_cycles_per_window,
            dtype=torch.float32,
            device=device,
        )
        * CHIRP_RATE_Q16_DENOMINATOR
    ).to(torch.int64)
    rate_count = int(chirp_rates_q16.shape[0])
    match temporal_axis_count:
        case 0:
            temporal_operand_offsets = torch.zeros(
                document_count + 1,
                dtype=torch.int64,
                device=device,
            )
        case _:
            temporal_operand_offsets = torch.arange(
                0,
                document_count * temporal_axis_count + 1,
                temporal_axis_count,
                dtype=torch.int64,
                device=device,
            )
    match rate_count:
        case 0:
            chirp_rate_offsets = torch.zeros(
                document_count + 1,
                dtype=torch.int64,
                device=device,
            )
        case _:
            chirp_rate_offsets = torch.arange(
                0,
                document_count * rate_count + 1,
                rate_count,
                dtype=torch.int64,
                device=device,
            )
    return PackedDeclaredFieldDocuments(
        values=samples.values,
        document_offsets=samples.document_offsets,
        channel_counts=samples.channel_counts,
        axis_extent_values=samples.domain_extents.reshape(-1),
        axis_extent_offsets=torch.arange(
            0,
            document_count * axis_count + 1,
            axis_count,
            dtype=torch.int64,
            device=device,
        ),
        temporal_axis_counts=torch.full(
            (document_count,),
            temporal_axis_count,
            dtype=torch.int64,
            device=device,
        ),
        window_extent_values=window_extents.repeat(document_count),
        root_extent_values=root_extents.repeat(document_count),
        temporal_operand_offsets=temporal_operand_offsets,
        chirp_rate_q16_values=chirp_rates_q16.repeat(document_count),
        chirp_rate_offsets=chirp_rate_offsets,
    )


def analyze_declared_task_documents(
    samples: PackedFieldSamples,
    basis: DeclaredDocumentConfig,
    *,
    descriptor_width: int,
) -> AnalyzedDeclaredTaskSource:
    """Apply the one declared functional; no coefficient is removed here."""

    analyzed = analyze_declared_documents(
        declared_field_documents(samples, basis),
        boundary_law=basis.boundary_law,
        support_rms_law=basis.support_rms_law,
        descriptor_width=descriptor_width,
    )
    rows = analyzed.rows
    document_count = samples.document_offsets.shape[0] - 1
    runtime_scalar_counts = rows.valid_counts.index_select(
        0,
        rows.document_offsets[:-1],
    )
    complete = PackedDeclaredTaskDocuments(
        rows=rows,
        complete_rows=rows,
        geometry=analyzed.geometry,
        intrinsic_graph=analyzed.intrinsic_graph,
        realized_graph=analyzed.intrinsic_graph,
        complete_coefficient_counts=rows.document_offsets.diff(),
        complete_coefficient_energy=analyzed.coefficient_energy,
        retained_coefficient_energy=analyzed.coefficient_energy,
        support_rms=analyzed.support_rms,
        source_identities=samples.source_identities,
        runtime_scalar_counts=runtime_scalar_counts,
        domain_extents=samples.domain_extents,
        temporal_axis_counts=torch.full(
            (document_count,),
            basis.temporal_axis_count,
            dtype=torch.int64,
            device=samples.values.device,
        ),
    )
    return AnalyzedDeclaredTaskSource(samples=samples, complete=complete)


def select_declared_task_documents(
    complete: PackedDeclaredTaskDocuments,
    selection: TaskBasisSelection,
) -> PackedDeclaredTaskDocuments:
    """Realize the ONE selection law on one complete declared relation."""

    selected = realize_task_basis_selection(
        complete.complete_rows,
        complete.intrinsic_graph,
        complete.complete_coefficient_energy,
        selection,
    )
    return complete._replace(
        rows=selected.rows,
        geometry=geometry_schema.basis_geometry_with_body_row_counts(
            complete.geometry,
            selected.document_row_counts,
        ),
        realized_graph=selected.graph,
        retained_coefficient_energy=selected.retained_coefficient_energy,
    )


def prepare_declared_task_autoencoding(
    analyzed: AnalyzedDeclaredTaskSource,
    selection: TaskBasisSelection,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
    rate_observations: PackedBasisRateObservations | None = None,
) -> PreparedTaskBasisAutoencoding:
    """The one prepare: select, precondition on COMPLETE rows, pack.

    A member with a declared donor rate witness passes its observations;
    every other member supplies the ordinary empty relation — a difference
    in configuration rows, never a code branch per kind.
    """

    target = select_declared_task_documents(analyzed.complete, selection)
    boundary = declared_document_coefficient_row_boundary(target.complete_rows)
    observations = (
        empty_basis_rate_observations(
            target.rows.document_offsets,
            target.intrinsic_graph.critical_log_epsilon,
        )
        if rate_observations is None
        else rate_observations
    )
    return PreparedTaskBasisAutoencoding(
        source_reference=analyzed.samples,
        target=target,
        encoder=task_basis_encoder_packet(
            target,
            observations,
            bind_configured_coefficient_preconditioning(
                coefficient_preconditioning,
                boundary,
                target.complete_rows.values,
                target.complete_rows.valid_counts,
                target.complete_rows.refinement_stages,
            ),
        ),
        policy=selection,
        policy_row_budgets=target.rows.document_offsets.diff(),
    )


def declared_document_task_metric_relation(
    target: PackedDeclaredTaskDocuments,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
    complete_layout: PackedBasisLayout,
) -> TaskMetricRelation:
    """The one support/value relation over declared task addresses."""

    scalar_capacity = conditioning_rows.values.shape[1]
    conditioning_union = basis_coefficient_union(
        conditioning_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    document_count = target.source_identities.shape[0]
    conditioning_reconstruction_squared_error = sum_by(
        conditioning_union.squared_error,
        conditioning_union.document_ids,
        document_count,
    )
    del conditioning_union
    task_union = basis_coefficient_union(
        target.complete_rows,
        reconstruction,
        scalar_capacity=scalar_capacity,
    )
    total_squared_error = sum_by(
        task_union.squared_error,
        task_union.document_ids,
        document_count,
    )
    task_population_sigmas = basis_coefficient_union_population_sigmas(
        task_union,
        complete_layout,
    )
    population_normalized_total_squared_error = sum_by(
        task_union.squared_error / task_population_sigmas.square(),
        task_union.document_ids,
        document_count,
    )
    retained_coefficient_rows = torch.bincount(
        conditioning_rows.document_ids,
        minlength=document_count,
    )
    retained_scalar_counts = sum_by(
        conditioning_rows.valid_counts,
        conditioning_rows.document_ids,
        document_count,
    )
    complete_scalar_counts = (
        target.complete_coefficient_counts * target.runtime_scalar_counts
    )
    document_names, document_columns, _ = basis_coefficient_document_metrics(
        task_union,
        document_count=document_count,
        complete_coefficient_rows=target.complete_coefficient_counts,
        complete_scalar_counts=complete_scalar_counts,
        retained_coefficient_rows=retained_coefficient_rows,
        retained_scalar_counts=retained_scalar_counts,
        conditioning_reconstruction_squared_error=(
            conditioning_reconstruction_squared_error
        ),
        policy_rejection_squared_error=(
            target.complete_coefficient_energy - conditioning_energy
        ),
        total_squared_error=total_squared_error,
        population_normalized_total_squared_error=(
            population_normalized_total_squared_error
        ),
    )
    coordinate_scales = torch.zeros(
        document_count,
        task_union.addresses.shape[1],
        dtype=torch.float32,
        device=task_union.addresses.device,
    ).scatter_reduce(
        0,
        task_union.document_ids[:, None].expand_as(task_union.addresses),
        task_union.addresses.to(torch.float32).abs(),
        reduce="amax",
        include_self=True,
    ).clamp_min(1.0)
    covariance_names, covariance = basis_coordinate_error_covariance(
        task_union,
        task_union.addresses.to(torch.float32)
        / coordinate_scales.index_select(0, task_union.document_ids),
        ("root_ordinal", "emission_slot"),
        document_count=document_count,
    )
    histogram_documents, histogram_lanes, histogram_kl = (
        basis_scalar_histogram_kl(
            task_union,
            complete_layout,
            target.runtime_scalar_counts,
            scalar_capacity=scalar_capacity,
        )
    )
    return TaskMetricRelation(
        basis_name="declared_finite_product_document_v1",
        retained_population_tables=(
            "document",
            "coefficient_error_covariance",
            "coefficient_component_histogram",
        ),
        tables=(
            TaskMetricTable(
                name="document",
                axis_names=("source_identity",),
                axis_coordinates=target.source_identities[:, None],
                metric_names=document_names,
                metric_columns=document_columns,
            ),
            TaskMetricTable(
                name="coefficient_error_covariance",
                axis_names=("source_identity",),
                axis_coordinates=target.source_identities[:, None],
                metric_names=covariance_names,
                metric_columns=covariance,
            ),
            TaskMetricTable(
                name="coefficient_component_histogram",
                axis_names=("source_identity", "scalar_lane"),
                axis_coordinates=torch.stack(
                    (
                        target.source_identities.index_select(
                            0,
                            histogram_documents,
                        ),
                        histogram_lanes,
                    ),
                    dim=1,
                ),
                metric_names=("coefficient_histogram_kl",),
                metric_columns=histogram_kl[:, None],
            ),
        ),
    )


__all__ = [
    "AnalyzedDeclaredTaskSource",
    "PackedDeclaredTaskDocuments",
    "analyze_declared_task_documents",
    "declared_document_coefficient_row_boundary",
    "declared_document_task_metric_relation",
    "declared_field_documents",
    "prepare_declared_task_autoencoding",
    "select_declared_task_documents",
]
