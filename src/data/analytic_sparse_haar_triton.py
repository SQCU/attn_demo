"""Sparse-region producer for open-depth analytic Haar documents.

Renderers publish a sparse partition of source space.  One scale-parallel Haar
scatter maps those regions to coefficient keys, one radix reduction combines
equal keys, and the same reducer closes the epsilon zero tree.  Image depth is
never Python control flow or a kernel specialization.
"""

import torch

from .analytic_field_triton import (
    emit_sparse_analytic_background_regions,
    prepare_sparse_analytic_overlay,
)
from .analytic_sparse_haar import PackedSparseHaarWorkspace
from .sparse_haar_functional import (
    epsilon_support_from_sparse_coefficients,
    finalize_sparse_ztc_rows,
    initialize_sparse_keyed_rows,
    scatter_sparse_indexed_point_haar_contributions,
    scatter_sparse_region_haar_contributions,
    scatter_sparse_ztc_closure,
    stable_reduce_sparse_keyed_sums,
)
from .sparse_ztc_field_statistics import measure_sparse_ztc_critical_edges


def execute_sparse_haar_production(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    relative_epsilon: torch.Tensor,
    analysis_relative_epsilon: torch.Tensor,
    document_kind_ids: torch.Tensor,
    document_artifact_ids: torch.Tensor,
    document_float_values: torch.Tensor,
    document_float_offsets: torch.Tensor,
    document_integer_values: torch.Tensor,
    document_integer_offsets: torch.Tensor,
    artifact_float_values: torch.Tensor,
    artifact_integer_values: torch.Tensor,
    kind_artifact_descriptors: torch.Tensor,
    workspace: PackedSparseHaarWorkspace,
    *,
    maximum_scale_count: int,
    maximum_morton_bit_count: int,
    maximum_root_row_count: int,
    channels: int,
    cells_per_brick: int,
    contains_text: bool,
) -> None:
    """Produce one ancestor-closed packed coefficient publication."""

    workspace.status.zero_()
    workspace.required_row_capacity.zero_()
    workspace.required_work_capacity.zero_()
    initialize_sparse_keyed_rows(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.contribution_count,
    )
    prepare_sparse_analytic_overlay(
        document_kind_ids,
        document_artifact_ids,
        document_float_values,
        document_float_offsets,
        document_integer_values,
        document_integer_offsets,
        artifact_float_values,
        artifact_integer_values,
        kind_artifact_descriptors,
        image_sizes,
        levels,
        analysis_relative_epsilon,
        workspace.document_square_sums,
        workspace.document_rms,
        workspace.region_document_ids,
        workspace.region_rows,
        workspace.region_columns,
        workspace.region_sizes,
        workspace.region_sums,
        workspace.region_count,
        workspace.required_work_capacity,
        workspace.status,
        maximum_root_cells=maximum_root_row_count * cells_per_brick,
        maximum_morton_bit_count=maximum_morton_bit_count,
        contains_text=contains_text,
    )
    if contains_text:
        text_hash_capacity = 1 << (
            (workspace.work_capacity // 2).bit_length() - 1
        )
        text_active_slots = workspace.region_sizes[
            text_hash_capacity : 2 * text_hash_capacity
        ]
        scatter_sparse_indexed_point_haar_contributions(
            workspace.region_document_ids[:text_hash_capacity],
            workspace.region_rows[:text_hash_capacity],
            workspace.region_columns[:text_hash_capacity],
            workspace.region_sums[:text_hash_capacity],
            text_active_slots,
            workspace.region_count,
            image_sizes,
            levels,
            workspace.contribution_document_ids,
            workspace.contribution_scale_ids,
            workspace.contribution_ordinals,
            workspace.contribution_values,
            workspace.contribution_count,
            workspace.required_row_capacity,
            workspace.status,
            scale_capacity=maximum_scale_count,
            cells_per_brick=cells_per_brick,
            maximum_morton_bit_count=maximum_morton_bit_count,
        )
    emit_sparse_analytic_background_regions(
        document_kind_ids,
        document_artifact_ids,
        document_float_values,
        document_float_offsets,
        document_integer_values,
        document_integer_offsets,
        artifact_float_values,
        artifact_integer_values,
        kind_artifact_descriptors,
        image_sizes,
        levels,
        analysis_relative_epsilon,
        workspace.document_rms,
        workspace.document_square_sums,
        workspace.region_document_ids,
        workspace.region_rows,
        workspace.region_columns,
        workspace.region_sizes,
        workspace.region_sums,
        workspace.region_count,
        workspace.required_work_capacity,
        workspace.status,
        maximum_root_cells=maximum_root_row_count * cells_per_brick,
        maximum_morton_bit_count=maximum_morton_bit_count,
    )
    scatter_sparse_region_haar_contributions(
        workspace.region_document_ids,
        workspace.region_rows,
        workspace.region_columns,
        workspace.region_sizes,
        workspace.region_sums,
        workspace.region_count,
        image_sizes,
        levels,
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.contribution_count,
        workspace.required_row_capacity,
        workspace.status,
        scale_capacity=maximum_scale_count,
        cells_per_brick=cells_per_brick,
        maximum_morton_bit_count=maximum_morton_bit_count,
    )
    stable_reduce_sparse_keyed_sums(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_values,
        workspace.candidate_count,
        workspace.radix_workspace,
    )
    publish_sparse_haar_candidates(
        image_sizes,
        levels,
        analysis_relative_epsilon,
        workspace,
        maximum_scale_count=maximum_scale_count,
        channels=channels,
        cells_per_brick=cells_per_brick,
    )


def publish_sparse_haar_candidates(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    analysis_relative_epsilon: torch.Tensor,
    workspace: PackedSparseHaarWorkspace,
    *,
    maximum_scale_count: int,
    channels: int,
    cells_per_brick: int,
) -> None:
    """Turn any source's sparse Haar candidates into the common ZTC tree.

    Candidate producers own only exact coefficient values and their
    ``(document, scale, Morton ordinal)`` keys.  This function is the sole
    implementation of analysis-floor support, ancestor closure, continuous
    critical-edge measurement, and packed coefficient publication.
    """

    epsilon_support_from_sparse_coefficients(
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_values,
        workspace.candidate_count,
        workspace.document_rms,
        analysis_relative_epsilon,
        workspace.candidate_significant,
    )
    initialize_sparse_keyed_rows(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.route_mask_bits,
        workspace.contribution_count,
    )
    scatter_sparse_ztc_closure(
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_significant,
        workspace.candidate_count,
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.route_mask_bits,
        workspace.contribution_count,
        workspace.required_row_capacity,
        workspace.status,
        scale_capacity=maximum_scale_count,
    )
    stable_reduce_sparse_keyed_sums(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.route_mask_bits,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.reduced_route_mask_bits,
        workspace.logical_row_count,
        workspace.radix_workspace,
    )
    measure_sparse_ztc_critical_edges(
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_values,
        workspace.candidate_count,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.logical_row_count,
        workspace.document_rms,
        workspace.log_critical_epsilon,
        scale_capacity=maximum_scale_count,
    )
    finalize_sparse_ztc_rows(
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_values,
        workspace.candidate_significant,
        workspace.candidate_count,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.reduced_route_mask_bits,
        workspace.logical_row_count,
        image_sizes,
        levels,
        workspace.values,
        workspace.valid_counts,
        workspace.significant,
        workspace.successor_masks,
        workspace.metadata_counts,
        workspace.metadata_prefix,
        workspace.scale_offsets,
        workspace.scale_document_offsets,
        workspace.scale_capacities,
        workspace.document_scale_counts,
        workspace.field_geometry,
        workspace.coefficient_layout_geometry,
        workspace.ground_truth_scale_squared_sums,
        workspace.ground_truth_scale_valid_counts,
        workspace.ground_truth_scale_nonzero_counts,
        scale_count=maximum_scale_count,
        cells_per_brick=cells_per_brick,
        channels=channels,
    )


__all__ = [
    "execute_sparse_haar_production",
    "publish_sparse_haar_candidates",
]
