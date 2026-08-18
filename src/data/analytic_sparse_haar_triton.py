"""Parallel analytic-scene producer for open-depth sparse Haar documents.

Authored geometry is lowered directly to sparse coefficient keys.  Quadtree
moments are reduced once; terminal rectangles are never replayed per scale.
"""

import torch

from .analytic_field_triton import (
    finalize_sparse_analytic_rms,
)
from .analytic_coefficient_tree_triton import (
    execute_analytic_coefficient_tree,
)
from .analytic_sparse_haar import PackedSparseHaarWorkspace
from .sparse_haar_functional import (
    concatenate_sparse_keyed_relations,
    epsilon_support_from_sparse_coefficients,
    finalize_sparse_ztc_rows,
    initialize_sparse_keyed_rows,
    scatter_sparse_point_haar_contributions,
    scatter_sparse_ztc_closure,
    stable_reduce_sparse_keyed_sums,
)
from .sparse_ztc_field_statistics import measure_sparse_ztc_critical_edges
from .text_sparse_point_compiler import compile_sparse_text_points


def execute_sparse_haar_production(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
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
    workspace.document_square_sums.zero_()
    execute_analytic_coefficient_tree(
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
        workspace.region_document_ids,
        workspace.region_rows,
        workspace.region_columns,
        workspace.region_sizes,
        workspace.region_sums,
        workspace.region_first_children,
        workspace.region_count,
        workspace.region_wave_offsets,
        workspace.metadata_counts,
        workspace.document_square_sums,
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.contribution_count,
        workspace.required_work_capacity,
        workspace.required_row_capacity,
        workspace.status,
        scale_capacity=maximum_scale_count,
        cells_per_brick=cells_per_brick,
        maximum_root_cells=maximum_root_row_count * cells_per_brick,
        maximum_morton_bit_count=maximum_morton_bit_count,
        include_text=False,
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
    point_capacity = workspace.row_capacity // maximum_scale_count
    compile_sparse_text_points(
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
        workspace.document_square_sums,
        workspace.text_glyph_counts,
        workspace.text_glyph_offsets,
        workspace.region_first_children,
        workspace.region_sizes,
        workspace.region_document_ids,
        workspace.region_rows,
        workspace.region_columns,
        workspace.region_sums,
        workspace.region_count,
        workspace.document_ids[:point_capacity],
        workspace.scale_ids[:point_capacity],
        workspace.ordinals[:point_capacity],
        workspace.text_point_values[:point_capacity],
        workspace.logical_row_count,
        workspace.text_spatial_radix_workspace,
        workspace.required_work_capacity,
        workspace.required_row_capacity,
        workspace.status,
        coefficient_scale_count=maximum_scale_count,
        maximum_morton_bit_count=maximum_morton_bit_count,
    )
    finalize_sparse_analytic_rms(
        image_sizes,
        workspace.document_square_sums,
        workspace.document_rms,
    )
    initialize_sparse_keyed_rows(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.contribution_count,
    )
    scatter_sparse_point_haar_contributions(
        workspace.document_ids[:point_capacity],
        workspace.scale_ids[:point_capacity],
        workspace.ordinals[:point_capacity],
        workspace.text_point_values[:point_capacity],
        workspace.logical_row_count,
        image_sizes,
        levels,
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        scale_capacity=maximum_scale_count,
        cells_per_brick=cells_per_brick,
        maximum_morton_bit_count=maximum_morton_bit_count,
    )
    stable_reduce_sparse_keyed_sums(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.values,
        workspace.logical_row_count,
        workspace.radix_workspace,
    )
    concatenate_sparse_keyed_relations(
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_values,
        workspace.candidate_count,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.values,
        workspace.logical_row_count,
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.required_row_capacity,
        workspace.status,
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
