"""Analytic pattern stream to sparse Haar candidate relation.

Authored geometry is lowered directly to sparse coefficient keys.  Quadtree
moments are reduced once; terminal rectangles are never replayed per scale.
Ground-truth support and zero-tree publication live in
``sparse_haar_ztc_stream`` rather than this source-specific transform leaf.
"""

from typing import NamedTuple

import torch

from .analytic_field_triton import (
    finalize_sparse_analytic_rms,
)
from .analytic_coefficient_tree_triton import (
    execute_analytic_coefficient_tree,
)
from .analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarWorkspace,
)
from .image_pattern_synthesis import CompiledImagePatternStream
from .sparse_haar_functional import (
    initialize_sparse_keyed_rows,
    scatter_sparse_point_haar_contributions,
    stable_reduce_sparse_keyed_sums,
)
from .text_sparse_point_compiler import compile_sparse_text_points
from .tree_expansion_sampling import CompiledTreeExpansion


class AnalyticSparseHaarTransformOperands(NamedTuple):
    """The operand-only boundary between image patterns and Haar analysis."""

    geometry: PackedAnalyticFieldGeometry
    patterns: CompiledImagePatternStream
    expansion: CompiledTreeExpansion
    scalar_order: str


def produce_analytic_sparse_haar_candidates(
    operands: AnalyticSparseHaarTransformOperands,
    workspace: PackedSparseHaarWorkspace,
) -> None:
    """Produce exact sparse coefficient candidates from one pattern stream."""

    geometry = operands.geometry
    patterns = operands.patterns
    expansion = operands.expansion
    program = patterns.program
    image_sizes = geometry.image_sizes
    levels = geometry.levels
    document_kind_ids = program.document_kind_ids
    document_producer_ids = program.document_producer_ids
    coefficient_functional = patterns.coefficient_measure
    text_coefficient_functionals = patterns.sparse_layer_measures
    document_artifact_ids = program.document_artifact_ids
    document_float_values = program.document_float_values
    document_float_offsets = program.document_float_offsets
    document_integer_values = program.document_integer_values
    document_integer_offsets = program.document_integer_offsets
    artifact_float_values = program.artifact_float_values
    artifact_integer_values = program.artifact_integer_values
    kind_artifact_descriptors = program.kind_artifact_descriptors
    maximum_scale_count = geometry.maximum_scale_count
    maximum_morton_bit_count = geometry.maximum_morton_bit_count
    maximum_root_row_count = geometry.maximum_root_row_count
    cells_per_brick = geometry.cells_per_brick
    scalar_order = operands.scalar_order

    workspace.status.zero_()
    workspace.required_row_capacity.zero_()
    workspace.required_work_capacity.zero_()
    workspace.required_text_tile_capacity.zero_()
    workspace.required_text_point_capacity.zero_()
    initialize_sparse_keyed_rows(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.contribution_count,
    )
    workspace.document_square_sums.zero_()
    execute_analytic_coefficient_tree(
        document_producer_ids,
        coefficient_functional,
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
        expansion,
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
        scalar_order=scalar_order,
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
        workspace.required_row_capacity,
        workspace.status,
    )
    point_capacity = workspace.row_capacity // maximum_scale_count
    (
        text_document_ids,
        text_rows,
        text_columns,
        text_values,
        text_count,
    ) = compile_sparse_text_points(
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
        document_producer_ids,
        text_coefficient_functionals,
        workspace.document_square_sums,
        workspace.text_document_counts,
        workspace.text_document_offsets,
        workspace.text_reduction.candidate_counts,
        workspace.text_reduction.candidate_prefix,
        workspace.text_reduction.document_ids,
        workspace.text_reduction.rows,
        workspace.text_reduction.columns,
        workspace.text_reduction.densities,
        workspace.text_point_document_ids,
        workspace.text_point_rows,
        workspace.text_point_columns,
        workspace.text_point_values,
        workspace.text_point_corrections,
        workspace.text_point_count,
        workspace.text_spatial_radix_workspace,
        workspace.required_text_tile_capacity,
        workspace.required_text_point_capacity,
        workspace.required_row_capacity,
        workspace.status,
        candidate_tile_capacity=workspace.text_reduction.tile_capacity,
        coefficient_scale_count=maximum_scale_count,
        output_point_capacity=point_capacity,
        maximum_morton_bit_count=maximum_morton_bit_count,
    )
    finalize_sparse_analytic_rms(
        image_sizes,
        workspace.document_square_sums,
        workspace.document_rms,
    )
    scatter_sparse_point_haar_contributions(
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_values,
        workspace.candidate_count,
        text_document_ids,
        text_rows,
        text_columns,
        text_values,
        text_count,
        image_sizes,
        levels,
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.required_work_capacity,
        workspace.status,
        scale_capacity=maximum_scale_count,
        cells_per_brick=cells_per_brick,
        maximum_morton_bit_count=maximum_morton_bit_count,
        scalar_order=scalar_order,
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
        workspace.required_row_capacity,
        workspace.status,
    )
__all__ = [
    "AnalyticSparseHaarTransformOperands",
    "produce_analytic_sparse_haar_candidates",
]
