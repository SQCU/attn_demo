"""One sparse Haar publication pipeline for raster and coefficient ingress."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .analytic_sparse_haar import PackedSparseHaarWorkspace
from .raster_child_moments_cute import (
    RasterChildMomentWorkspace,
    raster_child_moments_out,
    raster_document_rms_from_moments_out,
)
from .sparse_frame_ingress_cute import (
    packed_haar_candidates_out,
    packed_haar_document_rms_out,
)
from .sparse_haar_moment_publication_cute import (
    gather_moment_haar_bricks_out,
    publish_moment_haar_bricks_out,
)
from .sparse_haar_moment_relation import (
    HaarCoefficientMomentContinuation,
    HaarCoefficientMomentRelation,
    haar_coefficient_relation_from_child_moments,
)
from .sparse_haar_functional import (
    initialize_sparse_keyed_addresses,
    initialize_sparse_keyed_rows,
    scatter_sparse_ztc_closure,
    stable_reduce_sparse_keyed_sums,
)


class RasterSparseHaarSourceOperands(NamedTuple):
    """Raster surfaces and the retained arena populated from them."""

    raster_pointers: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_count: torch.Tensor
    active_scale_count: torch.Tensor
    work_group_ids: torch.Tensor
    work_local_units: torch.Tensor
    work_group_offsets: torch.Tensor
    moments: RasterChildMomentWorkspace
    input_scale: float
    channels: int
    scalar_order: str


class MomentSparseHaarTransformOperands(NamedTuple):
    """Child moments plus tensor operands for counted Haar publication."""

    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_count: torch.Tensor
    active_scale_count: torch.Tensor
    analysis_relative_epsilon: torch.Tensor
    work_group_ids: torch.Tensor
    work_local_units: torch.Tensor
    work_group_offsets: torch.Tensor
    coefficient_relation: HaarCoefficientMomentRelation
    maximum_scale_count: int
    scalar_order: str


class PackedSparseHaarTransformOperands(NamedTuple):
    """Naive- or Morton-packed coefficient ingress tensor operands."""

    input_values: torch.Tensor
    input_group_offsets: torch.Tensor
    image_sizes: torch.Tensor
    levels: torch.Tensor
    document_count: torch.Tensor
    analysis_relative_epsilon: torch.Tensor
    active_group_control: torch.Tensor
    morton_input: bool
    maximum_scale_count: int
    channels: int
    cells_per_brick: int
    scalar_order: str


def prepare_raster_sparse_haar_source(
    operands: RasterSparseHaarSourceOperands,
) -> tuple[HaarCoefficientMomentRelation, HaarCoefficientMomentContinuation]:
    """Return a lazy Haar relation and its zero-copy append continuation."""

    moments = operands.moments
    raster_child_moments_out(
        operands.raster_pointers,
        operands.image_sizes,
        operands.levels,
        operands.document_count,
        operands.active_scale_count,
        operands.work_group_ids,
        operands.work_local_units,
        operands.work_group_offsets,
        moments.child_sums,
        moments.normalization_spans,
        moments.pixel_sums,
        moments.pixel_square_sums,
        operands.input_scale,
        operands.channels,
    )
    raster_document_rms_from_moments_out(
        operands.image_sizes,
        operands.levels,
        operands.document_count,
        operands.active_scale_count,
        operands.work_group_offsets,
        moments.pixel_square_sums,
        moments.document_square_sums,
        moments.document_rms,
        moments.cells_per_brick,
        operands.channels,
    )
    return haar_coefficient_relation_from_child_moments(moments)


def produce_moment_sparse_haar_candidates(
    operands: MomentSparseHaarTransformOperands,
    workspace: PackedSparseHaarWorkspace,
) -> None:
    """Transcode a ragged raster stream to exact sparse Haar candidates."""

    image_sizes = operands.image_sizes
    levels = operands.levels
    document_count = operands.document_count
    active_scale_count = operands.active_scale_count
    analysis_relative_epsilon = operands.analysis_relative_epsilon
    work_group_ids = operands.work_group_ids
    work_local_units = operands.work_local_units
    work_group_offsets = operands.work_group_offsets
    coefficient_relation = operands.coefficient_relation
    maximum_scale_count = operands.maximum_scale_count

    workspace.status.zero_()
    workspace.required_row_capacity.zero_()
    workspace.required_work_capacity.zero_()
    workspace.document_square_sums.copy_(
        coefficient_relation.document_square_sums
    )
    workspace.document_rms.copy_(coefficient_relation.document_rms)
    initialize_sparse_keyed_addresses(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_count,
    )
    publish_moment_haar_bricks_out(
        coefficient_relation,
        image_sizes=image_sizes,
        levels=levels,
        analysis_relative_epsilon=analysis_relative_epsilon,
        document_rms=workspace.document_rms,
        active_document_count=document_count,
        active_scale_count=active_scale_count,
        work_group_ids=work_group_ids,
        work_local_units=work_local_units,
        output_scale_ids=workspace.contribution_scale_ids,
        output_document_ids=workspace.contribution_document_ids,
        output_ordinals=workspace.contribution_ordinals,
        output_values=workspace.contribution_values,
        output_count=workspace.contribution_count,
        required_capacity=workspace.required_work_capacity,
        status=workspace.status,
        scalar_order=operands.scalar_order,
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
    workspace.candidate_significant.fill_(True)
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
        workspace.required_work_capacity,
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
        workspace.required_row_capacity,
        workspace.status,
    )
    workspace.candidate_scale_ids.copy_(workspace.scale_ids)
    workspace.candidate_document_ids.copy_(workspace.document_ids)
    workspace.candidate_ordinals.copy_(workspace.ordinals)
    workspace.candidate_values.zero_()
    workspace.candidate_count.copy_(workspace.logical_row_count)
    gather_moment_haar_bricks_out(
        coefficient_relation,
        scale_ids=workspace.candidate_scale_ids,
        document_ids=workspace.candidate_document_ids,
        ordinals=workspace.candidate_ordinals,
        logical_count=workspace.candidate_count,
        group_offsets=work_group_offsets,
        output_values=workspace.candidate_values,
        document_capacity=image_sizes.shape[0],
        scalar_order=operands.scalar_order,
    )


def produce_packed_sparse_haar_candidates(
    operands: PackedSparseHaarTransformOperands,
    workspace: PackedSparseHaarWorkspace,
) -> None:
    """Transcode packed Haar bricks by direct Morton reads or row gathers."""

    input_values = operands.input_values
    input_group_offsets = operands.input_group_offsets
    image_sizes = operands.image_sizes
    levels = operands.levels
    document_count = operands.document_count
    analysis_relative_epsilon = operands.analysis_relative_epsilon
    active_group_control = operands.active_group_control
    morton_input = operands.morton_input
    channels = operands.channels
    cells_per_brick = operands.cells_per_brick
    scalar_order = operands.scalar_order

    workspace.status.zero_()
    workspace.required_row_capacity.zero_()
    workspace.required_work_capacity.zero_()
    packed_haar_document_rms_out(
        input_values,
        input_group_offsets,
        image_sizes,
        levels,
        active_group_control,
        document_count,
        workspace.document_square_sums,
        workspace.document_rms,
        cells_per_brick,
        channels,
    )
    initialize_sparse_keyed_rows(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.contribution_count,
    )
    packed_haar_candidates_out(
        input_values,
        input_group_offsets,
        image_sizes,
        levels,
        analysis_relative_epsilon,
        workspace.document_rms,
        active_group_control,
        workspace.contribution_scale_ids,
        workspace.contribution_document_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.contribution_count,
        workspace.required_work_capacity,
        workspace.status,
        cells_per_brick,
        channels,
        morton_input,
        scalar_order == "cell_major_component_minor",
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
    "PackedSparseHaarTransformOperands",
    "RasterSparseHaarSourceOperands",
    "MomentSparseHaarTransformOperands",
    "prepare_raster_sparse_haar_source",
    "produce_packed_sparse_haar_candidates",
    "produce_moment_sparse_haar_candidates",
]
