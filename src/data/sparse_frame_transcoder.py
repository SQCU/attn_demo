"""One sparse Haar publication pipeline for raster and coefficient ingress."""

from __future__ import annotations

import torch

from .analytic_sparse_haar import PackedSparseHaarWorkspace
from .analytic_sparse_haar_triton import publish_sparse_haar_candidates
from .sparse_frame_ingress_cute import (
    packed_haar_candidates_out,
    packed_haar_document_rms_out,
    raster_document_rms_out,
    raster_haar_retained_values_out,
    raster_haar_significant_keys_out,
    raster_work_group_counts_out,
)
from .sparse_haar_functional import (
    initialize_sparse_keyed_rows,
    scatter_sparse_ztc_closure,
    stable_reduce_sparse_keyed_sums,
)


def prepare_raster_work_groups(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    document_count: torch.Tensor,
    active_scale_count: torch.Tensor,
    work_group_counts: torch.Tensor,
    work_group_offsets: torch.Tensor,
    active_group_control: torch.Tensor,
    cells_per_brick: int,
) -> None:
    """Publish the scale-parallel schedule without host-shaped temporaries."""

    raster_work_group_counts_out(
        image_sizes,
        levels,
        document_count,
        active_scale_count,
        work_group_counts,
        active_group_control,
        cells_per_brick,
    )
    flat = work_group_counts.reshape(-1)
    work_group_offsets[0].zero_()
    torch.cumsum(flat, dim=0, out=work_group_offsets[1 : flat.numel() + 1])


def execute_raster_haar_ingress(
    raster_values: torch.Tensor,
    raster_offsets: torch.Tensor,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    document_count: torch.Tensor,
    active_scale_count: torch.Tensor,
    analysis_relative_epsilon: torch.Tensor,
    work_group_counts: torch.Tensor,
    work_group_offsets: torch.Tensor,
    active_group_control: torch.Tensor,
    workspace: PackedSparseHaarWorkspace,
    *,
    input_scale: float,
    maximum_scale_count: int,
    channels: int,
    cells_per_brick: int,
) -> None:
    """Transcode a ragged raster tensor without a dense coefficient carrier."""

    workspace.status.zero_()
    workspace.required_row_capacity.zero_()
    workspace.required_work_capacity.zero_()
    prepare_raster_work_groups(
        image_sizes,
        levels,
        document_count,
        active_scale_count,
        work_group_counts,
        work_group_offsets,
        active_group_control,
        cells_per_brick,
    )
    raster_document_rms_out(
        raster_values,
        raster_offsets,
        image_sizes,
        document_count,
        workspace.document_square_sums,
        workspace.document_rms,
        input_scale,
        channels,
    )
    initialize_sparse_keyed_rows(
        workspace.contribution_document_ids,
        workspace.contribution_scale_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.contribution_count,
    )
    raster_haar_significant_keys_out(
        raster_values,
        raster_offsets,
        image_sizes,
        levels,
        analysis_relative_epsilon,
        workspace.document_rms,
        work_group_offsets,
        active_group_control,
        workspace.contribution_scale_ids,
        workspace.contribution_document_ids,
        workspace.contribution_ordinals,
        workspace.contribution_values,
        workspace.contribution_count,
        workspace.required_work_capacity,
        workspace.status,
        input_scale,
        cells_per_brick,
        channels,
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
    workspace.candidate_scale_ids.copy_(workspace.scale_ids)
    workspace.candidate_document_ids.copy_(workspace.document_ids)
    workspace.candidate_ordinals.copy_(workspace.ordinals)
    workspace.candidate_values.zero_()
    workspace.candidate_count.copy_(workspace.logical_row_count)
    raster_haar_retained_values_out(
        raster_values,
        raster_offsets,
        image_sizes,
        levels,
        analysis_relative_epsilon,
        workspace.document_rms,
        work_group_offsets,
        active_group_control,
        workspace.candidate_scale_ids,
        workspace.candidate_document_ids,
        workspace.candidate_ordinals,
        workspace.candidate_values,
        workspace.candidate_count,
        workspace.required_work_capacity,
        workspace.status,
        input_scale,
        cells_per_brick,
        channels,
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


def execute_packed_haar_ingress(
    input_values: torch.Tensor,
    input_group_offsets: torch.Tensor,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    document_count: torch.Tensor,
    analysis_relative_epsilon: torch.Tensor,
    active_group_control: torch.Tensor,
    workspace: PackedSparseHaarWorkspace,
    *,
    morton_input: bool,
    maximum_scale_count: int,
    channels: int,
    cells_per_brick: int,
) -> None:
    """Transcode packed Haar bricks by direct Morton reads or row gathers."""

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


__all__ = [
    "execute_packed_haar_ingress",
    "execute_raster_haar_ingress",
    "prepare_raster_work_groups",
]
