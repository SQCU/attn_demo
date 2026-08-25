"""Retained Haar/ZTC/rejection storage for sparse video publications."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarWorkspace,
    allocate_sparse_haar_workspace,
    bind_sparse_haar_producer_arena,
    empty_source_metadata_program,
)
from .sparse_coefficient_rejection import (
    compile_ground_truth_epsilon_rejection,
)
from .sparse_coefficient_rejection_kernels import (
    allocate_sampled_epsilon_publication_arena,
)
from .video_sparse_coefficient_publication import (
    AvcSparseCoefficientPublicationOperands,
)
from .video_sparse_decode import AvcSparsePublicationOutput
from .video_sparse_brick_workspace import VideoSparseBrickWorkspace


VIDEO_SOURCE_KIND = 3
VIDEO_PROVENANCE_I64_WIDTH = 4


class VideoSparseBatchWorkspace(NamedTuple):
    """One retained output arena over one borrowed coefficient-brick relation."""

    bricks: VideoSparseBrickWorkspace
    relative_epsilon: torch.Tensor
    analysis_relative_epsilon: torch.Tensor
    log_relative_epsilon: torch.Tensor
    rejection_w_own: torch.Tensor
    rejection_w_sibling_deviation: torch.Tensor
    rejection_w_concentration: torch.Tensor
    rejection_budget: torch.Tensor
    rejection_tiebreak_seed: torch.Tensor
    provenance_i64: torch.Tensor
    provenance_offsets: torch.Tensor
    color_transforms: torch.Tensor
    haar: PackedSparseHaarWorkspace
    publication: AvcSparseCoefficientPublicationOperands


def allocate_video_sparse_publication_batch_workspace(
    reference: torch.Tensor,
    *,
    bricks: VideoSparseBrickWorkspace,
    row_capacity: int,
    scale_count: int,
    maximum_morton_bit_count: int,
    target_coarsest_dimension: int,
    cells_per_brick: int,
    rejection_minimum_threshold_scale: int,
    rejection_budget_minimum_scale: int,
) -> VideoSparseBatchWorkspace:
    """Allocate one retained output without color/moment execution scratch."""

    device = reference.device
    document_count = bricks.sample_ids.shape[0]
    haar = allocate_sparse_haar_workspace(
        reference,
        row_capacity=row_capacity,
        work_capacity=max(row_capacity * cells_per_brick, 1),
        text_tile_capacity=1,
        text_point_capacity=1,
        document_capacity=document_count,
        maximum_scale_count=scale_count,
        physical_row_width=3 * 3 * cells_per_brick,
        cells_per_brick=cells_per_brick,
    )
    relative_epsilon = torch.empty(
        document_count, dtype=torch.float32, device=device
    )
    analysis_relative_epsilon = torch.empty_like(relative_epsilon)
    log_relative_epsilon = torch.empty_like(relative_epsilon)
    rejection_weights = torch.empty(
        3, document_count, dtype=torch.float32, device=device
    )
    rejection_integers = torch.empty(
        2, document_count, dtype=torch.int64, device=device
    )
    provenance_i64 = torch.empty(
        document_count,
        VIDEO_PROVENANCE_I64_WIDTH,
        dtype=torch.int64,
        device=device,
    )
    geometry = PackedAnalyticFieldGeometry(
        image_sizes=bricks.image_sizes,
        levels=bricks.levels,
        relative_epsilon=relative_epsilon,
        analysis_relative_epsilon=analysis_relative_epsilon,
        log_relative_epsilon=log_relative_epsilon,
        support_document_ids=torch.arange(
            document_count, dtype=torch.int64, device=device
        ),
        support_bounds=torch.empty(
            document_count, 4, dtype=torch.int64, device=device
        ),
        source_kind_ids=torch.full(
            (document_count,),
            VIDEO_SOURCE_KIND,
            dtype=torch.int64,
            device=device,
        ),
        source_artifact_ids=provenance_i64[:, 3],
        source_parameter_bytes=provenance_i64.view(torch.uint8).reshape(-1),
        source_parameter_offsets=(
            torch.arange(document_count + 1, dtype=torch.int64, device=device)
            * VIDEO_PROVENANCE_I64_WIDTH
            * 8
        ),
        public_metadata_program=empty_source_metadata_program(
            document_count, device=device
        ),
        maximum_scale_count=scale_count,
        maximum_morton_bit_count=max(maximum_morton_bit_count, 1),
        maximum_root_row_count=(
            target_coarsest_dimension**2 + cells_per_brick - 1
        ) // cells_per_brick,
        channels=3,
        cells_per_brick=cells_per_brick,
    )
    output = bind_sparse_haar_producer_arena(
        geometry,
        haar,
        rejection_w_own=rejection_weights[0],
        rejection_w_sibling_deviation=rejection_weights[1],
        rejection_w_concentration=rejection_weights[2],
        rejection_budget=rejection_integers[0],
        rejection_tiebreak_seed=rejection_integers[1],
        rejection_minimum_threshold_scale=rejection_minimum_threshold_scale,
        rejection_budget_minimum_scale=rejection_budget_minimum_scale,
    )
    publication = AvcSparseCoefficientPublicationOperands(
        geometry=geometry,
        output=output,
        document_count=bricks.active_document_count,
        active_scale_count=bricks.active_scale_count,
        work_group_ids=bricks.program.work.group_ids,
        work_local_units=bricks.program.work.local_units,
        work_group_offsets=bricks.program.work.group_offsets,
    )
    return VideoSparseBatchWorkspace(
        bricks=bricks,
        relative_epsilon=relative_epsilon,
        analysis_relative_epsilon=analysis_relative_epsilon,
        log_relative_epsilon=log_relative_epsilon,
        rejection_w_own=rejection_weights[0],
        rejection_w_sibling_deviation=rejection_weights[1],
        rejection_w_concentration=rejection_weights[2],
        rejection_budget=rejection_integers[0],
        rejection_tiebreak_seed=rejection_integers[1],
        provenance_i64=provenance_i64,
        provenance_offsets=geometry.source_parameter_offsets,
        color_transforms=torch.empty(
            document_count, 3, 4, dtype=torch.float32, device=device
        ),
        haar=haar,
        publication=publication,
    )


def bind_video_sparse_publication_batch_workspace(
    arena: VideoSparseBatchWorkspace,
    bricks: VideoSparseBrickWorkspace,
    *,
    row_capacity: int,
) -> VideoSparseBatchWorkspace:
    """Bind exact document/work/output views to one retained arena."""

    documents = bricks.sample_ids.shape[0]
    original = arena.publication.geometry
    metadata = original.public_metadata_program
    geometry = PackedAnalyticFieldGeometry(
        image_sizes=bricks.image_sizes,
        levels=bricks.levels,
        relative_epsilon=arena.relative_epsilon.narrow(0, 0, documents),
        analysis_relative_epsilon=arena.analysis_relative_epsilon.narrow(
            0, 0, documents
        ),
        log_relative_epsilon=arena.log_relative_epsilon.narrow(
            0, 0, documents
        ),
        support_document_ids=original.support_document_ids.narrow(
            0, 0, documents
        ),
        support_bounds=original.support_bounds.narrow(0, 0, documents),
        source_kind_ids=original.source_kind_ids.narrow(0, 0, documents),
        source_artifact_ids=arena.provenance_i64[:documents, 3],
        source_parameter_bytes=(
            arena.provenance_i64.narrow(0, 0, documents)
            .view(torch.uint8)
            .reshape(-1)
        ),
        source_parameter_offsets=arena.provenance_offsets.narrow(
            0, 0, documents + 1
        ),
        public_metadata_program=metadata._replace(
            document_row_offsets=metadata.document_row_offsets.narrow(
                0, 0, documents + 1
            )
        ),
        maximum_scale_count=original.maximum_scale_count,
        maximum_morton_bit_count=original.maximum_morton_bit_count,
        maximum_root_row_count=original.maximum_root_row_count,
        channels=original.channels,
        cells_per_brick=original.cells_per_brick,
    )
    rejection_weights = (
        arena.rejection_w_own.narrow(0, 0, documents),
        arena.rejection_w_sibling_deviation.narrow(0, 0, documents),
        arena.rejection_w_concentration.narrow(0, 0, documents),
    )
    output = bind_sparse_haar_producer_arena(
        geometry,
        arena.haar,
        row_count=row_capacity,
        rejection_w_own=rejection_weights[0],
        rejection_w_sibling_deviation=rejection_weights[1],
        rejection_w_concentration=rejection_weights[2],
        rejection_budget=arena.rejection_budget.narrow(0, 0, documents),
        rejection_tiebreak_seed=arena.rejection_tiebreak_seed.narrow(
            0, 0, documents
        ),
        rejection_minimum_threshold_scale=(
            arena.publication.output.rejection_minimum_threshold_scale
        ),
        rejection_budget_minimum_scale=(
            arena.publication.output.rejection_budget_minimum_scale
        ),
    )
    publication = AvcSparseCoefficientPublicationOperands(
        geometry=geometry,
        output=output,
        document_count=bricks.active_document_count,
        active_scale_count=bricks.active_scale_count,
        work_group_ids=bricks.program.work.group_ids,
        work_local_units=bricks.program.work.local_units,
        work_group_offsets=bricks.program.work.group_offsets,
    )
    return VideoSparseBatchWorkspace(
        bricks=bricks,
        relative_epsilon=geometry.relative_epsilon,
        analysis_relative_epsilon=geometry.analysis_relative_epsilon,
        log_relative_epsilon=geometry.log_relative_epsilon,
        rejection_w_own=rejection_weights[0],
        rejection_w_sibling_deviation=rejection_weights[1],
        rejection_w_concentration=rejection_weights[2],
        rejection_budget=output.rejection_budget,
        rejection_tiebreak_seed=output.rejection_tiebreak_seed,
        provenance_i64=arena.provenance_i64.narrow(0, 0, documents),
        provenance_offsets=geometry.source_parameter_offsets,
        color_transforms=arena.color_transforms.narrow(0, 0, documents),
        haar=arena.haar,
        publication=publication,
    )


def allocate_video_sparse_publication_output(
    batch: VideoSparseBatchWorkspace,
    *,
    rejection_minimum_threshold_scale: int,
) -> AvcSparsePublicationOutput:
    """Bind one retained batch to the shared rejection functional storage."""

    row_capacity = batch.haar.row_capacity
    document_count = batch.bricks.sample_ids.shape[0]
    scale_count = batch.haar.maximum_scale_count
    return AvcSparsePublicationOutput(
        publication=batch.publication,
        haar=batch.haar,
        rejection=compile_ground_truth_epsilon_rejection(
            row_count=row_capacity,
            document_count=document_count,
            scale_count=scale_count,
            minimum_threshold_scale=rejection_minimum_threshold_scale,
        ),
        rejection_arena=allocate_sampled_epsilon_publication_arena(
            batch.haar.values,
            row_capacity=row_capacity,
            scale_capacity=scale_count,
            document_capacity=document_count,
        ),
    )


__all__ = [
    "VIDEO_PROVENANCE_I64_WIDTH",
    "VIDEO_SOURCE_KIND",
    "VideoSparseBatchWorkspace",
    "allocate_video_sparse_publication_batch_workspace",
    "allocate_video_sparse_publication_output",
    "bind_video_sparse_publication_batch_workspace",
]
