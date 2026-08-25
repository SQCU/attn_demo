"""Construction and allocation-free issue of sparse video publications."""

from __future__ import annotations

import torch

from .video_decode_compiler import CompiledVideoDecodeSchedule
from .video_sparse_brick_schedule import CompiledVideoSparseBrickSchedule
from .video_sparse_brick_workspace import allocate_video_sparse_brick_workspace
from .video_sparse_corpus import DirectVideoCorpus
from .video_source_plan import DirectVideoPublicationRelation
from .video_sparse_decode import (
    AvcSparsePublicationWorkspace,
    allocate_avc_sparse_sample_workspace,
    allocate_avc_sparse_publication_scratch,
)
from .video_document_color import allocate_avc_document_color_workspace
from .video_sparse_prepared_types import (
    VideoSparsePreparedPublication,
    VideoSparsePreparedSuperwindow,
    VideoSparsePublicationArena,
    VideoSparsePublicationOperands,
)
from .video_sparse_publication_slot import (
    prepare_video_sparse_publication_slot_out,
)
from .video_sparse_publication_workspace import (
    allocate_video_sparse_publication_batch_workspace,
    allocate_video_sparse_publication_output,
)
from .ztc_rejection import RejectionFamilyConfiguration


def allocate_video_sparse_publication_arena(
    reference: torch.Tensor,
    *,
    sample_capacity: int,
    demand_capacity: int,
    document_capacity: int,
    packet_capacity: int,
    scale_capacity: int,
    work_capacity: int,
    row_capacity: int,
    contribution_capacity: int,
    maximum_morton_bit_count: int,
    target_coarsest_dimension: int,
    cells_per_brick: int,
    rejection: RejectionFamilyConfiguration,
    image_height: int,
    image_width: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
) -> VideoSparsePublicationArena:
    """Allocate one physical double-buffer slot from compiled high waters."""

    samples = allocate_avc_sparse_sample_workspace(
        reference,
        unique_capacity=sample_capacity,
        demand_capacity=demand_capacity,
        image_height=image_height,
        image_width=image_width,
    )
    bricks = allocate_video_sparse_brick_workspace(
        reference,
        samples.demand,
        document_capacity=document_capacity,
        packet_capacity=packet_capacity,
        scale_capacity=scale_capacity,
        work_capacity=work_capacity,
        cells_per_brick=cells_per_brick,
        contribution_capacity=contribution_capacity,
    )
    batch = allocate_video_sparse_publication_batch_workspace(
        reference,
        bricks=bricks,
        row_capacity=row_capacity,
        scale_count=scale_capacity,
        maximum_morton_bit_count=maximum_morton_bit_count,
        target_coarsest_dimension=target_coarsest_dimension,
        cells_per_brick=cells_per_brick,
        rejection_minimum_threshold_scale=(
            rejection.minimum_threshold_scale
        ),
        rejection_budget_minimum_scale=rejection.budget_minimum_scale,
    )
    return VideoSparsePublicationArena(
        batch=batch,
        execution=AvcSparsePublicationWorkspace(
            samples=samples,
            color=allocate_avc_document_color_workspace(
                reference,
                packet_capacity=packet_capacity,
                unspecified_matrix_coefficients=(
                    unspecified_matrix_coefficients
                ),
                unspecified_full_range=unspecified_full_range,
            ),
            scratch=allocate_avc_sparse_publication_scratch(bricks),
            output=allocate_video_sparse_publication_output(
                batch,
                rejection_minimum_threshold_scale=(
                    rejection.minimum_threshold_scale
                ),
            ),
        ),
        ready=torch.cuda.Event(blocking=False),
    )


def prepare_video_sparse_publication_out(
    arena: VideoSparsePublicationArena,
    window: VideoSparsePreparedSuperwindow,
    decoding: CompiledVideoDecodeSchedule,
    brick_schedule: CompiledVideoSparseBrickSchedule,
    publication: DirectVideoPublicationRelation,
    corpus: DirectVideoCorpus,
    publication_id: int,
    *,
    scale_count: int,
    epsilon_anchors: torch.Tensor,
    epsilon_sampling_seed: int,
    epsilon_anchor_probability: float,
    epsilon_minimum_log2: float,
    epsilon_maximum_log2: float,
) -> VideoSparsePreparedPublication:
    """Execute one publication without allocation or alternate behavior."""

    return prepare_video_sparse_publication_slot_out(
        arena,
        VideoSparsePublicationOperands(
            publication_id=publication_id,
            resident=window.resident,
            program=window.program,
            decoding=decoding,
            publication=publication,
            corpus=corpus,
            brick_schedule=brick_schedule,
            scale_count=scale_count,
            epsilon_anchors=epsilon_anchors,
            epsilon_sampling_seed=epsilon_sampling_seed,
            epsilon_anchor_probability=epsilon_anchor_probability,
            epsilon_minimum_log2=epsilon_minimum_log2,
            epsilon_maximum_log2=epsilon_maximum_log2,
        ),
    )


__all__ = [
    "allocate_video_sparse_publication_arena",
    "prepare_video_sparse_publication_out",
]
