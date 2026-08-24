"""Issue one logical coefficient publication into one borrowed arena."""

from __future__ import annotations

import torch

from .multilod_image_level import coefficient_level_for_image
from .video_decode_compiler import CompiledVideoDecodeSchedule
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import allocate_avc_sparse_publication_scratch
from .video_sparse_prepared_types import (
    VideoSparsePreparedPublication,
    VideoSparsePreparedSuperwindow,
    VideoSparsePublicationOperands,
)
from .video_sparse_publication_slot import (
    prepare_video_sparse_publication_slot,
)
from .video_sparse_brick_workspace import allocate_video_sparse_brick_workspace
from .ztc_rejection import RejectionFamilyConfiguration


def video_sparse_publication_signature(
    window: VideoSparsePreparedSuperwindow,
    corpus: DirectVideoCorpus,
    *,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    packet_capacity: int,
    publication_document_capacity: int,
    correction_row_capacity: int,
    correction_work_capacity: int,
) -> tuple[int, ...]:
    """Return the exact physical requirements of one publication arena."""

    media_id = window.resident.plan.media_id
    return (
        window.program_slot,
        packet_capacity,
        int(corpus.image_sizes[media_id, 0]),
        int(corpus.image_sizes[media_id, 1]),
        coefficient_budget,
        scale_count,
        target_coarsest_dimension,
        minimum_levels,
        cells_per_brick,
        publication_document_capacity,
        correction_row_capacity,
        correction_work_capacity,
    )


def prepare_video_sparse_publication(
    window: VideoSparsePreparedSuperwindow,
    decoding: CompiledVideoDecodeSchedule,
    scheduled_sample_ids: torch.Tensor,
    corpus: DirectVideoCorpus,
    publication_id: int,
    *,
    coefficient_reference: torch.Tensor,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
    epsilon_anchors: torch.Tensor,
    epsilon_sampling_seed: int,
    epsilon_anchor_probability: float,
    epsilon_minimum_log2: float,
    epsilon_maximum_log2: float,
    rejection: RejectionFamilyConfiguration,
    prior: VideoSparsePreparedPublication | None,
    packet_capacity: int,
    publication_document_capacity: int,
    correction_row_capacity: int,
    correction_work_capacity: int,
) -> VideoSparsePreparedPublication:
    """Evaluate one publication while retaining at most one borrowed output."""

    media_id = window.resident.plan.media_id
    image_height = int(corpus.image_sizes[media_id, 0])
    image_width = int(corpus.image_sizes[media_id, 1])
    reference = window.resident.program.decoded.topology.macroblocks
    bricks = (
        allocate_video_sparse_brick_workspace(
            reference,
            window.program.samples.demand,
            document_count=publication_document_capacity,
            packet_count=packet_capacity,
            image_height=image_height,
            image_width=image_width,
            coefficient_budget=coefficient_budget,
            scale_count=scale_count,
            target_coarsest_dimension=target_coarsest_dimension,
            minimum_levels=minimum_levels,
            cells_per_brick=cells_per_brick,
            correction_work_capacity=correction_work_capacity,
        )
        if prior is None
        else prior.batch.bricks
    )
    scratch = (
        allocate_avc_sparse_publication_scratch(
            bricks,
            packet_capacity=packet_capacity,
            unspecified_matrix_coefficients=unspecified_matrix_coefficients,
            unspecified_full_range=unspecified_full_range,
        )
        if prior is None
        else prior.execution.scratch
    )
    maximum_morton_bit_count = coefficient_level_for_image(
        image_height,
        image_width,
        target_coarsest_dimension,
        minimum_levels,
    )
    return prepare_video_sparse_publication_slot(
        prior,
        VideoSparsePublicationOperands(
            publication_id=publication_id,
            resident=window.resident,
            program=window.program,
            decoding=decoding,
            scheduled_sample_ids=scheduled_sample_ids,
            corpus=corpus,
            coefficient_reference=coefficient_reference,
            bricks=bricks,
            scratch=scratch,
            coefficient_budget=coefficient_budget,
            scale_count=scale_count,
            maximum_morton_bit_count=maximum_morton_bit_count,
            target_coarsest_dimension=target_coarsest_dimension,
            cells_per_brick=cells_per_brick,
            epsilon_anchors=epsilon_anchors,
            epsilon_sampling_seed=epsilon_sampling_seed,
            epsilon_anchor_probability=epsilon_anchor_probability,
            epsilon_minimum_log2=epsilon_minimum_log2,
            epsilon_maximum_log2=epsilon_maximum_log2,
            rejection=rejection,
        ),
    )


__all__ = [
    "prepare_video_sparse_publication",
    "video_sparse_publication_signature",
]
