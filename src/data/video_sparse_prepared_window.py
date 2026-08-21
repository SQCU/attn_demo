"""Ahead-of-consumption coefficient publications for one video superwindow."""

from __future__ import annotations

import torch

from .multilod_image_level import coefficient_level_for_image
from .video_decode_compiler import (
    CompiledVideoDecodeSchedule,
)
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    allocate_avc_sparse_publication_scratch,
)
from .video_sparse_prepared_types import (
    VideoSparsePreparedPublication,
    VideoSparsePreparedSuperwindow,
    VideoSparsePublicationProgramOperands,
)
from .video_sparse_publication_program import (
    CompiledVideoSparsePublicationProgram,
)
from .video_sparse_publication_slot import (
    prepare_video_sparse_publication_slot,
)
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_query_workspace import (
    allocate_video_sparse_query_workspace,
)
from .video_sparse_superwindow import VideoSparseSampleSuperwindow
from .ztc_rejection import RejectionFamilyConfiguration


def video_sparse_superwindow_publication_count(
    resident: VideoResidentProgramGroup,
    decoding: CompiledVideoDecodeSchedule,
) -> int:
    """Return the number of retained trainer publications in one program."""

    publications = decoding.sample_publication_batch_ids[
        resident.plan.sample_rows
    ]
    return int(publications[-1] - publications[0]) + 1


def video_sparse_prepared_superwindow_signature(
    resident: VideoResidentProgramGroup,
    decoding: CompiledVideoDecodeSchedule,
    corpus: DirectVideoCorpus,
    *,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    contribution_rows_per_macroblock_scale: int,
    packet_capacity: int,
    sample_document_capacity: int,
    publication_document_capacity: int,
) -> tuple[int, ...]:
    """Return the exact allocation signature of one physical source slot."""

    media_id = resident.plan.media_id
    publication_count = video_sparse_superwindow_publication_count(
        resident, decoding
    )
    return (
        packet_capacity,
        int(corpus.image_sizes[media_id, 0]),
        int(corpus.image_sizes[media_id, 1]),
        publication_count,
        coefficient_budget,
        scale_count,
        target_coarsest_dimension,
        minimum_levels,
        cells_per_brick,
        contribution_rows_per_macroblock_scale,
        sample_document_capacity,
        publication_document_capacity,
    )


def prepare_video_sparse_superwindow(
    resident: VideoResidentProgramGroup,
    sample: VideoSparseSampleSuperwindow,
    decoding: CompiledVideoDecodeSchedule,
    scheduled_sample_ids: torch.Tensor,
    corpus: DirectVideoCorpus,
    *,
    coefficient_reference: torch.Tensor,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    contribution_rows_per_macroblock_scale: int,
    unspecified_matrix_coefficients: int,
    unspecified_full_range: bool,
    epsilon_anchors: torch.Tensor,
    epsilon_sampling_seed: int,
    epsilon_anchor_probability: float,
    epsilon_minimum_log2: float,
    epsilon_maximum_log2: float,
    rejection: RejectionFamilyConfiguration,
    publication_program: CompiledVideoSparsePublicationProgram,
    prior: VideoSparsePreparedSuperwindow | None = None,
    packet_capacity: int,
    publication_document_capacity: int,
) -> VideoSparsePreparedSuperwindow:
    """Issue every batch publication before the first one is presented."""

    media_id = resident.plan.media_id
    image_height = int(corpus.image_sizes[media_id, 0])
    image_width = int(corpus.image_sizes[media_id, 1])
    publication_ids = decoding.sample_publication_batch_ids[
        resident.plan.sample_rows
    ]
    first_publication = int(publication_ids[0])
    publication_count = int(publication_ids[-1] - publication_ids[0]) + 1
    reference = resident.program.decoded.topology.macroblocks
    topology_width = (
        corpus.maximum_macroblock_width * corpus.maximum_macroblock_height
    )
    query = (
        allocate_video_sparse_query_workspace(
            reference,
            document_count=publication_document_capacity,
            packet_count=packet_capacity,
            image_height=image_height,
            image_width=image_width,
            coefficient_budget=coefficient_budget // 2,
            scale_count=scale_count,
            target_coarsest_dimension=target_coarsest_dimension,
            minimum_levels=minimum_levels,
            cells_per_brick=cells_per_brick,
            contribution_rows_per_macroblock_scale=(
                contribution_rows_per_macroblock_scale
            ),
        )
        if prior is None
        else prior.publications[0].batch.query
    )
    scratch = (
        allocate_avc_sparse_publication_scratch(
            query.queries,
            packet_capacity=packet_capacity,
            unspecified_matrix_coefficients=unspecified_matrix_coefficients,
            unspecified_full_range=unspecified_full_range,
        )
        if prior is None
        else prior.publications[0].execution.scratch
    )
    maximum_morton_bit_count = coefficient_level_for_image(
        image_height,
        image_width,
        target_coarsest_dimension,
        minimum_levels,
    )
    program_operands = VideoSparsePublicationProgramOperands(
        first_publication=first_publication,
        resident=resident,
        sample=sample,
        decoding=decoding,
        scheduled_sample_ids=scheduled_sample_ids,
        corpus=corpus,
        coefficient_reference=coefficient_reference,
        query=query,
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
        topology_width=topology_width,
    )
    prepared = publication_program.function(
        prepare_video_sparse_publication_slot,
        program_operands,
        None if prior is None else prior.publications,
    )
    ready = prior.ready if prior is not None else torch.cuda.Event(
        blocking=False
    )
    ready.record(torch.cuda.current_stream(reference.device))
    return VideoSparsePreparedSuperwindow(
        program_slot=resident.plan.program_slot,
        first_publication_batch=first_publication,
        resident=resident,
        sample=sample,
        publications=prepared,
        ready=ready,
        physical_signature=video_sparse_prepared_superwindow_signature(
            resident,
            decoding,
            corpus,
            coefficient_budget=coefficient_budget,
            scale_count=scale_count,
            target_coarsest_dimension=target_coarsest_dimension,
            minimum_levels=minimum_levels,
            cells_per_brick=cells_per_brick,
            contribution_rows_per_macroblock_scale=(
                contribution_rows_per_macroblock_scale
            ),
            packet_capacity=packet_capacity,
            sample_document_capacity=sample.query.sample_ids.shape[0],
            publication_document_capacity=publication_document_capacity,
        ),
    )


__all__ = [
    "VideoSparsePreparedPublication",
    "VideoSparsePreparedSuperwindow",
    "prepare_video_sparse_superwindow",
    "video_sparse_prepared_superwindow_signature",
    "video_sparse_superwindow_publication_count",
]
