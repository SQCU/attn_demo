"""Ahead-of-consumption coefficient publications for one video superwindow."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .multilod_image_level import coefficient_level_for_image
from .video_decode_compiler import (
    CompiledVideoDecodeSchedule,
    select_video_publication_batch,
)
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    AvcSparseDecodeResult,
    AvcSparsePublicationWorkspace,
    allocate_avc_sparse_publication_scratch,
    bind_avc_sparse_publication_workspace,
)
from .video_sparse_publication_batch import (
    publish_video_sparse_batch_out,
    stage_video_sparse_publication_operands_out,
)
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_publication_workspace import (
    VideoSparseBatchWorkspace,
    allocate_video_sparse_publication_batch_workspace,
    allocate_video_sparse_publication_output,
)
from .video_sparse_query_workspace import (
    allocate_video_sparse_query_workspace,
)
from .video_sparse_superwindow import VideoSparseSampleSuperwindow
from .ztc_rejection import RejectionFamilyConfiguration


class VideoSparsePreparedPublication(NamedTuple):
    """Retained batch operands and their completed coefficient relation."""

    batch: VideoSparseBatchWorkspace
    execution: AvcSparsePublicationWorkspace
    result: AvcSparseDecodeResult


class VideoSparsePreparedSuperwindow(NamedTuple):
    """One reusable sample program and every publication which consumes it."""

    program_slot: int
    first_publication_batch: int
    resident: VideoResidentProgramGroup
    sample: VideoSparseSampleSuperwindow
    publications: tuple[VideoSparsePreparedPublication, ...]
    ready: torch.cuda.Event


def prepare_video_sparse_superwindow(
    resident: VideoResidentProgramGroup,
    sample: VideoSparseSampleSuperwindow,
    decoding: CompiledVideoDecodeSchedule,
    scheduled_sample_ids: torch.Tensor,
    corpus: DirectVideoCorpus,
    *,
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
    packet_count = resident.staged_program.packet_count
    topology_width = (
        corpus.maximum_macroblock_width * corpus.maximum_macroblock_height
    )
    first_sample_rows = select_video_publication_batch(
        decoding, first_publication
    )
    document_count = first_sample_rows.numel()
    query = allocate_video_sparse_query_workspace(
        reference,
        document_count=document_count,
        packet_count=packet_count,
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
    scratch = allocate_avc_sparse_publication_scratch(
        query.queries,
        packet_capacity=packet_count,
        unspecified_matrix_coefficients=unspecified_matrix_coefficients,
        unspecified_full_range=unspecified_full_range,
    )
    maximum_morton_bit_count = coefficient_level_for_image(
        image_height,
        image_width,
        target_coarsest_dimension,
        minimum_levels,
    )
    prepared: list[VideoSparsePreparedPublication] = []
    for local_publication in range(publication_count):
        publication_id = first_publication + local_publication
        sample_rows = select_video_publication_batch(
            decoding, publication_id
        )
        program_rows = decoding.sample_program_rows[sample_rows]
        batch = allocate_video_sparse_publication_batch_workspace(
            reference,
            query=query,
            image_height=image_height,
            image_width=image_width,
            coefficient_budget=coefficient_budget,
            scale_count=scale_count,
            maximum_morton_bit_count=maximum_morton_bit_count,
            target_coarsest_dimension=target_coarsest_dimension,
            cells_per_brick=cells_per_brick,
            rejection_minimum_threshold_scale=(
                rejection.minimum_threshold_scale
            ),
            rejection_budget_minimum_scale=rejection.budget_minimum_scale,
        )
        stage_video_sparse_publication_operands_out(
            batch,
            sample_ids=scheduled_sample_ids[sample_rows],
            document_packet_ids=(
                resident.plan.document_packet_ids[program_rows]
            ),
            sampled_packet_ids=(
                resident.plan.demand.sampled_packet_ids[program_rows]
            ),
            image_height=image_height,
            image_width=image_width,
            media_id=media_id,
            artifact_id=corpus.records[media_id].artifact_id,
            epsilon_anchors=epsilon_anchors,
            epsilon_sampling_seed=epsilon_sampling_seed,
            epsilon_anchor_probability=epsilon_anchor_probability,
            epsilon_minimum_log2=epsilon_minimum_log2,
            epsilon_maximum_log2=epsilon_maximum_log2,
            rejection=rejection,
        )
        execution = bind_avc_sparse_publication_workspace(
            scratch,
            allocate_video_sparse_publication_output(
                batch,
                rejection_minimum_threshold_scale=(
                    rejection.minimum_threshold_scale
                ),
            ),
        )
        prepared.append(
            VideoSparsePreparedPublication(
                batch=batch,
                execution=execution,
                result=publish_video_sparse_batch_out(
                    resident,
                    sample.samples,
                    batch,
                    execution,
                    topology_macroblocks_per_packet=topology_width,
                ),
            )
        )
    ready = torch.cuda.Event(blocking=False)
    ready.record(torch.cuda.current_stream(reference.device))
    return VideoSparsePreparedSuperwindow(
        program_slot=resident.plan.program_slot,
        first_publication_batch=first_publication,
        resident=resident,
        sample=sample,
        publications=tuple(prepared),
        ready=ready,
    )


__all__ = [
    "VideoSparsePreparedPublication",
    "VideoSparsePreparedSuperwindow",
    "prepare_video_sparse_superwindow",
]
