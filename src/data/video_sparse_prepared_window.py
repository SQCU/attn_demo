"""Bounded ownership for one reusable sparse-video sample program."""

from __future__ import annotations

import torch

from .video_decode_compiler import CompiledVideoDecodeSchedule
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_prepared_types import VideoSparsePreparedSuperwindow
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_superwindow import VideoSparseSampleSuperwindow


def video_sparse_superwindow_publication_bounds(
    resident: VideoResidentProgramGroup,
    decoding: CompiledVideoDecodeSchedule,
) -> tuple[int, int]:
    """Return the first trainer publication and its logical count."""

    publications = decoding.sample_publication_batch_ids[
        resident.plan.sample_rows
    ]
    first = int(publications[0])
    return first, int(publications[-1] - publications[0]) + 1


def video_sparse_prepared_superwindow_signature(
    resident: VideoResidentProgramGroup,
    corpus: DirectVideoCorpus,
    *,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    packet_capacity: int,
    sample_document_capacity: int,
) -> tuple[int, ...]:
    """Return the allocation signature of one sparse-sample ring slot."""

    media_id = resident.plan.media_id
    return (
        packet_capacity,
        int(corpus.image_sizes[media_id, 0]),
        int(corpus.image_sizes[media_id, 1]),
        coefficient_budget,
        scale_count,
        target_coarsest_dimension,
        minimum_levels,
        cells_per_brick,
        sample_document_capacity,
    )


def prepare_video_sparse_superwindow(
    resident: VideoResidentProgramGroup,
    sample: VideoSparseSampleSuperwindow,
    decoding: CompiledVideoDecodeSchedule,
    corpus: DirectVideoCorpus,
    *,
    coefficient_budget: int,
    scale_count: int,
    target_coarsest_dimension: int,
    minimum_levels: int,
    cells_per_brick: int,
    packet_capacity: int,
    sample_document_capacity: int,
    prior: VideoSparsePreparedSuperwindow | None,
) -> VideoSparsePreparedSuperwindow:
    """Publish ownership of one sample program without coefficient outputs."""

    first_publication, publication_count = (
        video_sparse_superwindow_publication_bounds(resident, decoding)
    )
    ready = (
        prior.ready
        if prior is not None
        else torch.cuda.Event(blocking=False)
    )
    device = resident.program.decoded.topology.macroblocks.device
    ready.record(torch.cuda.current_stream(device))
    return VideoSparsePreparedSuperwindow(
        program_slot=resident.plan.program_slot,
        first_publication_batch=first_publication,
        publication_count=publication_count,
        resident=resident,
        sample=sample,
        ready=ready,
        physical_signature=video_sparse_prepared_superwindow_signature(
            resident,
            corpus,
            coefficient_budget=coefficient_budget,
            scale_count=scale_count,
            target_coarsest_dimension=target_coarsest_dimension,
            minimum_levels=minimum_levels,
            cells_per_brick=cells_per_brick,
            packet_capacity=packet_capacity,
            sample_document_capacity=sample_document_capacity,
        ),
    )


__all__ = [
    "VideoSparsePreparedSuperwindow",
    "prepare_video_sparse_superwindow",
    "video_sparse_prepared_superwindow_signature",
    "video_sparse_superwindow_publication_bounds",
]
