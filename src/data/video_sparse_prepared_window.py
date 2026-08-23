"""Bounded ownership for one reusable sparse-video sample program."""

from __future__ import annotations

import torch

from .video_decode_compiler import CompiledVideoDecodeSchedule
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_prepared_types import VideoSparsePreparedSuperwindow
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_decode import (
    allocate_avc_sparse_reference_workspace,
    prepare_avc_sparse_reference_program_out,
)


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
) -> tuple[int, ...]:
    """Return the physical signature of one resident reference program."""

    media_id = resident.plan.media_id
    return (
        resident.program.demand_access_unit_offsets.shape[0] - 1,
        int(corpus.image_sizes[media_id, 0]),
        int(corpus.image_sizes[media_id, 1]),
        resident.program.decoded.slices.values.shape[0],
        resident.program.decoded.topology.macroblocks.shape[0],
    )


def prepare_video_sparse_superwindow(
    resident: VideoResidentProgramGroup,
    decoding: CompiledVideoDecodeSchedule,
    corpus: DirectVideoCorpus,
    *,
    prior: VideoSparsePreparedSuperwindow | None,
) -> VideoSparsePreparedSuperwindow:
    """Resolve and retain only syntax/reference IR for one future window."""

    first_publication, publication_count = (
        video_sparse_superwindow_publication_bounds(resident, decoding)
    )
    reference = (
        allocate_avc_sparse_reference_workspace(
            resident.program,
            demand_capacity=(
                resident.program.demand_access_unit_offsets.shape[0] - 1
            ),
        )
        if prior is None
        else prior.reference
    )
    prepare_avc_sparse_reference_program_out(resident.program, reference)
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
        reference=reference,
        ready=ready,
        physical_signature=video_sparse_prepared_superwindow_signature(
            resident,
            corpus,
        ),
    )


__all__ = [
    "VideoSparsePreparedSuperwindow",
    "prepare_video_sparse_superwindow",
    "video_sparse_prepared_superwindow_signature",
    "video_sparse_superwindow_publication_bounds",
]
