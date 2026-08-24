"""Bounded ownership for one reusable sparse-video syntax program."""

from __future__ import annotations

import torch

from .video_decode_compiler import CompiledVideoDecodeSchedule
from .video_sparse_prepared_types import VideoSparsePreparedSuperwindow
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_superwindow import VideoSparseProgramSuperwindow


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
    *,
    packet_capacity: int,
    sample_capacity: int,
) -> tuple[int, ...]:
    """Return the allocation signature of one syntax/reference ring slot."""

    return (
        packet_capacity,
        resident.program.demand_access_unit_offsets.shape[0] - 1,
        sample_capacity,
    )


def prepare_video_sparse_superwindow(
    resident: VideoResidentProgramGroup,
    program: VideoSparseProgramSuperwindow,
    decoding: CompiledVideoDecodeSchedule,
    *,
    packet_capacity: int,
    sample_capacity: int,
    prior: VideoSparsePreparedSuperwindow | None,
) -> VideoSparsePreparedSuperwindow:
    """Publish ownership of one resident program without coefficient outputs."""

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
        program=program,
        ready=ready,
        physical_signature=video_sparse_prepared_superwindow_signature(
            resident,
            packet_capacity=packet_capacity,
            sample_capacity=sample_capacity,
        ),
    )


__all__ = [
    "VideoSparsePreparedSuperwindow",
    "prepare_video_sparse_superwindow",
    "video_sparse_prepared_superwindow_signature",
    "video_sparse_superwindow_publication_bounds",
]
