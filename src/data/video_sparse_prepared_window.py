"""Bounded ownership for one reusable sparse-video syntax program."""

from __future__ import annotations

import torch
from .video_sparse_prepared_types import VideoSparsePreparedSuperwindow
from .video_sparse_resident_execution import VideoResidentProgramGroup
from .video_sparse_superwindow import VideoSparseProgramSuperwindow


def video_sparse_superwindow_publication_bounds(
    resident: VideoResidentProgramGroup,
) -> tuple[int, int]:
    """Return the first trainer publication and its logical count."""

    return (
        resident.plan.first_publication_batch,
        resident.plan.publication_count,
    )


def prepare_video_sparse_superwindow_out(
    resident: VideoResidentProgramGroup,
    program: VideoSparseProgramSuperwindow,
    arena: VideoSparseProgramSuperwindow,
    *,
    ready: torch.cuda.Event,
) -> VideoSparsePreparedSuperwindow:
    """Publish ownership of one resident program without coefficient outputs."""

    first_publication, publication_count = (
        video_sparse_superwindow_publication_bounds(resident)
    )
    device = resident.program.decoded.topology.macroblocks.device
    ready.record(torch.cuda.current_stream(device))
    return VideoSparsePreparedSuperwindow(
        program_slot=resident.plan.program_slot,
        first_publication_batch=first_publication,
        publication_count=publication_count,
        resident=resident,
        arena=arena,
        program=program,
        ready=ready,
    )


__all__ = [
    "VideoSparsePreparedSuperwindow",
    "prepare_video_sparse_superwindow_out",
    "video_sparse_superwindow_publication_bounds",
]
