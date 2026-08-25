"""One authored transition between resident sparse-video program slots."""

from __future__ import annotations

import torch

from .video_sparse_horizon import (
    VideoSparseHorizon,
    issue_video_sparse_horizon_group,
)
from .video_sparse_prepared_types import VideoSparsePreparedSuperwindow
from .video_sparse_prepared_window import prepare_video_sparse_superwindow_out
from .video_sparse_source_types import VideoSparseSourceResources
from .video_sparse_superwindow import (
    VideoSparseProgramSuperwindow,
    stage_video_sparse_program_superwindow_out,
)


def replace_video_sparse_program_window(
    values: tuple[VideoSparsePreparedSuperwindow, ...],
    index: int,
    value: VideoSparsePreparedSuperwindow,
) -> tuple[VideoSparsePreparedSuperwindow, ...]:
    """Return the next fixed-width ring value after one slot transition."""

    return values[:index] + (value,) + values[index + 1 :]


def stage_video_sparse_program_window_out(
    resident,
    arena: VideoSparseProgramSuperwindow,
    ready: torch.cuda.Event,
    plan,
    corpus,
) -> VideoSparsePreparedSuperwindow:
    """Fill one already-owned resident sample slot on its producer stream."""

    program = stage_video_sparse_program_superwindow_out(
        resident,
        arena,
        plan,
        corpus,
    )
    return prepare_video_sparse_superwindow_out(
        resident,
        program,
        arena,
        ready=ready,
    )


def issue_video_sparse_program_window_out(
    resources: VideoSparseSourceResources,
    horizon: VideoSparseHorizon,
    windows: tuple[VideoSparsePreparedSuperwindow, ...],
    program_slot: int,
) -> tuple[
    VideoSparseHorizon,
    tuple[VideoSparsePreparedSuperwindow, ...],
    VideoSparsePreparedSuperwindow,
]:
    """Execute one compiler-authored ring transition without alternate paths."""

    physical = program_slot % len(windows)
    resident, horizon = issue_video_sparse_horizon_group(
        horizon, program_slot
    )
    previous = windows[physical]
    ring_slot = horizon.ring.slots[physical]
    with torch.cuda.device(resources.device), torch.cuda.stream(
        ring_slot.producer_stream
    ):
        window = stage_video_sparse_program_window_out(
            resident,
            previous.arena,
            previous.ready,
            horizon.plan,
            horizon.corpus,
        )
    return (
        horizon,
        replace_video_sparse_program_window(windows, physical, window),
        window,
    )


__all__ = [
    "issue_video_sparse_program_window_out",
    "replace_video_sparse_program_window",
    "stage_video_sparse_program_window_out",
]
