"""Resolve one future video program into its reusable reference relation."""

from __future__ import annotations

from typing import NamedTuple

from .video_sparse_decode import (
    AvcSparseReferenceWorkspace,
    allocate_avc_sparse_reference_workspace,
    prepare_avc_sparse_reference_program_out,
)
from .video_sparse_resident_execution import VideoResidentProgramGroup


class VideoSparseProgramSuperwindow(NamedTuple):
    """One resident syntax/reference program; no reconstructed sample state."""

    program_slot: int
    reference: AvcSparseReferenceWorkspace


def allocate_video_sparse_program_superwindow(
    resident: VideoResidentProgramGroup,
    *,
    demand_capacity: int,
) -> VideoSparseProgramSuperwindow:
    """Allocate only the resident reference relation before program issue."""

    reference_workspace = allocate_avc_sparse_reference_workspace(
        resident.program,
        demand_capacity=demand_capacity,
    )
    return VideoSparseProgramSuperwindow(
        program_slot=-1,
        reference=reference_workspace,
    )


def stage_video_sparse_program_superwindow_out(
    resident: VideoResidentProgramGroup,
    arena: VideoSparseProgramSuperwindow,
) -> VideoSparseProgramSuperwindow:
    """Fill one allocated slot with the reusable reference program only."""

    prepare_avc_sparse_reference_program_out(
        resident.program, arena.reference
    )
    return VideoSparseProgramSuperwindow(
        program_slot=resident.plan.program_slot,
        reference=arena.reference,
    )


__all__ = [
    "VideoSparseProgramSuperwindow",
    "allocate_video_sparse_program_superwindow",
    "stage_video_sparse_program_superwindow_out",
]
