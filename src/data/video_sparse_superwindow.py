"""Resolve one future video program into its reusable reference relation."""

from __future__ import annotations

from typing import NamedTuple

from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    AvcSparseReferenceWorkspace,
    allocate_avc_sparse_reference_workspace,
    prepare_avc_sparse_reference_program_out,
)
from .video_sparse_resident_execution import VideoResidentProgramGroup


class VideoSparseProgramSuperwindow(NamedTuple):
    """A resident syntax program plus its resolved DPB/reference relation."""

    program_slot: int
    reference: AvcSparseReferenceWorkspace


def stage_video_sparse_program_superwindow(
    resident: VideoResidentProgramGroup,
    corpus: DirectVideoCorpus,
    *,
    prior: VideoSparseProgramSuperwindow | None = None,
) -> VideoSparseProgramSuperwindow:
    """Resolve DPB/reference state without constructing a sample union."""

    del corpus
    reference_workspace = (
        allocate_avc_sparse_reference_workspace(
            resident.program,
            demand_capacity=(
                resident.program.demand_access_unit_offsets.shape[0] - 1
            ),
        )
        if prior is None
        else prior.reference
    )
    references = prepare_avc_sparse_reference_program_out(
        resident.program, reference_workspace
    )
    del references
    return VideoSparseProgramSuperwindow(
        program_slot=resident.plan.program_slot,
        reference=reference_workspace,
    )


__all__ = [
    "VideoSparseProgramSuperwindow",
    "stage_video_sparse_program_superwindow",
]
