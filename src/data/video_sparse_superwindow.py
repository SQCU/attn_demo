"""Resolve one future video program into its reusable reference relation."""

from __future__ import annotations

from typing import NamedTuple

from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    AvcSparseReferenceWorkspace,
    AvcSparseSampleWorkspace,
    allocate_avc_sparse_reference_workspace,
    allocate_avc_sparse_sample_workspace,
    prepare_avc_sparse_reference_program_out,
)
from .video_sparse_demand import initialize_avc_sparse_demand_relation_out
from .video_sparse_resident_execution import VideoResidentProgramGroup


class VideoSparseProgramSuperwindow(NamedTuple):
    """A resident syntax program plus its resolved DPB/reference relation."""

    program_slot: int
    reference: AvcSparseReferenceWorkspace
    samples: AvcSparseSampleWorkspace


def stage_video_sparse_program_superwindow(
    resident: VideoResidentProgramGroup,
    corpus: DirectVideoCorpus,
    *,
    sample_capacity: int,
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
    samples = (
        allocate_avc_sparse_sample_workspace(
            resident.program.decoded.topology.macroblocks,
            unique_capacity=sample_capacity,
            demand_capacity=(
                resident.program.demand_access_unit_offsets.shape[0] - 1
            ),
        )
        if prior is None
        else prior.samples
    )
    if prior is not None:
        initialize_avc_sparse_demand_relation_out(
            samples.demand, samples.samples.states
        )
    return VideoSparseProgramSuperwindow(
        program_slot=resident.plan.program_slot,
        reference=reference_workspace,
        samples=samples,
    )


__all__ = [
    "VideoSparseProgramSuperwindow",
    "stage_video_sparse_program_superwindow",
]
