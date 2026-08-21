"""Stage one future-width AVC syntax program without sample residency."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_cuda import AvcMacroblockPublicationOperand
from .video_serial_pipeline import stage_access_unit_demand
from .video_serial_ring import (
    AvcScheduledVideoProgram,
    AvcSerialProgramRing,
    StagedAvcSerialProgram,
    await_avc_serial_program,
    release_avc_serial_program,
)
from .video_source_plan import DirectVideoResidentGroup
from .video_sparse_corpus import DirectVideoCorpus


class VideoResidentProgramGroup(NamedTuple):
    """One lowered syntax program shared by bounded sample windows."""

    plan: DirectVideoResidentGroup
    staged_program: StagedAvcSerialProgram
    program: AvcScheduledVideoProgram


def stage_video_resident_program_group(
    group: DirectVideoResidentGroup,
    *,
    ring: AvcSerialProgramRing,
    corpus: DirectVideoCorpus,
    descriptors: torch.Tensor,
    stream: torch.cuda.Stream,
    ring_slot: int,
    publication: AvcMacroblockPublicationOperand,
) -> tuple[VideoResidentProgramGroup, AvcSerialProgramRing]:
    """Issue one complete syntax program without reconstructing samples."""

    media_id = group.media_id
    staged_program = stage_access_unit_demand(
        ring,
        descriptors,
        group.encoded,
        group.demand,
        corpus.device_sequence_values[media_id],
        corpus.device_picture_values[media_id],
        corpus.indices[media_id].nal_length_size,
        publication,
        ring_slot,
    )
    program = await_avc_serial_program(ring, staged_program, stream)
    return (
        VideoResidentProgramGroup(
            plan=group,
            staged_program=staged_program,
            program=program,
        ),
        ring,
    )


def release_video_resident_program_group(
    group: VideoResidentProgramGroup,
    ring: AvcSerialProgramRing,
    stream: torch.cuda.Stream,
) -> None:
    release_avc_serial_program(ring, group.staged_program, stream)


__all__ = [
    "VideoResidentProgramGroup",
    "release_video_resident_program_group",
    "stage_video_resident_program_group",
]
