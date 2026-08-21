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
    replace_avc_serial_program_ring_slot,
    required_avc_serial_slot_properties,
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
        corpus.media,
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


def resolve_video_resident_program_group(
    resident: VideoResidentProgramGroup,
    *,
    ring: AvcSerialProgramRing,
    corpus: DirectVideoCorpus,
    descriptors: torch.Tensor,
    stream: torch.cuda.Stream,
    ring_slot: int,
    macroblocks_per_packet: int,
    maximum_macroblock_width: int,
    publication: AvcMacroblockPublicationOperand,
) -> tuple[VideoResidentProgramGroup, AvcSerialProgramRing]:
    """Resolve rare physical growth after an asynchronously issued group."""

    required = required_avc_serial_slot_properties(
        ring, resident.staged_program
    )
    while required is not None:
        stream.synchronize()
        ring = replace_avc_serial_program_ring_slot(
            ring,
            resident.plan.sample_ids,
            ring_slot,
            properties=required,
            maximum_macroblock_width=maximum_macroblock_width,
            topology_macroblocks_per_packet=macroblocks_per_packet,
        )
        plan = resident.plan
        media_id = plan.media_id
        staged_program = stage_access_unit_demand(
            ring,
            descriptors,
            corpus.media,
            plan.demand,
            corpus.device_sequence_values[media_id],
            corpus.device_picture_values[media_id],
            corpus.indices[media_id].nal_length_size,
            publication,
            ring_slot,
        )
        program = await_avc_serial_program(ring, staged_program, stream)
        resident = resident._replace(
            staged_program=staged_program,
            program=program,
        )
        required = required_avc_serial_slot_properties(ring, staged_program)
    return resident, ring


def release_video_resident_program_group(
    group: VideoResidentProgramGroup,
    ring: AvcSerialProgramRing,
    stream: torch.cuda.Stream,
) -> None:
    release_avc_serial_program(ring, group.staged_program, stream)


__all__ = [
    "VideoResidentProgramGroup",
    "release_video_resident_program_group",
    "resolve_video_resident_program_group",
    "stage_video_resident_program_group",
]
