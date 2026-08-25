"""Double-buffered composition of future video resident programs."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_ring import AvcSerialProgramRing
from .video_serial_cuda import AvcMacroblockPublicationOperand
from .video_source_plan import (
    DirectVideoSourcePlan,
    select_direct_video_resident_group,
)
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_resident_execution import (
    VideoResidentProgramGroup,
    release_video_resident_program_group,
    stage_video_resident_program_group,
)


class VideoSparseHorizon(NamedTuple):
    """One future relation and two bounded resident syntax slots."""

    plan: DirectVideoSourcePlan
    ring: AvcSerialProgramRing
    groups: tuple[VideoResidentProgramGroup, ...]
    corpus: DirectVideoCorpus
    descriptors: torch.Tensor
    stream: torch.cuda.Stream
    publication: AvcMacroblockPublicationOperand


def issue_video_sparse_horizon_group(
    horizon: VideoSparseHorizon,
    program_slot: int,
) -> tuple[VideoResidentProgramGroup, VideoSparseHorizon]:
    """Issue one future resident group without a host-visible wait."""

    physical = program_slot % len(horizon.ring.slots)
    resident = horizon.groups[physical]
    release_video_resident_program_group(
        resident, horizon.ring, horizon.stream
    )
    ring = horizon.ring
    group = select_direct_video_resident_group(horizon.plan, program_slot)
    resident, ring = stage_video_resident_program_group(
        group,
        ring=ring,
        corpus=horizon.corpus,
        descriptors=horizon.descriptors,
        stream=horizon.stream,
        ring_slot=physical,
        publication=horizon.publication,
    )
    groups = list(horizon.groups)
    groups[physical] = resident
    return resident, VideoSparseHorizon(
        plan=horizon.plan,
        ring=ring,
        groups=tuple(groups),
        corpus=horizon.corpus,
        descriptors=horizon.descriptors,
        stream=horizon.stream,
        publication=horizon.publication,
    )


def claim_video_sparse_horizon_group(
    horizon: VideoSparseHorizon,
    program_slot: int,
) -> tuple[VideoResidentProgramGroup, VideoSparseHorizon]:
    """Claim one compiler-sized program through its existing stream event."""

    physical = program_slot % len(horizon.ring.slots)
    return horizon.groups[physical], horizon


def prime_video_sparse_horizon(
    horizon: VideoSparseHorizon,
) -> VideoSparseHorizon:
    """Issue as many leading groups as the bounded ring can retain."""

    program_count = int(
        horizon.plan.decoding.slot_demand_offsets.numel() - 1
    )
    group_count = min(program_count, len(horizon.ring.slots))
    groups = []
    ring = horizon.ring
    for program_slot in range(group_count):
        group = select_direct_video_resident_group(
            horizon.plan, program_slot
        )
        resident, ring = stage_video_resident_program_group(
            group,
            ring=ring,
            corpus=horizon.corpus,
            descriptors=horizon.descriptors,
            stream=horizon.stream,
            ring_slot=program_slot,
            publication=horizon.publication,
        )
        groups.append(resident)
    return VideoSparseHorizon(
        plan=horizon.plan,
        ring=ring,
        groups=tuple(groups),
        corpus=horizon.corpus,
        descriptors=horizon.descriptors,
        stream=horizon.stream,
        publication=horizon.publication,
    )


def release_video_sparse_horizon(horizon: VideoSparseHorizon) -> None:
    """Release every occupied resident slot at the horizon boundary."""

    for group in horizon.groups:
        release_video_resident_program_group(
            group, horizon.ring, horizon.stream
        )


__all__ = [
    "VideoSparseHorizon",
    "claim_video_sparse_horizon_group",
    "issue_video_sparse_horizon_group",
    "prime_video_sparse_horizon",
    "release_video_sparse_horizon",
]
