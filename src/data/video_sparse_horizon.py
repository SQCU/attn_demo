"""Double-buffered composition of future video resident programs."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_ring import (
    AvcSerialProgramRing,
    avc_serial_slot_properties_contain,
    replace_avc_serial_program_ring_slot,
    union_avc_serial_slot_properties,
)
from .video_serial_cuda import AvcMacroblockPublicationOperand
from .video_source_plan import (
    DirectVideoSourcePlan,
    select_avc_program_storage,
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
    groups: tuple[VideoResidentProgramGroup | None, ...]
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
    if resident is not None and resident.plan.program_slot == program_slot:
        return resident, horizon
    if resident is not None:
        release_video_resident_program_group(
            resident, horizon.ring, horizon.stream
        )
    corpus = horizon.corpus
    ring = horizon.ring
    required = select_avc_program_storage(
        horizon.plan.program_storage, program_slot
    )
    available = ring.slots[physical].properties
    if not avc_serial_slot_properties_contain(available, required):
        ring = replace_avc_serial_program_ring_slot(
            ring,
            horizon.publication.publish_all,
            physical,
            properties=union_avc_serial_slot_properties(
                available, required
            ),
            maximum_macroblock_width=corpus.maximum_macroblock_width,
            topology_macroblocks_per_packet=(
                corpus.maximum_macroblock_width
                * corpus.maximum_macroblock_height
            ),
        )
    group = select_direct_video_resident_group(horizon.plan, program_slot)
    resident, ring = stage_video_resident_program_group(
        group,
        ring=ring,
        corpus=corpus,
        descriptors=horizon.descriptors,
        stream=horizon.stream,
        ring_slot=physical,
        publication=horizon.publication,
    )
    groups = (
        (resident, horizon.groups[1])
        if physical == 0
        else (horizon.groups[0], resident)
    )
    return resident, VideoSparseHorizon(
        plan=horizon.plan,
        ring=ring,
        groups=groups,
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

    resident, horizon = issue_video_sparse_horizon_group(
        horizon, program_slot
    )
    return resident, horizon


def prime_video_sparse_horizon(
    horizon: VideoSparseHorizon,
) -> VideoSparseHorizon:
    """Issue as many leading groups as the bounded ring can retain."""

    program_count = int(
        horizon.plan.decoding.slot_demand_offsets.numel() - 1
    )
    if program_count > 0:
        _resident, horizon = issue_video_sparse_horizon_group(horizon, 0)
    if program_count > 1:
        _resident, horizon = issue_video_sparse_horizon_group(horizon, 1)
    return horizon


def release_video_sparse_horizon(horizon: VideoSparseHorizon) -> None:
    """Release every occupied resident slot at the horizon boundary."""

    first, second = horizon.groups
    if first is not None:
        release_video_resident_program_group(
            first, horizon.ring, horizon.stream
        )
    if second is not None:
        release_video_resident_program_group(
            second, horizon.ring, horizon.stream
        )


__all__ = [
    "VideoSparseHorizon",
    "claim_video_sparse_horizon_group",
    "issue_video_sparse_horizon_group",
    "prime_video_sparse_horizon",
    "release_video_sparse_horizon",
]
