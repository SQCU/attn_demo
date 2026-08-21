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
    resolve_video_resident_program_group,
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
    resident, ring = stage_video_resident_program_group(
        select_direct_video_resident_group(horizon.plan, program_slot),
        ring=ring,
        corpus=corpus,
        descriptors=horizon.descriptors,
        stream=horizon.stream,
        ring_slot=physical,
        publication=horizon.publication,
    )
    groups = list(horizon.groups)
    groups[physical] = resident
    return resident, horizon._replace(ring=ring, groups=tuple(groups))


def claim_video_sparse_horizon_group(
    horizon: VideoSparseHorizon,
    program_slot: int,
) -> tuple[VideoResidentProgramGroup, VideoSparseHorizon]:
    """Claim a previously issued group, resolving only physical overflow."""

    resident, horizon = issue_video_sparse_horizon_group(
        horizon, program_slot
    )
    physical = program_slot % len(horizon.ring.slots)
    corpus = horizon.corpus
    resident, ring = resolve_video_resident_program_group(
        resident,
        ring=horizon.ring,
        corpus=corpus,
        descriptors=horizon.descriptors,
        stream=horizon.stream,
        ring_slot=physical,
        macroblocks_per_packet=(
            corpus.maximum_macroblock_width
            * corpus.maximum_macroblock_height
        ),
        maximum_macroblock_width=corpus.maximum_macroblock_width,
        publication=horizon.publication,
    )
    groups = list(horizon.groups)
    groups[physical] = resident
    return resident, horizon._replace(ring=ring, groups=tuple(groups))


def prime_video_sparse_horizon(
    horizon: VideoSparseHorizon,
) -> VideoSparseHorizon:
    """Issue as many leading groups as the bounded ring can retain."""

    program_count = int(
        horizon.plan.decoding.slot_demand_offsets.numel() - 1
    )
    for program_slot in range(min(program_count, len(horizon.ring.slots))):
        _resident, horizon = issue_video_sparse_horizon_group(
            horizon, program_slot
        )
    return horizon


def release_video_sparse_horizon(horizon: VideoSparseHorizon) -> None:
    """Release every occupied resident slot at the horizon boundary."""

    for resident in horizon.groups:
        if resident is not None:
            release_video_resident_program_group(
                resident, horizon.ring, horizon.stream
            )


__all__ = [
    "VideoSparseHorizon",
    "claim_video_sparse_horizon_group",
    "issue_video_sparse_horizon_group",
    "prime_video_sparse_horizon",
    "release_video_sparse_horizon",
]
