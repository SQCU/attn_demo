"""Double-buffered composition of future video resident programs."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_ring import (
    AvcSerialProgramRing,
    release_avc_serial_program,
)
from .video_source_plan import (
    DirectVideoSourcePlan,
    select_direct_video_resident_group,
)
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_resident_execution import (
    VideoResidentSampleGroup,
    resolve_video_resident_sample_group,
    stage_video_resident_sample_group,
)


class VideoSparseHorizon(NamedTuple):
    """One future relation and two bounded resident execution slots."""

    plan: DirectVideoSourcePlan
    ring: AvcSerialProgramRing
    groups: tuple[VideoResidentSampleGroup | None, ...]
    corpus: DirectVideoCorpus
    descriptors: torch.Tensor
    stream: torch.cuda.Stream
    coefficient_budget: int
    scale_count: int
    target_coarsest_dimension: int
    minimum_levels: int
    cells_per_brick: int
    contribution_rows_per_macroblock_scale: int


def issue_video_sparse_horizon_group(
    horizon: VideoSparseHorizon,
    program_slot: int,
) -> tuple[VideoResidentSampleGroup, VideoSparseHorizon]:
    """Issue one future resident group without a host-visible wait."""

    physical = program_slot % len(horizon.ring.slots)
    resident = horizon.groups[physical]
    if resident is not None and resident.plan.program_slot == program_slot:
        return resident, horizon
    if resident is not None:
        release_avc_serial_program(
            horizon.ring, resident.staged_program, horizon.stream
        )
    corpus = horizon.corpus
    resident, ring = stage_video_resident_sample_group(
        select_direct_video_resident_group(horizon.plan, program_slot),
        ring=horizon.ring,
        corpus=corpus,
        descriptors=horizon.descriptors,
        stream=horizon.stream,
        ring_slot=physical,
        packet_capacity=horizon.plan.program_storage.packet_capacity,
        macroblocks_per_packet=(
            corpus.maximum_macroblock_width
            * corpus.maximum_macroblock_height
        ),
        maximum_macroblock_height=corpus.maximum_macroblock_height,
        maximum_macroblock_width=corpus.maximum_macroblock_width,
        coefficient_budget=horizon.coefficient_budget,
        scale_count=horizon.scale_count,
        target_coarsest_dimension=horizon.target_coarsest_dimension,
        minimum_levels=horizon.minimum_levels,
        cells_per_brick=horizon.cells_per_brick,
        contribution_rows_per_macroblock_scale=(
            horizon.contribution_rows_per_macroblock_scale
        ),
    )
    groups = list(horizon.groups)
    groups[physical] = resident
    return resident, horizon._replace(ring=ring, groups=tuple(groups))


def claim_video_sparse_horizon_group(
    horizon: VideoSparseHorizon,
    program_slot: int,
) -> tuple[VideoResidentSampleGroup, VideoSparseHorizon]:
    """Claim a previously issued group, resolving only physical overflow."""

    resident, horizon = issue_video_sparse_horizon_group(
        horizon, program_slot
    )
    physical = program_slot % len(horizon.ring.slots)
    corpus = horizon.corpus
    resident, ring = resolve_video_resident_sample_group(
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
            release_avc_serial_program(
                horizon.ring, resident.staged_program, horizon.stream
            )


__all__ = [
    "VideoSparseHorizon",
    "claim_video_sparse_horizon_group",
    "issue_video_sparse_horizon_group",
    "prime_video_sparse_horizon",
    "release_video_sparse_horizon",
]
