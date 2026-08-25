"""Resolve one future video program into its reusable reference relation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_source_plan import DirectVideoSourcePlan
from .video_sparse_brick_selection import (
    select_video_sparse_program_brick_operands,
)
from .video_sparse_brick_workspace import (
    VideoSparseBrickWorkspace,
    allocate_video_sparse_brick_workspace,
    bind_video_sparse_brick_workspace,
    stage_video_sparse_brick_workspace_out,
)
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_decode import (
    AvcSparseReferenceWorkspace,
    AvcSparseSampleWorkspace,
    allocate_avc_sparse_reference_workspace,
    allocate_avc_sparse_sample_workspace,
    prepare_avc_sparse_program_samples_out,
    prepare_avc_sparse_reference_program_out,
)
from .video_sparse_resident_execution import VideoResidentProgramGroup


class VideoSparseProgramSuperwindow(NamedTuple):
    """One resident syntax/reference program and sparse sample union."""

    program_slot: int
    reference: AvcSparseReferenceWorkspace
    samples: AvcSparseSampleWorkspace
    bricks: VideoSparseBrickWorkspace


def allocate_video_sparse_program_superwindow(
    resident: VideoResidentProgramGroup,
    *,
    reference: torch.Tensor,
    sample_capacity: int,
    demand_capacity: int,
    document_capacity: int,
    packet_capacity: int,
    scale_capacity: int,
    work_capacity: int,
    cells_per_brick: int,
    image_height: int,
    image_width: int,
) -> VideoSparseProgramSuperwindow:
    """Allocate one exact resident syntax/reference/sample union slot."""

    reference_workspace = allocate_avc_sparse_reference_workspace(
        resident.program,
        demand_capacity=demand_capacity,
    )
    return VideoSparseProgramSuperwindow(
        program_slot=resident.plan.program_slot,
        reference=reference_workspace,
        samples=allocate_avc_sparse_sample_workspace(
            reference,
            unique_capacity=sample_capacity,
            demand_capacity=demand_capacity,
            image_height=image_height,
            image_width=image_width,
        ),
        bricks=allocate_video_sparse_brick_workspace(
            reference,
            document_capacity=document_capacity,
            packet_capacity=packet_capacity,
            scale_capacity=scale_capacity,
            work_capacity=work_capacity,
            cells_per_brick=cells_per_brick,
        ),
    )


def stage_video_sparse_program_superwindow_out(
    resident: VideoResidentProgramGroup,
    arena: VideoSparseProgramSuperwindow,
    plan: DirectVideoSourcePlan,
    corpus: DirectVideoCorpus,
) -> VideoSparseProgramSuperwindow:
    """Fill one allocated slot with its reusable sparse sample union."""

    prepare_avc_sparse_reference_program_out(
        resident.program, arena.reference
    )
    program_slot = resident.plan.program_slot
    (
        sample_ids,
        levels,
        document_packet_ids,
        group_offsets,
        work_count,
        _media_id,
        image_height,
        image_width,
    ) = select_video_sparse_program_brick_operands(
        plan,
        corpus,
        program_slot,
    )
    bricks = bind_video_sparse_brick_workspace(
        arena.bricks,
        document_count=sample_ids.numel(),
        scale_count=plan.scale_count,
        work_count=work_count,
    )
    stage_video_sparse_brick_workspace_out(
        bricks,
        sample_ids=sample_ids,
        levels=levels,
        group_offsets=group_offsets,
        document_packet_ids=document_packet_ids,
        image_height=image_height,
        image_width=image_width,
        scale_count=plan.scale_count,
    )
    prepare_avc_sparse_program_samples_out(
        resident.program,
        bricks,
        arena.reference.references,
        arena.samples,
    )
    return arena


__all__ = [
    "VideoSparseProgramSuperwindow",
    "allocate_video_sparse_program_superwindow",
    "stage_video_sparse_program_superwindow_out",
]
