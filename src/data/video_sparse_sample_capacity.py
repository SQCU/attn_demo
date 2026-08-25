"""Exact construction-time capacity compilation for sparse AVC samples."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_prediction_dependency import (
    AvcPredictionDependencyState,
    allocate_avc_prediction_dependency_state,
    expand_avc_prediction_dependencies_out,
)
from .video_sparse_brick_demand_workspace import (
    append_video_sparse_brick_demands_out,
)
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
from .video_sparse_demand import (
    AvcSparseDemandRelation,
    allocate_avc_sparse_demand_relation,
    initialize_avc_sparse_demand_relation_out,
)
from .video_source_plan import DirectVideoSourcePlan
from .video_sparse_decode import (
    AvcSparseReferenceWorkspace,
    allocate_avc_sparse_reference_workspace,
    prepare_avc_sparse_reference_program_out,
)
from .video_sparse_resident_execution import VideoResidentProgramGroup


class VideoSparseSampleCapacityWorkspace(NamedTuple):
    """Address-only scratch for measuring one program dependency union."""

    demand: AvcSparseDemandRelation
    dependencies: AvcPredictionDependencyState
    sample_states: torch.Tensor
    bricks: VideoSparseBrickWorkspace
    reference: AvcSparseReferenceWorkspace


class VideoSparseSampleCapacityCompiler(NamedTuple):
    """Two exact physical scratch slots plus the pinned result relation."""

    slots: tuple[
        VideoSparseSampleCapacityWorkspace,
        VideoSparseSampleCapacityWorkspace,
    ]
    program_counts: torch.Tensor


def _parity_high_water(values: torch.Tensor) -> tuple[int, int]:
    return int(values[0::2].amax()), int(values[1::2].amax())


def _allocate_video_sparse_sample_capacity_workspace(
    reference: torch.Tensor,
    resident: VideoResidentProgramGroup,
    *,
    sample_capacity: int,
    demand_capacity: int,
    document_capacity: int,
    packet_capacity: int,
    scale_capacity: int,
    work_capacity: int,
    cells_per_brick: int,
) -> VideoSparseSampleCapacityWorkspace:
    demand = allocate_avc_sparse_demand_relation(
        reference,
        unique_capacity=sample_capacity,
    )
    return VideoSparseSampleCapacityWorkspace(
        demand=demand,
        dependencies=allocate_avc_prediction_dependency_state(demand),
        sample_states=torch.empty(
            sample_capacity,
            dtype=torch.uint8,
            device=reference.device,
        ),
        bricks=allocate_video_sparse_brick_workspace(
            reference,
            document_capacity=document_capacity,
            packet_capacity=packet_capacity,
            scale_capacity=scale_capacity,
            work_capacity=work_capacity,
            cells_per_brick=cells_per_brick,
        ),
        reference=allocate_avc_sparse_reference_workspace(
            resident.program,
            demand_capacity=demand_capacity,
        ),
    )


def allocate_video_sparse_sample_capacity_compiler(
    reference: torch.Tensor,
    plan: DirectVideoSourcePlan,
    residents: tuple[VideoResidentProgramGroup, ...],
    *,
    cells_per_brick: int,
) -> VideoSparseSampleCapacityCompiler:
    """Allocate only relation-address scratch from compiler-proven bounds."""

    sample_capacities = _parity_high_water(plan.program_storage[:, 8])
    packet_capacities = _parity_high_water(plan.program_storage[:, 1])
    demand_capacities = _parity_high_water(
        plan.decoding.program_properties.demand_counts
    )
    document_capacities = _parity_high_water(
        plan.decoding.program_properties.sample_counts
    )
    work_capacities = _parity_high_water(
        plan.bricks.program_work_counts
    )
    slots = tuple(
        _allocate_video_sparse_sample_capacity_workspace(
            reference,
            residents[physical],
            sample_capacity=sample_capacities[physical],
            demand_capacity=demand_capacities[physical],
            document_capacity=document_capacities[physical],
            packet_capacity=packet_capacities[physical],
            scale_capacity=plan.scale_count,
            work_capacity=work_capacities[physical],
            cells_per_brick=cells_per_brick,
        )
        for physical in range(2)
    )
    return VideoSparseSampleCapacityCompiler(
        slots=(slots[0], slots[1]),
        program_counts=torch.empty(
            len(plan.resident_groups),
            dtype=torch.int64,
            pin_memory=True,
        ),
    )


def compile_video_sparse_program_sample_capacity_out(
    compiler: VideoSparseSampleCapacityCompiler,
    resident: VideoResidentProgramGroup,
    plan: DirectVideoSourcePlan,
    corpus: DirectVideoCorpus,
    program_slot: int,
) -> VideoSparseSampleCapacityCompiler:
    """Measure one resident program's exact sparse dependency union."""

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
    documents = sample_ids.numel()
    slot = compiler.slots[program_slot % 2]
    prepare_avc_sparse_reference_program_out(
        resident.program,
        slot.reference,
    )
    bricks = bind_video_sparse_brick_workspace(
        slot.bricks,
        document_count=documents,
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
    initialize_avc_sparse_demand_relation_out(
        slot.demand,
        slot.sample_states,
    )
    append_video_sparse_brick_demands_out(
        bricks,
        slot.demand,
        resident.program.decoded,
        slot.reference.references,
    )
    decoded = resident.program.decoded
    expand_avc_prediction_dependencies_out(
        decoded.topology,
        decoded.blocks,
        decoded.slices.values,
        slot.demand,
        slot.reference.references,
        bricks.packet_image_sizes,
        slot.dependencies,
    )
    compiler.program_counts[program_slot].copy_(
        slot.demand.unique_count,
        non_blocking=True,
    )
    return compiler


__all__ = [
    "VideoSparseSampleCapacityCompiler",
    "VideoSparseSampleCapacityWorkspace",
    "allocate_video_sparse_sample_capacity_compiler",
    "compile_video_sparse_program_sample_capacity_out",
]
