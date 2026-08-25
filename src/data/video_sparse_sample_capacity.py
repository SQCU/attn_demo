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
from .video_sparse_brick_selection import select_video_sparse_brick_operands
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
from .video_sparse_prepared_types import VideoSparsePreparedSuperwindow


class VideoSparseSampleCapacityWorkspace(NamedTuple):
    """Address-only scratch for measuring one publication dependency union."""

    demand: AvcSparseDemandRelation
    dependencies: AvcPredictionDependencyState
    sample_states: torch.Tensor
    bricks: VideoSparseBrickWorkspace


class VideoSparseSampleCapacityCompiler(NamedTuple):
    """Two exact physical scratch slots plus the pinned result relation."""

    slots: tuple[
        VideoSparseSampleCapacityWorkspace,
        VideoSparseSampleCapacityWorkspace,
    ]
    publication_counts: torch.Tensor


def _parity_high_water(values: torch.Tensor) -> tuple[int, int]:
    return int(values[0::2].amax()), int(values[1::2].amax())


def _allocate_video_sparse_sample_capacity_workspace(
    reference: torch.Tensor,
    *,
    sample_capacity: int,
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
            demand,
            document_capacity=document_capacity,
            packet_capacity=packet_capacity,
            scale_capacity=scale_capacity,
            work_capacity=work_capacity,
            cells_per_brick=cells_per_brick,
        ),
    )


def allocate_video_sparse_sample_capacity_compiler(
    reference: torch.Tensor,
    plan: DirectVideoSourcePlan,
    *,
    cells_per_brick: int,
) -> VideoSparseSampleCapacityCompiler:
    """Allocate only relation-address scratch from compiler-proven bounds."""

    publication_programs = plan.decoding.publication_program_slot_ids
    publication_storage = plan.program_storage.index_select(
        0, publication_programs
    )
    sample_capacities = _parity_high_water(publication_storage[:, 8])
    packet_capacities = _parity_high_water(publication_storage[:, 1])
    document_capacities = _parity_high_water(
        plan.decoding.publication_properties.sample_counts
    )
    work_capacities = _parity_high_water(
        plan.bricks.publication_work_counts
    )
    slots = tuple(
        _allocate_video_sparse_sample_capacity_workspace(
            reference,
            sample_capacity=sample_capacities[physical],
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
        publication_counts=torch.empty(
            plan.decoding.publication_sample_offsets.numel() - 1,
            dtype=torch.int64,
            pin_memory=True,
        ),
    )


def compile_video_sparse_sample_capacity_out(
    compiler: VideoSparseSampleCapacityCompiler,
    window: VideoSparsePreparedSuperwindow,
    plan: DirectVideoSourcePlan,
    corpus: DirectVideoCorpus,
    publication_id: int,
) -> VideoSparseSampleCapacityCompiler:
    """Measure one exact dependency closure into a borrowed result row."""

    (
        publication,
        group_offsets,
        work_count,
        _row_capacity,
        documents,
        _program_slot,
        _media_id,
        image_height,
        image_width,
    ) = select_video_sparse_brick_operands(plan, corpus, publication_id)
    slot = compiler.slots[publication_id % 2]
    bricks = bind_video_sparse_brick_workspace(
        slot.bricks,
        slot.demand,
        document_count=documents,
        scale_count=plan.scale_count,
        work_count=work_count,
    )
    stage_video_sparse_brick_workspace_out(
        bricks,
        sample_ids=publication.sample_ids,
        levels=publication.levels,
        group_offsets=group_offsets,
        document_packet_ids=publication.document_packet_ids,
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
        window.resident.program.decoded,
        window.program.reference.references,
    )
    decoded = window.resident.program.decoded
    expand_avc_prediction_dependencies_out(
        decoded.topology,
        decoded.blocks,
        decoded.slices.values,
        slot.demand,
        window.program.reference.references,
        bricks.packet_image_sizes,
        slot.dependencies,
    )
    compiler.publication_counts[publication_id].copy_(
        slot.demand.unique_count,
        non_blocking=True,
    )
    return compiler


__all__ = [
    "VideoSparseSampleCapacityCompiler",
    "VideoSparseSampleCapacityWorkspace",
    "allocate_video_sparse_sample_capacity_compiler",
    "compile_video_sparse_sample_capacity_out",
]
