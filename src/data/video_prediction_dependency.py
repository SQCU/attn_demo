"""Expand queried AVC macroblocks through prediction dependencies."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryWorkspace
from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_cuda import (
    AvcPredictionTopologyRelation,
    AvcProgramDeviceRelation,
)


class AvcPredictionDependencyState(NamedTuple):
    predeblock_depths: torch.Tensor
    deblocked_depths: torch.Tensor
    processed_predeblock_depths: torch.Tensor
    processed_deblocked_depths: torch.Tensor
    frontier_rows: torch.Tensor
    next_frontier_rows: torch.Tensor
    frontier_size: torch.Tensor
    initial_unique_count: torch.Tensor
    inserted_count: torch.Tensor
    changed_count: torch.Tensor
    complete: torch.Tensor
    worker_blocks: int


def allocate_avc_prediction_dependency_state(
    queries: AvcMomentQueryWorkspace,
) -> AvcPredictionDependencyState:
    reference = queries.relation.unique_macroblock_keys
    return AvcPredictionDependencyState(
        predeblock_depths=torch.empty(
            reference.shape, dtype=torch.int32, device=reference.device
        ),
        deblocked_depths=torch.empty(
            reference.shape, dtype=torch.int32, device=reference.device
        ),
        processed_predeblock_depths=torch.empty(
            reference.shape, dtype=torch.int32, device=reference.device
        ),
        processed_deblocked_depths=torch.empty(
            reference.shape, dtype=torch.int32, device=reference.device
        ),
        frontier_rows=torch.empty_like(reference),
        next_frontier_rows=torch.empty_like(reference),
        frontier_size=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        initial_unique_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        inserted_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        changed_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        complete=torch.empty((), dtype=torch.uint8, device=reference.device),
        worker_blocks=(
            torch.cuda.get_device_properties(reference.device)
            .multi_processor_count
        ),
    )


def expand_avc_prediction_dependencies_out(
    topology: AvcPredictionTopologyRelation,
    program: AvcProgramDeviceRelation,
    slices: torch.Tensor,
    queries: AvcMomentQueryWorkspace,
    references: AvcReferenceProgramRelation,
    packet_image_sizes: torch.Tensor,
    state: AvcPredictionDependencyState,
) -> tuple[AvcMomentQueryWorkspace, AvcPredictionDependencyState]:
    relation = queries.relation
    torch.ops.attn_demo_video_cuda.close_avc_prediction_dependencies_out(
        topology.macroblocks,
        program.predictions,
        slices,
        topology.macroblocks_per_packet,
        references.slice_reference_ids,
        packet_image_sizes,
        queries.identity_hash_keys,
        queries.identity_hash_rows,
        relation.unique_macroblock_keys,
        relation.unique_program_rows,
        relation.unique_sample_requirements,
        relation.processed_sample_requirements,
        state.predeblock_depths,
        state.deblocked_depths,
        state.processed_predeblock_depths,
        state.processed_deblocked_depths,
        relation.unique_count,
        state.frontier_rows,
        state.next_frontier_rows,
        state.frontier_size,
        state.initial_unique_count,
        state.inserted_count,
        state.changed_count,
        state.complete,
        relation.status,
        state.worker_blocks,
    )
    return queries, state


__all__ = [
    "AvcPredictionDependencyState",
    "allocate_avc_prediction_dependency_state",
    "expand_avc_prediction_dependencies_out",
]
