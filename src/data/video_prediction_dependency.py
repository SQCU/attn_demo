"""Expand queried AVC macroblocks through prediction dependencies."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .device_transition_program import (
    DeviceTransitionWorkspace,
    allocate_device_transition_workspace,
    bounded_transition_worker_blocks,
)
from .video_moment_query import AvcMomentQueryWorkspace
from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_cuda import (
    AvcPredictionTopologyRelation,
    AvcProgramDeviceRelation,
)


class AvcPredictionDependencyState(NamedTuple):
    transitions: DeviceTransitionWorkspace
    worker_blocks: int


def allocate_avc_prediction_dependency_state(
    queries: AvcMomentQueryWorkspace,
) -> AvcPredictionDependencyState:
    reference = queries.relation.unique_macroblock_keys
    phase_rows = torch.empty(
        reference.numel() * 3,
        dtype=torch.int64,
        device=reference.device,
    )
    return AvcPredictionDependencyState(
        transitions=allocate_device_transition_workspace(phase_rows),
        worker_blocks=bounded_transition_worker_blocks(
            torch.ops.attn_demo_video_cuda
            .avc_prediction_dependency_compiled_properties(reference),
            phase_rows.numel(),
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
    transitions = state.transitions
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
        relation.unique_count,
        transitions.queue_rows,
        transitions.queue_sequence,
        transitions.queue_head,
        transitions.queue_tail,
        transitions.outstanding_count,
        transitions.complete,
        relation.status,
        state.worker_blocks,
    )
    return queries, state


__all__ = [
    "AvcPredictionDependencyState",
    "allocate_avc_prediction_dependency_state",
    "expand_avc_prediction_dependencies_out",
]
