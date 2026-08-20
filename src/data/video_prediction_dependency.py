"""Expand queried AVC macroblocks through prediction dependencies."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryWorkspace
from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_cuda import AvcPredictionTopologyRelation


class AvcPredictionDependencyState(NamedTuple):
    ready: torch.Tensor
    work_head: torch.Tensor
    pending_count: torch.Tensor
    initial_unique_count: torch.Tensor
    inserted_count: torch.Tensor
    worker_blocks: int


def allocate_avc_prediction_dependency_state(
    reference: torch.Tensor,
    unique_capacity: int,
) -> AvcPredictionDependencyState:
    return AvcPredictionDependencyState(
        ready=torch.empty(
            unique_capacity,
            dtype=torch.uint8,
            device=reference.device,
        ),
        work_head=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        pending_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        initial_unique_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        inserted_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        worker_blocks=(
            torch.cuda.get_device_properties(reference.device)
            .multi_processor_count
            * 2
        ),
    )


def expand_avc_prediction_dependencies_out(
    topology: AvcPredictionTopologyRelation,
    queries: AvcMomentQueryWorkspace,
    references: AvcReferenceProgramRelation,
    packet_image_sizes: torch.Tensor,
    state: AvcPredictionDependencyState,
) -> tuple[AvcMomentQueryWorkspace, AvcPredictionDependencyState]:
    relation = queries.relation
    torch.ops.attn_demo_video_cuda.close_avc_prediction_dependencies_out(
        topology.macroblocks,
        topology.predictions,
        topology.macroblocks_per_packet,
        references.slice_reference_ids,
        packet_image_sizes,
        queries.identity_hash_keys,
        queries.identity_hash_rows,
        relation.unique_macroblock_keys,
        relation.unique_program_rows,
        relation.unique_count,
        state.ready,
        state.work_head,
        state.pending_count,
        state.initial_unique_count,
        state.inserted_count,
        relation.status,
        state.worker_blocks,
    )
    return queries, state


__all__ = [
    "AvcPredictionDependencyState",
    "allocate_avc_prediction_dependency_state",
    "expand_avc_prediction_dependencies_out",
]
