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
    queue_rows: torch.Tensor
    queue_sequence: torch.Tensor
    queue_head: torch.Tensor
    outstanding_count: torch.Tensor
    inserted_count: torch.Tensor
    queue_tail: torch.Tensor
    complete: torch.Tensor


def allocate_avc_prediction_dependency_state(
    queries: AvcMomentQueryWorkspace,
) -> AvcPredictionDependencyState:
    reference = queries.relation.unique_macroblock_keys
    return AvcPredictionDependencyState(
        queue_rows=torch.empty_like(reference),
        queue_sequence=torch.empty_like(reference),
        queue_head=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        outstanding_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        inserted_count=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        queue_tail=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        complete=torch.empty((), dtype=torch.uint8, device=reference.device),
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
        relation.unique_count,
        state.queue_rows,
        state.queue_sequence,
        state.queue_head,
        state.outstanding_count,
        state.inserted_count,
        state.queue_tail,
        state.complete,
        relation.status,
    )
    return queries, state


__all__ = [
    "AvcPredictionDependencyState",
    "allocate_avc_prediction_dependency_state",
    "expand_avc_prediction_dependencies_out",
]
