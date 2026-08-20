"""Expand queried AVC macroblocks through prediction dependencies."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryWorkspace
from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_cuda import AvcProgramDeviceRelation


class AvcPredictionDependencyState(NamedTuple):
    initial_unique_count: torch.Tensor
    inserted_count: torch.Tensor


def allocate_avc_prediction_dependency_state(
    reference: torch.Tensor,
) -> AvcPredictionDependencyState:
    return AvcPredictionDependencyState(
        initial_unique_count=torch.empty(
            (),dtype=torch.int64,device=reference.device
        ),
        inserted_count=torch.empty((),dtype=torch.int64,device=reference.device),
    )


def expand_avc_prediction_dependencies_out(
    program: AvcProgramDeviceRelation,
    queries: AvcMomentQueryWorkspace,
    references: AvcReferenceProgramRelation,
    packet_image_sizes: torch.Tensor,
    state: AvcPredictionDependencyState,
) -> tuple[AvcMomentQueryWorkspace, AvcPredictionDependencyState]:
    relation = queries.relation
    torch.ops.attn_demo_video_cuda.expand_avc_prediction_dependencies_out(
        program.macroblocks,
        program.predictions,
        references.slice_reference_ids,
        packet_image_sizes,
        queries.identity_hash_keys,
        queries.identity_hash_rows,
        relation.unique_macroblock_keys,
        relation.unique_program_rows,
        relation.unique_count,
        state.initial_unique_count,
        state.inserted_count,
        relation.status,
    )
    return queries,state


__all__ = [
    "AvcPredictionDependencyState",
    "allocate_avc_prediction_dependency_state",
    "expand_avc_prediction_dependencies_out",
]
