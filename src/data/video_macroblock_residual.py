"""Assemble spatial AVC residual samples over a counted query relation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryRelation
from .video_serial_cuda import (
    AvcPredictionTopologyRelation,
    AvcProgramDeviceRelation,
)


class AvcMacroblockResidualRelation(NamedTuple):
    values: torch.Tensor
    unique_count: torch.Tensor
    unique_keys: torch.Tensor
    worker_blocks: int


def allocate_avc_macroblock_residual_relation(
    queries: AvcMomentQueryRelation,
) -> AvcMacroblockResidualRelation:
    return AvcMacroblockResidualRelation(
        values=torch.empty(
            queries.unique_macroblock_keys.shape[0],
            384,
            dtype=torch.int16,
            device=queries.unique_macroblock_keys.device,
        ),
        unique_count=queries.unique_count,
        unique_keys=queries.unique_macroblock_keys,
        worker_blocks=(
            torch.ops.attn_demo_video_cuda
            .avc_macroblock_residual_worker_blocks()
        ),
    )


def assemble_avc_macroblock_residuals_out(
    topology: AvcPredictionTopologyRelation,
    program: AvcProgramDeviceRelation,
    output: AvcMacroblockResidualRelation,
) -> AvcMacroblockResidualRelation:
    torch.ops.attn_demo_video_cuda.assemble_avc_macroblock_residuals_out(
        output.unique_count,
        output.unique_keys,
        topology.macroblocks,
        topology.macroblocks_per_packet,
        program.transforms,
        program.coefficient_positions,
        program.coefficient_values,
        output.values,
        output.worker_blocks,
    )
    return output


__all__ = [
    "AvcMacroblockResidualRelation",
    "allocate_avc_macroblock_residual_relation",
    "assemble_avc_macroblock_residuals_out",
]
