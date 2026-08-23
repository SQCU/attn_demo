"""Assemble spatial AVC residuals over a counted sparse-key relation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_moment_query import AvcMomentQueryWorkspace
from .video_serial_ring import AvcScheduledVideoProgram


class AvcMacroblockResidualRelation(NamedTuple):
    values: torch.Tensor
    unique_count: torch.Tensor
    unique_keys: torch.Tensor
    worker_blocks: int


def allocate_avc_macroblock_residual_relation(
    queries: AvcMomentQueryWorkspace,
) -> AvcMacroblockResidualRelation:
    relation = queries.relation
    keys = relation.unique_macroblock_keys
    return AvcMacroblockResidualRelation(
        values=torch.empty(
            keys.shape[0], 384, dtype=torch.int16, device=keys.device
        ),
        unique_count=relation.unique_count,
        unique_keys=keys,
        worker_blocks=int(
            torch.ops.attn_demo_video_cuda
            .avc_macroblock_residual_worker_blocks(keys)
        ),
    )


def assemble_avc_macroblock_residuals_out(
    program: AvcScheduledVideoProgram,
    output: AvcMacroblockResidualRelation,
) -> AvcMacroblockResidualRelation:
    decoded = program.decoded
    torch.ops.attn_demo_video_cuda.assemble_avc_macroblock_residuals_out(
        output.unique_count,
        output.unique_keys,
        decoded.topology.macroblocks,
        decoded.topology.macroblocks_per_packet,
        decoded.blocks.transforms,
        decoded.blocks.coefficient_positions,
        decoded.blocks.coefficient_values,
        output.values,
        output.worker_blocks,
    )
    return output


__all__ = [
    "AvcMacroblockResidualRelation",
    "allocate_avc_macroblock_residual_relation",
    "assemble_avc_macroblock_residuals_out",
]
