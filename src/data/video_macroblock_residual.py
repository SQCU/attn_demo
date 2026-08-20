"""Assemble spatial AVC residual samples over a counted query relation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_inverse_transform import AvcSpatialTransformRelation
from .video_moment_query import AvcMomentQueryRelation
from .video_serial_cuda import AvcProgramDeviceRelation


class AvcMacroblockResidualRelation(NamedTuple):
    values: torch.Tensor
    unique_count: torch.Tensor
    unique_program_rows: torch.Tensor


def allocate_avc_macroblock_residual_relation(
    queries: AvcMomentQueryRelation,
) -> AvcMacroblockResidualRelation:
    return AvcMacroblockResidualRelation(
        values=torch.empty(
            queries.unique_program_rows.shape[0],
            384,
            dtype=torch.int32,
            device=queries.unique_program_rows.device,
        ),
        unique_count=queries.unique_count,
        unique_program_rows=queries.unique_program_rows,
    )


def assemble_avc_macroblock_residuals_out(
    program: AvcProgramDeviceRelation,
    transforms: AvcSpatialTransformRelation,
    output: AvcMacroblockResidualRelation,
) -> AvcMacroblockResidualRelation:
    torch.ops.attn_demo_video_cuda.assemble_avc_macroblock_residuals_out(
        output.unique_count,
        output.unique_program_rows,
        program.macroblocks,
        program.transforms,
        transforms.values,
        output.values,
    )
    return output


__all__ = [
    "AvcMacroblockResidualRelation",
    "allocate_avc_macroblock_residual_relation",
    "assemble_avc_macroblock_residuals_out",
]
