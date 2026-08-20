"""Counted AVC transform program to spatial residual blocks."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_serial_cuda import AvcProgramDeviceRelation


class AvcSpatialTransformRelation(NamedTuple):
    values: torch.Tensor
    page_counts: torch.Tensor
    page_lengths: torch.Tensor


def allocate_avc_spatial_transform_relation(
    program: AvcProgramDeviceRelation,
) -> AvcSpatialTransformRelation:
    return AvcSpatialTransformRelation(
        values=torch.empty(
            program.transforms.shape[0],
            64,
            dtype=torch.int32,
            device=program.transforms.device,
        ),
        page_counts=program.page_counts,
        page_lengths=program.transform_page_lengths,
    )


def inverse_avc_transform_program_out(
    program: AvcProgramDeviceRelation,
    output: AvcSpatialTransformRelation,
) -> AvcSpatialTransformRelation:
    torch.ops.attn_demo_video_cuda.inverse_avc_transform_program_out(
        program.transforms,
        program.coefficient_positions,
        program.coefficient_values,
        program.page_counts,
        program.transform_page_lengths,
        output.values,
    )
    return output


__all__ = [
    "AvcSpatialTransformRelation",
    "allocate_avc_spatial_transform_relation",
    "inverse_avc_transform_program_out",
]
