"""Counted transform-independent moments of reconstructed AVC samples."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .video_sample_reconstruction import AvcMacroblockSampleRelation
from .video_sparse_demand import AvcSparseDemandRelation


class AvcSparseSampleMomentRelation(NamedTuple):
    values: torch.Tensor
    status: torch.Tensor


def allocate_avc_sparse_sample_moment_relation(
    demand: AvcSparseDemandRelation,
) -> AvcSparseSampleMomentRelation:
    """Allocate ten exact integer moments per physical sample slot."""

    return AvcSparseSampleMomentRelation(
        values=torch.empty(
            demand.unique_keys.shape[0],
            10,
            dtype=torch.int32,
            device=demand.unique_keys.device,
        ),
        status=demand.status,
    )


def compile_avc_sparse_sample_moments_out(
    demand: AvcSparseDemandRelation,
    samples: AvcMacroblockSampleRelation,
    packet_image_sizes: torch.Tensor,
    output: AvcSparseSampleMomentRelation,
) -> AvcSparseSampleMomentRelation:
    """Compile first, second, and cross moments once per logical sample."""

    torch.ops.attn_demo_video_cuda.compile_avc_sparse_sample_moments_out(
        demand.unique_count,
        demand.unique_keys,
        samples.values,
        samples.states,
        packet_image_sizes,
        output.values,
        output.status,
    )
    return output


__all__ = [
    "AvcSparseSampleMomentRelation",
    "allocate_avc_sparse_sample_moment_relation",
    "compile_avc_sparse_sample_moments_out",
]
