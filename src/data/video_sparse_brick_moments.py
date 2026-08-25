"""Reduce counted AVC sample tiles directly into shared Haar child moments."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .sparse_haar_moment_relation import HaarCoefficientMomentRelation
from .video_sample_reconstruction import AvcMacroblockSampleRelation
from .video_reference_program import AvcReferenceProgramRelation
from .video_serial_cuda import AvcDecodedVideoProgram
from .video_sparse_brick_program import AvcSparseBrickProgram
from .video_sparse_demand import AvcSparseDemandRelation
from .video_sparse_sample_moments import AvcSparseSampleMomentRelation


class AvcSparseBrickMomentWorkspace(NamedTuple):
    child_sums: torch.Tensor
    normalization_spans: torch.Tensor
    document_square_sums: torch.Tensor
    document_pixel_counts: torch.Tensor
    document_rms: torch.Tensor
    cells_per_brick: int
    channels: int


def allocate_avc_sparse_brick_moment_workspace(
    program: AvcSparseBrickProgram,
) -> AvcSparseBrickMomentWorkspace:
    """Allocate one moment row per retained coefficient brick."""

    device = program.work.group_ids.device
    work_capacity = program.work.group_ids.numel()
    documents = program.document_capacity
    cells = program.cells_per_brick
    return AvcSparseBrickMomentWorkspace(
        child_sums=torch.empty(
            work_capacity, cells, 4, 3,
            dtype=torch.float32, device=device,
        ),
        normalization_spans=torch.empty(
            work_capacity, cells, dtype=torch.float32, device=device
        ),
        document_square_sums=torch.empty(
            documents, dtype=torch.float32, device=device
        ),
        document_pixel_counts=torch.empty(
            documents, dtype=torch.int64, device=device
        ),
        document_rms=torch.empty(
            documents, dtype=torch.float32, device=device
        ),
        cells_per_brick=cells,
        channels=3,
    )


def bind_avc_sparse_brick_moment_workspace(
    arena: AvcSparseBrickMomentWorkspace,
    program: AvcSparseBrickProgram,
) -> AvcSparseBrickMomentWorkspace:
    """Bind exact work/document views to retained moment storage."""

    work_count = program.work.group_ids.numel()
    documents = program.document_capacity
    return AvcSparseBrickMomentWorkspace(
        child_sums=arena.child_sums.narrow(0, 0, work_count),
        normalization_spans=arena.normalization_spans.narrow(
            0, 0, work_count
        ),
        document_square_sums=arena.document_square_sums.narrow(
            0, 0, documents
        ),
        document_pixel_counts=arena.document_pixel_counts.narrow(
            0, 0, documents
        ),
        document_rms=arena.document_rms.narrow(0, 0, documents),
        cells_per_brick=arena.cells_per_brick,
        channels=arena.channels,
    )


def avc_sparse_brick_moments_out(
    program: AvcSparseBrickProgram,
    demand: AvcSparseDemandRelation,
    samples: AvcMacroblockSampleRelation,
    sample_moments: AvcSparseSampleMomentRelation,
    *,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    active_document_count: torch.Tensor,
    active_scale_count: torch.Tensor,
    document_packet_ids: torch.Tensor,
    packet_image_sizes: torch.Tensor,
    decoded: AvcDecodedVideoProgram,
    references: AvcReferenceProgramRelation,
    color_transform: torch.Tensor,
    output: AvcSparseBrickMomentWorkspace,
) -> HaarCoefficientMomentRelation:
    """Reduce each brick's counted sample joins inside one brick CTA."""

    torch.ops.attn_demo_video_cuda.avc_sparse_brick_moments_out(
        image_sizes,
        levels,
        active_document_count,
        active_scale_count,
        program.work.group_ids,
        program.work.local_units,
        program.document_capacity,
        program.cells_per_brick,
        document_packet_ids,
        packet_image_sizes,
        decoded.topology.macroblocks,
        decoded.topology.macroblocks_per_packet,
        decoded.blocks.predictions,
        decoded.blocks.transforms,
        decoded.slices.values,
        decoded.picture_values,
        references.slice_reference_ids,
        demand.hash_keys,
        demand.hash_rows,
        demand.unique_keys.numel(),
        samples.values,
        samples.states,
        sample_moments.values,
        color_transform,
        output.child_sums,
        output.normalization_spans,
        output.document_square_sums,
        output.document_pixel_counts,
        output.document_rms,
    )
    return HaarCoefficientMomentRelation(
        child_sums=output.child_sums,
        normalization_spans=output.normalization_spans,
        document_square_sums=output.document_square_sums,
        document_rms=output.document_rms,
        cells_per_brick=output.cells_per_brick,
        channels=output.channels,
    )


__all__ = [
    "AvcSparseBrickMomentWorkspace",
    "allocate_avc_sparse_brick_moment_workspace",
    "bind_avc_sparse_brick_moment_workspace",
    "avc_sparse_brick_moments_out",
]
