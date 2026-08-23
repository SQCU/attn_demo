"""AVC sparse sample tiles to the shared four-child Haar moment relation."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .sparse_haar_moment_relation import HaarCoefficientMomentRelation
from .video_moment_query import AvcMomentQueryWorkspace


class AvcQueryChildMomentWorkspace(NamedTuple):
    """Caller-owned RGB moment carrier over requested coefficient bricks."""

    child_sums: torch.Tensor
    normalization_spans: torch.Tensor
    pixel_square_sums: torch.Tensor
    pixel_counts: torch.Tensor
    document_square_sums: torch.Tensor
    document_pixel_counts: torch.Tensor
    document_rms: torch.Tensor
    status: torch.Tensor
    cells_per_brick: int
    channels: int


def allocate_avc_query_child_moment_workspace(
    queries: AvcMomentQueryWorkspace,
) -> AvcQueryChildMomentWorkspace:
    cells = queries.cells_per_brick
    query_capacity = queries.relation.work_ids.shape[0]
    work_capacity = query_capacity // (cells * 4)
    device = queries.relation.work_ids.device
    documents = queries.document_capacity
    return AvcQueryChildMomentWorkspace(
        child_sums=torch.empty(
            work_capacity, cells, 4, 3, dtype=torch.float32, device=device
        ),
        normalization_spans=torch.empty(
            work_capacity, cells, dtype=torch.float32, device=device
        ),
        pixel_square_sums=torch.empty(
            work_capacity, cells, dtype=torch.float32, device=device
        ),
        pixel_counts=torch.empty(
            work_capacity, cells, dtype=torch.int64, device=device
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
        status=torch.empty((), dtype=torch.int32, device=device),
        cells_per_brick=cells,
        channels=3,
    )


def initialize_avc_query_child_moments_out(
    output: AvcQueryChildMomentWorkspace,
) -> AvcQueryChildMomentWorkspace:
    """Initialize one moment accumulator before streamed sample production."""

    torch.ops.attn_demo_video_cuda.initialize_avc_query_child_moment_storage_out(
        output.child_sums,
        output.normalization_spans,
        output.pixel_square_sums,
        output.pixel_counts,
        output.document_square_sums,
        output.document_pixel_counts,
        output.status,
    )
    return output


def finish_avc_query_child_moments_out(
    queries: AvcMomentQueryWorkspace,
    work_group_ids: torch.Tensor,
    active_scale_count: torch.Tensor,
    output: AvcQueryChildMomentWorkspace,
) -> HaarCoefficientMomentRelation:
    """Finish document RMS after streamed contribution accumulation."""

    relation = queries.relation
    torch.ops.attn_demo_video_cuda.finish_avc_query_child_moment_storage_out(
        relation.document_ids,
        relation.work_ids,
        relation.cells,
        relation.quadrants,
        relation.normalization_spans,
        relation.valid,
        work_group_ids,
        active_scale_count,
        queries.document_capacity,
        output.cells_per_brick,
        output.pixel_square_sums,
        output.pixel_counts,
        output.normalization_spans,
        output.document_square_sums,
        output.document_pixel_counts,
        output.document_rms,
        output.status,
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
    "AvcQueryChildMomentWorkspace",
    "allocate_avc_query_child_moment_workspace",
    "finish_avc_query_child_moments_out",
    "initialize_avc_query_child_moments_out",
]
