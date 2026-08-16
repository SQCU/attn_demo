"""Device publication of one counted route index wave."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .counted_epsilon_ztc_route_workspace import (
    CountedEpsilonZTCRouteWorkspace,
    counted_route_index_wave,
)


@triton.jit(do_not_specialize=["scale"])
def _publish_index_wave_kernel(
    scale,
    current_documents,
    current_ordinals,
    current_count,
    current_document_offsets,
    scale_offsets,
    scale_counts,
    route_documents,
    route_scales,
    route_ordinals,
    scale_document_offsets,
    status,
    required_capacity,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    start = tl.program_id(0) * BLOCK
    base = tl.minimum(tl.load(scale_offsets + scale), ROW_CAPACITY)
    exact_count = tl.load(current_count)
    count = tl.minimum(exact_count, ROW_CAPACITY - base)
    work = tl.maximum(count, DOCUMENTS + 1)
    rows = start + tl.arange(0, BLOCK)
    live = rows < count
    output = base + rows
    document = tl.load(current_documents + rows, mask=live, other=0)
    ordinal = tl.load(current_ordinals + rows, mask=live, other=0)
    tl.store(route_documents + output, document, mask=live)
    tl.store(route_scales + output, scale, mask=live)
    tl.store(route_ordinals + output, ordinal, mask=live)
    header = rows <= DOCUMENTS
    local_offset = tl.load(
        current_document_offsets + rows, mask=header, other=0
    )
    tl.store(
        scale_document_offsets
        + scale * (DOCUMENT_CAPACITY + 1)
        + rows,
        base + tl.minimum(local_offset, count),
        mask=header,
    )
    first = tl.program_id(0) == 0
    tl.store(scale_counts + scale, count, mask=first)
    tl.atomic_or(status, 1, mask=first & (exact_count > count))
    tl.atomic_max(required_capacity, base + exact_count, mask=first)


def publish_counted_route_index_wave(
    workspace: CountedEpsilonZTCRouteWorkspace,
    *,
    scale: int,
    document_count: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Publish one immutable address wave as three parallel tensor fields."""

    documents, ordinals, count = counted_route_index_wave(workspace, scale)
    row_programs = triton.cdiv(
        max(workspace.row_capacity, document_count + 1), 128
    )
    _publish_index_wave_kernel[(row_programs,)](
        scale,
        documents,
        ordinals,
        count,
        workspace.current_document_offsets,
        workspace.scale_offsets,
        workspace.scale_counts,
        workspace.route_document_ids,
        workspace.route_scale_ids,
        workspace.route_ordinals,
        workspace.scale_document_offsets,
        workspace.status,
        workspace.required_row_capacity,
        DOCUMENTS=document_count,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=128,
    )
    return (
        workspace.route_document_ids,
        workspace.route_ordinals,
        workspace.scale_counts[scale : scale + 1],
        workspace.scale_offsets[scale : scale + 1],
        workspace.scale_document_offsets[
            scale, : document_count + 1
        ],
    )

__all__ = ["publish_counted_route_index_wave"]
