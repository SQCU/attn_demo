"""Lower counted sparse-tree rows into one packed causal sequence."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

from .sparse_multilod import SparseTreeExecution, SparseTreeRoute


if _HAS_TRITON:

    @triton.jit
    def _lower_counted_sparse_route_kernel(
        scale_major_ordinals,
        scale_major_documents,
        scale_row_offsets,
        active_row_counts,
        scale_document_offsets,
        content_document_offsets,
        scale_document_prefix_counts,
        scale_sequence_indices,
        sequence_scale_ids,
        sequence_ordinals,
        sequence_active,
        total_rows: tl.constexpr,
        scale_count: tl.constexpr,
        document_count: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        in_bounds = rows < total_rows
        scale = tl.zeros((BLOCK,), dtype=tl.int64)
        active_before = tl.zeros((BLOCK,), dtype=tl.int64)
        for candidate in tl.static_range(0, scale_count):
            start = tl.load(scale_row_offsets + candidate)
            stop = tl.load(scale_row_offsets + candidate + 1)
            selected = (rows >= start) & (rows < stop)
            scale = tl.where(selected, candidate, scale)
            active_before += tl.where(
                rows >= stop,
                tl.load(active_row_counts + candidate),
                0,
            )
        scale_start = tl.load(scale_row_offsets + scale)
        local_scale_row = rows - scale_start
        active_count = tl.load(active_row_counts + scale)
        active = in_bounds & (local_scale_row < active_count)
        traversal_document = tl.load(
            scale_major_documents + rows,
            mask=in_bounds,
            other=document_count - 1,
        )
        document = tl.where(
            active,
            traversal_document,
            document_count - 1,
        )
        scale_document_start = tl.load(
            scale_document_offsets
            + scale * (document_count + 1)
            + document
        )
        local_document_row = local_scale_row - scale_document_start
        active_position = (
            tl.load(content_document_offsets + document)
            + tl.load(
                scale_document_prefix_counts
                + scale * document_count
                + document
            )
            + local_document_row
        )
        total_active = tl.load(content_document_offsets + document_count)
        tail_position = (
            total_active
            + scale_start
            - active_before
            + local_scale_row
            - active_count
        )
        destination = tl.where(active, active_position, tail_position)
        ordinal = tl.load(
            scale_major_ordinals + rows,
            mask=in_bounds,
            other=0,
        )
        tl.store(scale_sequence_indices + rows, destination, mask=in_bounds)
        tl.store(sequence_scale_ids + destination, scale, mask=in_bounds)
        tl.store(sequence_ordinals + destination, ordinal, mask=in_bounds)
        tl.store(sequence_active + destination, active, mask=in_bounds)


def lower_counted_sparse_route(
    route: SparseTreeRoute,
    scale_ordinals: tuple[torch.Tensor, ...],
    scale_document_ids: tuple[torch.Tensor, ...],
) -> SparseTreeExecution:
    """Place active document rows first and fixed-capacity tails last.

    Traversal already owns each row's document id.  Consuming those ids here
    avoids reconstructing them with two ``repeat_interleave`` scans per scale.
    Inactive capacity rows are terminal storage only and are placed after every
    causal document sequence.
    """

    logical_counts_by_scale = torch.stack(tuple(
        offsets.diff().to(torch.int64)
        for offsets in route.scale_document_offsets
    ))
    document_counts = logical_counts_by_scale.sum(dim=0)
    logical_document_offsets = torch.cat((
        document_counts.new_zeros(1),
        document_counts.cumsum(0),
    ))
    active_row_counts = route.scale_active_row_counts or tuple(
        offsets.new_full((1,), ordinals.shape[0])
        for offsets, ordinals in zip(
            route.scale_document_offsets,
            scale_ordinals,
            strict=True,
        )
    )
    total_capacity = sum(rows.shape[0] for rows in scale_ordinals)
    content_document_offsets = logical_document_offsets.clone()
    content_document_offsets[-1].fill_(total_capacity)
    scale_prefix_counts = (
        logical_counts_by_scale.cumsum(dim=0) - logical_counts_by_scale
    )
    if not _HAS_TRITON or not scale_ordinals[0].is_cuda:
        raise RuntimeError("counted sparse route lowering requires CUDA Triton")
    row_capacities = tuple(ordinals.shape[0] for ordinals in scale_ordinals)
    scale_row_capacities = torch.stack(tuple(
        scale_ordinals[0].new_full((1,), capacity)
        for capacity in row_capacities
    ))
    scale_row_offsets = torch.cat((
        scale_ordinals[0].new_zeros(1),
        scale_row_capacities.cumsum(0).reshape(-1),
    ))
    scale_major_ordinals = torch.cat(scale_ordinals)
    scale_major_documents = torch.cat(scale_document_ids)
    flat_sequence_indices = torch.empty_like(scale_major_ordinals)
    sequence_scale_ids = torch.empty_like(scale_major_ordinals)
    sequence_ordinals = torch.empty_like(scale_major_ordinals)
    sequence_active = torch.empty_like(
        scale_major_ordinals,
        dtype=torch.bool,
    )
    block = 256
    _lower_counted_sparse_route_kernel[(triton.cdiv(total_capacity, block),)](
        scale_major_ordinals,
        scale_major_documents,
        scale_row_offsets,
        torch.stack(active_row_counts).reshape(-1),
        torch.stack(route.scale_document_offsets),
        logical_document_offsets,
        scale_prefix_counts,
        flat_sequence_indices,
        sequence_scale_ids,
        sequence_ordinals,
        sequence_active,
        total_rows=total_capacity,
        scale_count=len(scale_ordinals),
        document_count=document_counts.shape[0],
        BLOCK=block,
        num_warps=4,
    )
    indices = flat_sequence_indices.split(row_capacities)
    return SparseTreeExecution(
        scale_ordinals=scale_ordinals,
        scale_document_offsets=route.scale_document_offsets,
        content_document_offsets=content_document_offsets,
        scale_sequence_indices=indices,
        sequence_index_base=0,
        sequence_scale_ids=sequence_scale_ids,
        sequence_ordinals=sequence_ordinals,
        scale_active_row_counts=active_row_counts,
        sequence_active=sequence_active,
    )


__all__ = ["lower_counted_sparse_route"]
