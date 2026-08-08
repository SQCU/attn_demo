"""Lower counted sparse-tree rows into one packed causal sequence."""

from __future__ import annotations

import torch

from .sparse_multilod import SparseTreeExecution, SparseTreeRoute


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
    total_active = torch.stack(active_row_counts).sum()
    content_document_offsets = logical_document_offsets.clone()
    content_document_offsets[-1].fill_(total_capacity)
    scale_prefix_counts = (
        logical_counts_by_scale.cumsum(dim=0) - logical_counts_by_scale
    )
    last_document = document_counts.shape[0] - 1
    scale_sequence_indices = []
    scale_active = []
    tail_prefix = total_active.new_zeros(())
    for scale, (offsets, ordinals, traversal_documents) in enumerate(zip(
        route.scale_document_offsets,
        scale_ordinals,
        scale_document_ids,
        strict=True,
    )):
        row_count = ordinals.shape[0]
        active_count = active_row_counts[scale].reshape(())
        rows = torch.arange(row_count, dtype=torch.int64, device=offsets.device)
        active = rows.lt(active_count)
        documents = torch.where(
            active,
            traversal_documents,
            torch.full_like(traversal_documents, last_document),
        )
        local_rows = rows - offsets[:-1].index_select(0, documents)
        active_positions = (
            logical_document_offsets.index_select(0, documents)
            + scale_prefix_counts[scale].index_select(0, documents)
            + local_rows
        )
        tail_positions = total_active + tail_prefix + rows - active_count
        scale_sequence_indices.append(torch.where(
            active,
            active_positions,
            tail_positions,
        ))
        scale_active.append(active)
        tail_prefix = tail_prefix + row_count - active_count

    indices = tuple(scale_sequence_indices)

    def reorder(values: tuple[torch.Tensor, ...]) -> torch.Tensor:
        scale_major = torch.cat(values)
        return scale_major.new_empty(scale_major.shape).index_copy(
            0,
            torch.cat(indices),
            scale_major,
        )

    scale_ids = tuple(
        torch.full_like(ordinals, scale, dtype=torch.int64)
        for scale, ordinals in enumerate(scale_ordinals)
    )
    return SparseTreeExecution(
        scale_ordinals=scale_ordinals,
        scale_document_offsets=route.scale_document_offsets,
        content_document_offsets=content_document_offsets,
        scale_sequence_indices=indices,
        sequence_index_base=0,
        sequence_scale_ids=reorder(scale_ids),
        sequence_ordinals=reorder(scale_ordinals),
        scale_active_row_counts=active_row_counts,
        sequence_active=reorder(tuple(scale_active)),
    )


__all__ = ["lower_counted_sparse_route"]
