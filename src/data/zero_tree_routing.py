"""Exact sparse zero-tree routing rows for scale-major Morton documents.

Each coefficient scale is treated as a four-tree over its ordered Morton leaf
rows, padded conceptually to the next power of four.  Only live parents emit
successor masks.  The physical representation is therefore proportional to
the selected tree rather than the maximum coefficient document.

Routing rows have the schema ``(scale, level, count, masks...)``.  Level zero
contains the scale-root live flag.  Later levels contain the ordered four-bit
successor masks for live parents at that level.  Fixed row width exists only
because an RVQ atom represents a tuple; documents and tree sections remain
ragged.
"""

import torch
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
)


def _tree_depth(leaf_count: int) -> int:
    depth = 0
    capacity = 1
    while capacity < leaf_count:
        depth += 1
        capacity *= 4
    return depth


def _live_parent_masks(
    selected_leaves: torch.Tensor,
    *,
    depth: int,
    level: int,
) -> torch.Tensor:
    child_span = 4 ** (depth - level - 1)
    child_ids = torch.div(
        selected_leaves,
        child_span,
        rounding_mode="floor",
    )
    pairs = torch.unique(child_ids)
    parent_ids = torch.div(pairs, 4, rounding_mode="floor")
    parents, inverse = torch.unique(parent_ids, return_inverse=True)
    return torch.zeros(
        parents.shape[0],
        dtype=torch.int64,
        device=selected_leaves.device,
    ).index_add(
        0,
        inverse,
        torch.ones_like(pairs) << pairs.remainder(4),
    )


def _routing_rows_for_scale(
    selected_leaves: torch.Tensor,
    *,
    scale: int,
    leaf_count: int,
    descriptor_width: int,
) -> torch.Tensor:
    masks_per_row = descriptor_width - 3
    root_live = selected_leaves.new_tensor(
        (int(selected_leaves.shape[0] != 0),),
        dtype=torch.int64,
    )
    sections = [(0, root_live)]
    depth = _tree_depth(leaf_count)
    if selected_leaves.shape[0] != 0:
        sections.extend(
            (
                level + 1,
                _live_parent_masks(
                    selected_leaves,
                    depth=depth,
                    level=level,
                ),
            )
            for level in range(depth)
        )
    rows = []
    for level, masks in sections:
        row_count = -(-masks.shape[0] // masks_per_row)
        padded = torch.cat(
            (
                masks,
                masks.new_zeros(row_count * masks_per_row - masks.shape[0]),
            )
        ).reshape(row_count, masks_per_row)
        counts = torch.full(
            (row_count,),
            masks_per_row,
            dtype=torch.int64,
            device=masks.device,
        )
        counts[-1] = masks.shape[0] - (row_count - 1) * masks_per_row
        rows.append(
            torch.cat(
                (
                    torch.full_like(counts[:, None], scale),
                    torch.full_like(counts[:, None], level),
                    counts[:, None],
                    padded,
                ),
                dim=1,
            )
        )
    return torch.cat(tuple(rows), dim=0)


def prepare_zero_tree_routing_rows(
    selected_source_indices: torch.Tensor,
    full_document_offsets: torch.Tensor,
    scale_sequence_indices: tuple[torch.Tensor, ...],
    *,
    descriptor_width: int,
) -> PackedIntegerDescriptorRows:
    """Encode selected Morton leaves as a sparse scale-forest traversal."""

    rows = []
    row_counts = []
    document_count = full_document_offsets.shape[0] - 1
    for document in range(document_count):
        document_start = full_document_offsets[document]
        document_stop = full_document_offsets[document + 1]
        document_selected = selected_source_indices[
            (selected_source_indices >= document_start)
            & (selected_source_indices < document_stop)
        ]
        document_rows = []
        for scale, indices in enumerate(scale_sequence_indices):
            scale_indices = indices[
                (indices >= document_start) & (indices < document_stop)
            ]
            scale_start = scale_indices[0]
            selected_leaves = document_selected[
                (document_selected >= scale_start)
                & (document_selected < scale_start + scale_indices.shape[0])
            ] - scale_start
            document_rows.append(
                _routing_rows_for_scale(
                    selected_leaves,
                    scale=scale,
                    leaf_count=scale_indices.shape[0],
                    descriptor_width=descriptor_width,
                )
            )
        packed = torch.cat(tuple(document_rows), dim=0)
        rows.append(packed)
        row_counts.append(packed.shape[0])
    counts = full_document_offsets.new_tensor(row_counts, dtype=torch.int64)
    return PackedIntegerDescriptorRows(
        values=torch.cat(tuple(rows), dim=0),
        document_row_offsets=torch.cat(
            (
                counts.new_zeros(1),
                counts.cumsum(0),
            )
        ),
    )


def _row_masks(rows: torch.Tensor) -> torch.Tensor:
    width = rows.shape[1] - 3
    ordinals = torch.arange(width, device=rows.device)
    return rows[:, 3:][ordinals[None, :] < rows[:, 2:3]].reshape(-1)


def decode_zero_tree_source_indices(
    routing_rows: PackedIntegerDescriptorRows,
    full_document_offsets: torch.Tensor,
    scale_sequence_indices: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Replay exact route rows into ordered packed coefficient positions."""

    selected = []
    document_count = full_document_offsets.shape[0] - 1
    for document in range(document_count):
        row_start = int(routing_rows.document_row_offsets[document])
        row_stop = int(routing_rows.document_row_offsets[document + 1])
        document_rows = routing_rows.values[row_start:row_stop]
        document_start = full_document_offsets[document]
        document_stop = full_document_offsets[document + 1]
        for scale, indices in enumerate(scale_sequence_indices):
            scale_indices = indices[
                (indices >= document_start) & (indices < document_stop)
            ]
            scale_rows = document_rows[document_rows[:, 0].eq(scale)]
            root = _row_masks(scale_rows[scale_rows[:, 1].eq(0)])[0]
            parents = torch.arange(
                int(root),
                dtype=torch.int64,
                device=routing_rows.values.device,
            )
            depth = _tree_depth(scale_indices.shape[0])
            for level in range(depth):
                masks = _row_masks(
                    scale_rows[scale_rows[:, 1].eq(level + 1)]
                )
                child_slots = torch.arange(
                    4,
                    dtype=torch.int64,
                    device=masks.device,
                )
                live = (
                    masks[:, None]
                    & (torch.ones_like(child_slots)[None, :] << child_slots)
                ).ne(0)
                parents = (
                    parents[:, None] * 4 + child_slots[None, :]
                )[live]
            selected.append(scale_indices.index_select(0, parents))
    return torch.cat(tuple(selected))


__all__ = [
    "decode_zero_tree_source_indices",
    "prepare_zero_tree_routing_rows",
]
