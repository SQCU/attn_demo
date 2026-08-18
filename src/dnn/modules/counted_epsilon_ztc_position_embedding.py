"""Counted epsilon-ZTC field position embeddings."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from de_fault_transformer.counted_terminal import counted_embedding_bag

from .counted_epsilon_ztc_rvq_workspace import (
    CountedEpsilonZTCFieldRVQWorkspace,
)


_INDEX_ROWS_PER_PROGRAM = 64


@triton.jit
def _position_embedding_indices_kernel(
    scale_ids,
    ordinals,
    address_row_base,
    logical_row_count,
    indices,
    offset2bag,
    ROW_CAPACITY: tl.constexpr,
    RADICES: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    BAG_WIDTH: tl.constexpr,
):
    rows = tl.program_id(0) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_live = rows < terminal
    base = tl.load(address_row_base).to(tl.int64)
    scales = tl.load(scale_ids + base + rows, mask=row_live, other=0).to(tl.int64)
    morton = tl.load(ordinals + base + rows, mask=row_live, other=0).to(tl.int64)
    lanes = tl.arange(0, BAG_WIDTH)
    coordinate = lanes // RADICES
    radix = lanes % RADICES
    values = tl.where(coordinate[None, :] == 0, scales[:, None], morton[:, None])
    digit = (values >> (8 * radix[None, :])) & 255
    embedding_row = coordinate[None, :] * RADICES * 256 + radix[None, :] * 256 + digit
    padding_index = 2 * RADICES * 256
    tl.store(
        indices + rows[:, None] * BAG_WIDTH + lanes[None, :],
        tl.where(row_live[:, None], embedding_row, padding_index),
        mask=(rows < ROW_CAPACITY)[:, None],
    )
    tl.store(
        offset2bag + rows[:, None] * BAG_WIDTH + lanes[None, :],
        rows[:, None],
        mask=(rows < ROW_CAPACITY)[:, None],
    )


def counted_epsilon_ztc_field_position_embedding(
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    address_row_base: torch.Tensor,
    embedding: torch.nn.EmbeddingBag,
    logical_row_count: torch.Tensor,
    workspace: CountedEpsilonZTCFieldRVQWorkspace,
    *,
    radix_count: int,
) -> torch.Tensor:
    """Apply the ordinary embedding bag to device-counted Morton bytes."""

    bag_width = 2 * radix_count
    if torch.compiler.is_compiling():
        # Compile-visible path: the kernel writes every element of both
        # index buffers (rows < ROW_CAPACITY, all BAG_WIDTH lanes), so fresh
        # tensors of the exact addressed geometry replace the workspace
        # arenas; the embedding bag below reads the fresh tensors.
        indices = torch.empty(
            workspace.row_capacity,
            bag_width,
            dtype=workspace.position_indices.dtype,
            device=workspace.position_indices.device,
        )
        offset2bag = torch.empty(
            workspace.row_capacity * bag_width,
            dtype=workspace.position_offset2bag.dtype,
            device=workspace.position_offset2bag.device,
        )
    else:
        indices = workspace.position_indices.view(
            workspace.row_capacity, bag_width
        )
        offset2bag = workspace.position_offset2bag
    _position_embedding_indices_kernel[
        (triton.cdiv(workspace.row_capacity + 1, _INDEX_ROWS_PER_PROGRAM),)
    ](
        scale_ids,
        ordinals,
        address_row_base,
        logical_row_count,
        indices,
        offset2bag,
        ROW_CAPACITY=workspace.row_capacity,
        RADICES=radix_count,
        ROW_BLOCK=_INDEX_ROWS_PER_PROGRAM,
        BAG_WIDTH=bag_width,
        num_warps=4,
    )
    return counted_embedding_bag(
        indices,
        embedding.weight,
        logical_row_count,
        offset2bag,
        workspace.position_empty_bag_metadata,
        padding_index=embedding.num_embeddings,
        output_scale=bag_width**-0.5,
    )


__all__ = ["counted_epsilon_ztc_field_position_embedding"]
