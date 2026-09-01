"""Fixed-capacity carriers for every backbone span execution.

SPECIFICATION

The counted-terminal kernels and the flex block mask both take a buffer of
declared capacity plus a device row count; raggedness is data inside fixed
shapes, never a shape. This module is the one place that converts a
data-sized span into that convention:

- states are scattered into the prefix of a zeroed ``[padded_capacity, H]``
  carrier, where ``padded_capacity`` is the declared physical row capacity
  rounded up once to the attention block size — a single compile-stable
  shape per configuration, independent of any document;
- pad rows form one extra document with consecutive positions, so the
  packed-relation invariants (sorted per-document positions) hold on the
  padded relation and the block band program stays linear;
- the true row count rides as the int32 device terminal, which the counted
  kernels and the mask's ``within_terminal`` predicate already honor.

Data never causes an allocation shape: every tensor entering the backbone
has the same shape for the life of a configuration.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from src.data.header import exclusive_prefix_offsets


ATTENTION_BLOCK_SIZE = 128


def padded_row_capacity(physical_row_capacity: int) -> int:
    """The one compile-stable carrier size for a declared capacity."""

    blocks = -(-physical_row_capacity // ATTENTION_BLOCK_SIZE)
    return blocks * ATTENTION_BLOCK_SIZE


class CapacityPaddedSpanOperands(NamedTuple):
    """Fixed-shape backbone operands with their true device row terminal."""

    states: torch.Tensor
    logical_positions: torch.Tensor
    document_ids: torch.Tensor
    document_offsets: torch.Tensor
    terminal: torch.Tensor
    row_count: int


def capacity_padded_span_operands(
    raw_states: torch.Tensor,
    document_ids: torch.Tensor,
    logical_positions: torch.Tensor,
    document_count: int,
    *,
    physical_row_capacity: int,
) -> CapacityPaddedSpanOperands:
    """Scatter one data-sized span into the fixed-capacity convention."""

    row_count = raw_states.shape[0]
    capacity = padded_row_capacity(physical_row_capacity)
    match row_count <= capacity:
        case True:
            pass
        case False:
            raise ValueError(
                "span exceeds the declared physical carrier: rows="
                f"{row_count}, capacity={capacity}"
            )
    pad_count = capacity - row_count
    states = raw_states.new_zeros(capacity, raw_states.shape[1])
    states[:row_count] = raw_states
    device = logical_positions.device
    padded_positions = torch.cat(
        (
            logical_positions,
            torch.arange(pad_count, dtype=torch.int64, device=device),
        )
    )
    padded_document_ids = torch.cat(
        (
            document_ids,
            torch.full(
                (pad_count,),
                document_count,
                dtype=torch.int64,
                device=device,
            ),
        )
    )
    document_counts = torch.bincount(
        padded_document_ids,
        minlength=document_count + 1,
    )
    padded_document_offsets = exclusive_prefix_offsets(document_counts)
    return CapacityPaddedSpanOperands(
        states=states,
        logical_positions=padded_positions,
        document_ids=padded_document_ids,
        document_offsets=padded_document_offsets,
        terminal=torch.tensor(
            row_count,
            dtype=torch.int32,
            device=device,
        ),
        row_count=row_count,
    )


__all__ = [
    "ATTENTION_BLOCK_SIZE",
    "CapacityPaddedSpanOperands",
    "capacity_padded_span_operands",
    "padded_row_capacity",
]
