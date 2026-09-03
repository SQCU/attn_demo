"""Fixed causal-transformer carrier geometry."""

from __future__ import annotations

ATTENTION_BLOCK_SIZE = 128


def padded_row_capacity(physical_row_capacity: int) -> int:
    """The one compile-stable carrier size for a declared capacity."""

    blocks = -(-physical_row_capacity // ATTENTION_BLOCK_SIZE)
    return blocks * ATTENTION_BLOCK_SIZE


__all__ = [
    "ATTENTION_BLOCK_SIZE",
    "padded_row_capacity",
]
