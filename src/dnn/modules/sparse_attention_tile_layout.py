"""Physical tiling for one compact ragged attention sequence."""

from typing import NamedTuple

import torch

class PackedAttentionTileLayout(NamedTuple):
    """One compact ragged sequence exposed as bounded physical row tiles."""

    compact_to_tiled: torch.Tensor
    positions: torch.Tensor
    rows_per_tile: int


def allocate_packed_attention_tile_layout(
    reference: torch.Tensor,
    *,
    compact_row_capacity: int,
    expected_tile_count: int,
) -> PackedAttentionTileLayout:
    """Tile aggregate capacity without imposing a per-document row limit."""

    rows_per_tile = (
        compact_row_capacity + expected_tile_count - 1
    ) // expected_tile_count
    tile_count = (
        compact_row_capacity + rows_per_tile - 1
    ) // rows_per_tile
    physical_rows = tile_count * rows_per_tile
    device = reference.device
    return PackedAttentionTileLayout(
        compact_to_tiled=torch.arange(
            compact_row_capacity, dtype=torch.int64, device=device
        ),
        positions=torch.zeros(
            physical_rows, dtype=torch.int64, device=device
        ).view(tile_count, rows_per_tile),
        rows_per_tile=rows_per_tile,
    )


def fill_packed_attention_tile_layout(
    layout: PackedAttentionTileLayout,
    compact_positions: torch.Tensor,
) -> None:
    """Copy compact local positions into the physical tiled tensor view."""

    flat_positions = layout.positions.view(-1)
    flat_positions.zero_()
    flat_positions[: compact_positions.shape[0]].copy_(compact_positions)



__all__ = [
    "PackedAttentionTileLayout",
    "allocate_packed_attention_tile_layout",
    "fill_packed_attention_tile_layout",
]

