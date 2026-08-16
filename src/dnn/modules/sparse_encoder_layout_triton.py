"""Public sparse encoder layout operations.

Implementations are separated by responsibility; this header preserves the
single existing import surface without owning alternate behavior.
"""

from .sparse_attention_band_layout import (
    allocate_sparse_attention_band_tensors,
    fill_sparse_attention_band_tensors,
)
from .sparse_attention_tile_layout import (
    PackedAttentionTileLayout,
    allocate_packed_attention_tile_layout,
    fill_packed_attention_tile_layout,
)
from .sparse_encoder_prefix_layout import (
    SparseEncoderPrefixLayouts,
    allocate_sparse_encoder_prefix_tensors,
    fill_sparse_encoder_prefix_tensors,
)
from .sparse_layout_common import compose_counted_positions

__all__ = [
    "PackedAttentionTileLayout",
    "SparseEncoderPrefixLayouts",
    "allocate_packed_attention_tile_layout",
    "allocate_sparse_attention_band_tensors",
    "allocate_sparse_encoder_prefix_tensors",
    "compose_counted_positions",
    "fill_packed_attention_tile_layout",
    "fill_sparse_attention_band_tensors",
    "fill_sparse_encoder_prefix_tensors",
]
