"""Private cell order for the archived packed Haar coefficient format."""

import torch


# ── Dataset-format-v1 archival cell order (quarantined) ─────────────────
#
# CONSOLIDATION (2026-08-28): these private functions are the byte layout of
# the pre-existing packed-brick dataset artifacts
# (data/dragon_fields_haar_multiaspect_262144 and siblings). They are the
# absorbed remains of the deleted fixed-2-D `src/data/morton.py` and exist
# ONLY so already-published artifact bytes keep their meaning. They are not
# an ordering: nothing may import them, and the model-side refinement /
# serialization order is exclusively `src.data.header.plane_morton_order`
# (the declared-schedule order — identical to this layout on square
# power-of-two planes, intentionally not consulted for storage). A future
# artifact rebuild under the schedule order retires this block with the old
# dataset identity.


def _format_v1_bounded_extent(
    limit: int,
    start: torch.Tensor,
    span: int,
) -> torch.Tensor:
    return (limit - start).clamp(min=0, max=span)


def _format_v1_rectangular_ranks(
    height: int,
    width: int,
    level_count: int,
    device: torch.device | str | None,
) -> torch.Tensor:
    point_count = height * width
    plane_indices = torch.arange(
        point_count,
        dtype=torch.int64,
        device=device,
    )
    rows = torch.div(plane_indices, width, rounding_mode="floor")
    columns = plane_indices.remainder(width)
    ranks = torch.zeros_like(plane_indices)
    for bit in reversed(range(level_count)):
        half = 1 << bit
        parent_shift = bit + 1
        row_base = (rows >> parent_shift) << parent_shift
        column_base = (columns >> parent_shift) << parent_shift
        upper_rows = _format_v1_bounded_extent(height, row_base, half)
        lower_rows = _format_v1_bounded_extent(height, row_base + half, half)
        left_columns = _format_v1_bounded_extent(width, column_base, half)
        right_columns = _format_v1_bounded_extent(
            width,
            column_base + half,
            half,
        )
        child = (((rows >> bit) & 1) << 1) | ((columns >> bit) & 1)
        ranks = ranks + upper_rows * left_columns * (child > 0).to(torch.int64)
        ranks = ranks + upper_rows * right_columns * (child > 1).to(torch.int64)
        ranks = ranks + lower_rows * left_columns * (child > 2).to(torch.int64)
    return ranks


def _format_v1_plane_inverse(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Recover archived cell rank for every dense Mallat-plane position."""

    return _format_v1_rectangular_ranks(
        height,
        width,
        (max(height, width) - 1).bit_length(),
        device,
    )
