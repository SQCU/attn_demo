"""Morton rank for packed coefficient planes.

The permutation is part of the coefficient document type: prefixes traverse
the packed multiresolution plane coarse to fine.  It is not an image
serializer and has no sample-grid input or output.
"""

import torch


def _bounded_extent(
    limit: int,
    start: torch.Tensor,
    span: int,
) -> torch.Tensor:
    return (limit - start).clamp(min=0, max=span)


def plane_inverse(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Map every row-major plane index directly to rectangular Morton rank.

    For each coordinate and each quadtree level, its rank gains the number of
    in-bounds cells belonging to earlier siblings of the selected child.
    Missing parts of the enclosing power-of-two square therefore contribute
    zero without ever being enumerated. The construction is exact for arbitrary
    rectangular extents and costs O(height * width * log2(max side)).
    """

    point_count = height * width
    plane_indices = torch.arange(
        point_count,
        dtype=torch.int64,
        device=device,
    )
    rows = torch.div(
        plane_indices,
        width,
        rounding_mode="floor",
    )
    columns = plane_indices.remainder(width)
    ranks = torch.zeros_like(plane_indices)
    level_count = (max(height, width) - 1).bit_length()

    for bit in reversed(range(level_count)):
        half = 1 << bit
        parent_shift = bit + 1
        row_base = (rows >> parent_shift) << parent_shift
        column_base = (columns >> parent_shift) << parent_shift
        upper_rows = _bounded_extent(height, row_base, half)
        lower_rows = _bounded_extent(
            height,
            row_base + half,
            half,
        )
        left_columns = _bounded_extent(
            width,
            column_base,
            half,
        )
        right_columns = _bounded_extent(
            width,
            column_base + half,
            half,
        )
        child = (((rows >> bit) & 1) << 1) | (
            (columns >> bit) & 1
        )
        ranks = ranks + (
            upper_rows
            * left_columns
            * (child > 0).to(torch.int64)
        )
        ranks = ranks + (
            upper_rows
            * right_columns
            * (child > 1).to(torch.int64)
        )
        ranks = ranks + (
            lower_rows
            * left_columns
            * (child > 2).to(torch.int64)
        )

    return ranks


def plane_order(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Morton-rank-to-plane-index order and its inverse."""

    inverse = plane_inverse(height, width, device)
    plane_indices = torch.arange(
        inverse.shape[0],
        dtype=torch.int64,
        device=inverse.device,
    )
    order = torch.empty_like(inverse)
    order.scatter_(0, inverse, plane_indices)
    return order, inverse
