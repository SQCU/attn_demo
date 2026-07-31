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


def _fixed_domain_plane_inverse(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Rectangular ranks over the complete signed-int64 2-D Morton domain."""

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
    bits_per_axis = (torch.iinfo(torch.int64).bits - 1) // 2
    for bit in reversed(range(bits_per_axis)):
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


_compiled_fixed_domain_plane_inverse = torch.compile(
    _fixed_domain_plane_inverse,
    dynamic=True,
    fullgraph=True,
)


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


def complete_4x4_tile_inverse(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Map row-major 4x4 tiles to their Morton rank."""

    return _compiled_fixed_domain_plane_inverse(
        height // 4,
        width // 4,
        device,
    )


def complete_4x4_cell_ranks(
    plane_indices: torch.Tensor,
    width: int,
    tile_inverse: torch.Tensor,
) -> torch.Tensor:
    """Map plane indices through complete 4x4 Morton suffixes.

    Quantum-four rectangular dimensions make every two-bit spatial suffix a
    complete 4x4 tile. Its 16 cells are contiguous in the global Morton walk,
    so the exact cell rank is ``tile_rank * 16 + interleave(y_low, x_low)``.
    """

    rows = torch.div(
        plane_indices,
        width,
        rounding_mode="floor",
    )
    columns = plane_indices.remainder(width)
    tile_width = width // 4
    tile_indices = (rows >> 2) * tile_width + (columns >> 2)
    local_ranks = (
        ((rows & 2) << 2)
        | ((columns & 2) << 1)
        | ((rows & 1) << 1)
        | (columns & 1)
    )
    return (
        tile_inverse.index_select(0, tile_indices) * 16
        + local_ranks
    )


def complete_4x4_plane_inverse(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Construct the exact cell inverse through a 16x smaller tile rank."""

    plane_indices = torch.arange(
        height * width,
        dtype=torch.int64,
        device=device,
    )
    return complete_4x4_cell_ranks(
        plane_indices,
        width,
        complete_4x4_tile_inverse(height, width, device),
    )
