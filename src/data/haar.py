"""Packed separable Haar analysis for spectral-tokenizer data sources."""

import torch


INVERSE_SQRT2 = 2.0 ** -0.5


def butterfly_fold(
    even: torch.Tensor,
    odd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One unitary Haar butterfly: paired operands to smooth and detail."""

    return (even + odd) * INVERSE_SQRT2, (even - odd) * INVERSE_SQRT2


def butterfly_unfold(
    smooth: torch.Tensor,
    detail: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert one unitary Haar butterfly into its paired operands."""

    return (
        (smooth + detail) * INVERSE_SQRT2,
        (smooth - detail) * INVERSE_SQRT2,
    )


def requested_haar_raster_support(
    addresses: torch.Tensor,
    *,
    raster_height: int,
    raster_width: int,
    levels: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compile unique requested Haar rows into one raster-support relation.

    ``addresses`` uses the source-authored
    ``(basis_round, row, column, orientation)`` relation. The returned tensors
    are, respectively, flattened raster positions, unique-row owner IDs,
    orthonormal basis weights, unique-row offsets, and the inverse mapping from
    supplied request rows to unique request rows. All relation construction
    remains on the address device. Duplicate requests therefore share both
    source reads and coefficient reduction while retaining their input order.
    """

    requested = addresses.to(torch.int64)
    unique_addresses, requested_row_inverse = torch.unique(
        requested,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    basis_rounds = unique_addresses[:, 0]
    analysis_depths = torch.where(
        basis_rounds.eq(0),
        torch.full_like(basis_rounds, levels),
        levels - basis_rounds + 1,
    )
    support_extents = torch.bitwise_left_shift(
        torch.ones_like(analysis_depths),
        analysis_depths,
    )
    row_starts = unique_addresses[:, 1] * support_extents
    column_starts = unique_addresses[:, 2] * support_extents
    row_counts = torch.minimum(
        support_extents,
        raster_height - row_starts,
    )
    column_counts = torch.minimum(
        support_extents,
        raster_width - column_starts,
    )
    support_counts = row_counts * column_counts
    support_offsets = torch.cat(
        (
            support_counts.new_zeros(1),
            support_counts.cumsum(0),
        )
    )
    support_row_ids = torch.repeat_interleave(
        torch.arange(
            unique_addresses.shape[0],
            dtype=torch.int64,
            device=unique_addresses.device,
        ),
        support_counts,
    )
    support_ordinals = (
        torch.arange(
            support_offsets[-1],
            dtype=torch.int64,
            device=unique_addresses.device,
        )
        - support_offsets.index_select(0, support_row_ids)
    )
    row_extents = support_extents.index_select(0, support_row_ids)
    live_column_counts = column_counts.index_select(0, support_row_ids)
    local_rows = torch.div(
        support_ordinals,
        live_column_counts,
        rounding_mode="floor",
    )
    local_columns = support_ordinals.remainder(live_column_counts)
    row_addresses = unique_addresses.index_select(0, support_row_ids)
    raster_rows = row_addresses[:, 1] * row_extents + local_rows
    raster_columns = row_addresses[:, 2] * row_extents + local_columns
    raster_positions = raster_rows * raster_width + raster_columns

    orientations = row_addresses[:, 3]
    row_depths = analysis_depths.index_select(0, support_row_ids)
    row_weights = _requested_haar_axis_weights(
        raster_rows,
        axis_extent=raster_height,
        analysis_depths=row_depths,
        detail=torch.bitwise_and(orientations, 2).ne(0),
        levels=levels,
    )
    column_weights = _requested_haar_axis_weights(
        raster_columns,
        axis_extent=raster_width,
        analysis_depths=row_depths,
        detail=torch.bitwise_and(orientations, 1).ne(0),
        levels=levels,
    )
    support_weights = row_weights * column_weights
    return (
        raster_positions,
        support_row_ids,
        support_weights,
        support_offsets,
        requested_row_inverse,
    )


def analyze_requested_haar_support(
    sampled_support_values: torch.Tensor,
    support_row_ids: torch.Tensor,
    support_weights: torch.Tensor,
    support_offsets: torch.Tensor,
    requested_row_inverse: torch.Tensor,
) -> torch.Tensor:
    """Reduce one sampled support relation into requested Haar coefficients."""

    unique_values = torch.zeros(
        (support_offsets.shape[0] - 1, sampled_support_values.shape[1]),
        dtype=sampled_support_values.dtype,
        device=sampled_support_values.device,
    ).index_add(
        0,
        support_row_ids,
        sampled_support_values * support_weights[:, None].to(
            sampled_support_values.dtype
        ),
    )
    return unique_values.index_select(0, requested_row_inverse)


def _requested_haar_axis_weights(
    sample_positions: torch.Tensor,
    *,
    axis_extent: int,
    analysis_depths: torch.Tensor,
    detail: torch.Tensor,
    levels: int,
) -> torch.Tensor:
    """Evaluate one-dimensional Haar path weights under unary tail carry."""

    weights = torch.ones(
        sample_positions.shape[0],
        dtype=torch.float32,
        device=sample_positions.device,
    )
    for level in range(levels):
        stride = 1 << level
        preceding_extent = (axis_extent + stride - 1) // stride
        preceding_positions = torch.bitwise_right_shift(
            sample_positions,
            level,
        )
        unpaired_tail = preceding_positions.eq(preceding_extent - 1) & bool(
            preceding_extent % 2
        )
        weights = weights * torch.where(
            analysis_depths.gt(level) & ~unpaired_tail,
            torch.full_like(weights, INVERSE_SQRT2),
            torch.ones_like(weights),
        )
    top_child_positions = torch.bitwise_right_shift(
        sample_positions,
        (analysis_depths - 1).clamp_min(0),
    )
    return weights * torch.where(
        detail & torch.bitwise_and(top_child_positions, 1).ne(0),
        -torch.ones_like(weights),
        torch.ones_like(weights),
    )


__all__ = [
    "INVERSE_SQRT2",
    "analyze_requested_haar_support",
    "butterfly_fold",
    "butterfly_unfold",
    "requested_haar_raster_support",
]
