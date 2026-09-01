"""Packed separable Haar analysis for spectral-tokenizer data sources."""

from typing import NamedTuple

import torch


INVERSE_SQRT2 = 2.0 ** -0.5


class PackedPlane(NamedTuple):
    """Document-major flat values and their unrelated two-dimensional shapes."""

    values: torch.Tensor
    shapes: tuple[tuple[int, int], ...]


class PackedSubbands(NamedTuple):
    """A packed ragged orthonormal Haar coefficient hierarchy."""

    levels: int
    shapes: tuple[tuple[int, int], ...]
    approx: PackedPlane
    details: tuple[
        tuple[PackedPlane, PackedPlane, PackedPlane],
        ...,
    ]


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


def _haar_dwt1(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold pairs and propagate an unpaired terminal value as smooth."""

    pair_count = values.shape[-1] // 2
    smooth, detail = butterfly_fold(
        values[..., : 2 * pair_count : 2],
        values[..., 1 : 2 * pair_count : 2],
    )
    return (
        torch.cat((smooth, values[..., 2 * pair_count :]), dim=-1),
        detail,
    )


def haar_dwt2_sequence_tile(
    values: torch.Tensor,
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the paper's separable orthonormal Haar analysis to flat fields."""

    channels = values.shape[-1]
    rows = torch.as_strided(
        values,
        size=(height, channels, width),
        stride=(width * channels, 1, channels),
    )
    horizontal_low, horizontal_high = _haar_dwt1(rows)

    low_rows = horizontal_low.permute(2, 1, 0)
    high_rows = horizontal_high.permute(2, 1, 0)
    ll, hl = _haar_dwt1(low_rows)
    lh, hh = _haar_dwt1(high_rows)

    def flatten_rows(sequences: torch.Tensor) -> torch.Tensor:
        return (
            sequences.permute(2, 0, 1)
            .contiguous()
            .view(-1, channels)
        )

    return tuple(
        flatten_rows(sequences)
        for sequences in (ll, lh, hl, hh)
    )


def _concatenate_documents(
    values: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    return values[0] if len(values) == 1 else torch.cat(values)


def _haar_dwt2_packed(
    plane: PackedPlane,
) -> tuple[PackedPlane, PackedPlane, PackedPlane, PackedPlane]:
    """Analyze unrelated document shapes without point-routing tensors."""

    document_values = []
    offset = 0
    for height, width in plane.shapes:
        count = height * width
        document_values.append(
            haar_dwt2_sequence_tile(
                plane.values[offset : offset + count],
                height,
                width,
            )
        )
        offset += count

    low_heights = tuple((height + 1) // 2 for height, _ in plane.shapes)
    high_heights = tuple(height // 2 for height, _ in plane.shapes)
    low_widths = tuple((width + 1) // 2 for _, width in plane.shapes)
    high_widths = tuple(width // 2 for _, width in plane.shapes)
    band_shapes = (
        tuple(zip(low_heights, low_widths)),
        tuple(zip(low_heights, high_widths)),
        tuple(zip(high_heights, low_widths)),
        tuple(zip(high_heights, high_widths)),
    )
    return tuple(
        PackedPlane(
            _concatenate_documents(
                tuple(values[band] for values in document_values)
            ),
            band_shapes[band],
        )
        for band in range(4)
    )


def _analyze_packed_plane(
    plane: PackedPlane,
    levels: int,
) -> PackedSubbands:
    """Apply the one multilevel Haar scanline traversal."""

    current = plane
    details = []
    for _ in range(levels):
        current, lh, hl, hh = _haar_dwt2_packed(current)
        details.append((lh, hl, hh))
    details.reverse()
    return PackedSubbands(
        levels=levels,
        shapes=plane.shapes,
        approx=current,
        details=tuple(details),
    )


def haar_idwt1(
    low: torch.Tensor,
    high: torch.Tensor,
) -> torch.Tensor:
    """Invert one orthonormal Haar split along the final dimension."""

    pair_count = high.shape[-1]
    output = low.new_empty(*low.shape[:-1], low.shape[-1] + pair_count)
    even, odd = butterfly_unfold(low[..., :pair_count], high)
    output[..., : 2 * pair_count : 2] = even
    output[..., 1 : 2 * pair_count : 2] = odd
    output[..., 2 * pair_count :] = low[..., pair_count:]
    return output


def haar_idwt2(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
) -> torch.Tensor:
    """Invert one separable orthonormal Haar level."""

    horizontal_low = haar_idwt1(
        ll.transpose(-1, -2),
        hl.transpose(-1, -2),
    ).transpose(-1, -2)
    horizontal_high = haar_idwt1(
        lh.transpose(-1, -2),
        hh.transpose(-1, -2),
    ).transpose(-1, -2)
    return haar_idwt1(horizontal_low, horizontal_high)


def analyze_flat_values(
    values: torch.Tensor,
    *,
    shape: tuple[int, int],
    levels: int,
) -> PackedSubbands:
    """Analyze one already sampled flat field without a source callback.

    This is the procedural-source boundary: source sampling finishes first,
    then the ordinary orthonormal Haar operation consumes the literal flat
    value relation.  No function-valued source record or captured sampling
    closure enters coefficient analysis.
    """

    return _analyze_packed_plane(PackedPlane(values, (shape,)), levels)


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
    "PackedPlane",
    "PackedSubbands",
    "analyze_flat_values",
    "analyze_requested_haar_support",
    "butterfly_fold",
    "butterfly_unfold",
    "haar_dwt2_sequence_tile",
    "haar_idwt1",
    "haar_idwt2",
    "requested_haar_raster_support",
]
