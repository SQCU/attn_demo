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
    horizontal_low, horizontal_high = butterfly_fold(
        rows[..., 0::2],
        rows[..., 1::2],
    )

    low_rows = horizontal_low.permute(2, 1, 0)
    high_rows = horizontal_high.permute(2, 1, 0)
    ll, hl = butterfly_fold(low_rows[..., 0::2], low_rows[..., 1::2])
    lh, hh = butterfly_fold(high_rows[..., 0::2], high_rows[..., 1::2])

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

    output = low.new_empty(*low.shape[:-1], low.shape[-1] + high.shape[-1])
    even, odd = butterfly_unfold(low, high)
    output[..., 0::2] = even
    output[..., 1::2] = odd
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


__all__ = [
    "INVERSE_SQRT2",
    "PackedPlane",
    "PackedSubbands",
    "analyze_flat_values",
    "butterfly_fold",
    "butterfly_unfold",
    "haar_dwt2_sequence_tile",
    "haar_idwt1",
    "haar_idwt2",
]
