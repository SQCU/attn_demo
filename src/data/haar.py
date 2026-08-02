"""Packed separable Haar analysis for spectral-tokenizer data sources."""

import math

import torch

from .cdf97 import (
    PackedSubbands,
    analyze_packed_scanlines as analyze_packed_scanlines_with,
    analyze_single_scanlines as analyze_single_scanlines_with,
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
    scale = 1.0 / math.sqrt(2.0)

    horizontal_even = rows[..., 0::2]
    horizontal_odd = rows[..., 1::2]
    horizontal_low = (horizontal_even + horizontal_odd) * scale
    horizontal_high = (horizontal_even - horizontal_odd) * scale

    low_rows = horizontal_low.permute(2, 1, 0)
    high_rows = horizontal_high.permute(2, 1, 0)
    ll = (low_rows[..., 0::2] + low_rows[..., 1::2]) * scale
    hl = (low_rows[..., 0::2] - low_rows[..., 1::2]) * scale
    lh = (high_rows[..., 0::2] + high_rows[..., 1::2]) * scale
    hh = (high_rows[..., 0::2] - high_rows[..., 1::2]) * scale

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


def analyze_packed_scanlines(*args, **kwargs) -> PackedSubbands:
    """Analyze unrelated flat fields with the Haar tile operation."""

    return analyze_packed_scanlines_with(
        *args,
        **kwargs,
        analysis_tile=haar_dwt2_sequence_tile,
    )


def analyze_single_scanlines(*args, **kwargs) -> PackedSubbands:
    """Analyze one flat field with the Haar tile operation."""

    return analyze_single_scanlines_with(
        *args,
        **kwargs,
        analysis_tile=haar_dwt2_sequence_tile,
    )


__all__ = [
    "analyze_packed_scanlines",
    "analyze_single_scanlines",
    "haar_dwt2_sequence_tile",
]
