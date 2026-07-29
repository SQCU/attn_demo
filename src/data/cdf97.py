"""Streaming projection of a continuous field into CDF 9/7 coefficients.

The source is sampled one scanline at a time. A scanline is immediately split
into horizontal lifting coefficients; a two-dimensional tensor of field
samples is therefore never constructed. All stored two-dimensional buffers
are already coefficient buffers.
"""

from collections.abc import Callable

import torch

import wavelets


def analyze_scanlines(
    sample_scanline: Callable[[torch.Tensor], torch.Tensor],
    *,
    batch: int,
    channels: int,
    height: int,
    width: int,
    levels: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> wavelets.Subbands:
    """Project a point-defined field without constructing a raster tensor."""

    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    low_rows = []
    high_rows = []
    for y in torch.linspace(
        -1.0,
        1.0,
        height,
        device=device,
        dtype=dtype,
    ):
        xy = torch.stack((x, torch.full_like(x, y)), dim=-1)
        values = sample_scanline(xy).reshape(batch, channels, width)
        low, high = wavelets.dwt1(values)
        low_rows.append(low)
        high_rows.append(high)

    horizontal_low = torch.stack(low_rows, dim=-2)
    horizontal_high = torch.stack(high_rows, dim=-2)
    ll, hl = wavelets.dwt1(horizontal_low.transpose(-1, -2))
    lh, hh = wavelets.dwt1(horizontal_high.transpose(-1, -2))
    current = ll.transpose(-1, -2)
    details = [
        (
            lh.transpose(-1, -2),
            hl.transpose(-1, -2),
            hh.transpose(-1, -2),
        )
    ]
    for _ in range(1, levels):
        current, lh, hl, hh = wavelets.dwt2(current)
        details.append((lh, hl, hh))
    details.reverse()
    return wavelets.Subbands(
        levels=levels,
        shape=(height, width),
        approx=current,
        details=tuple(details),
        normalized=True,
    )
