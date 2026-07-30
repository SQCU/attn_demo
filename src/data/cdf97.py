"""Streaming projection of a continuous field into CDF 9/7 coefficients.

The source is sampled as bounded flat point spans containing an integral
number of scanlines. The returned field values remain a flat list of
independent one-dimensional lifting rows: no tensor has both image-height and
image-width axes. Only horizontal lifting coefficients acquire a
two-dimensional layout before the vertical transform.
"""

from collections.abc import Callable

import torch

import wavelets


def analyze_scanlines(
    sample_scanline: Callable[[torch.Tensor], torch.Tensor],
    *,
    channels: int,
    height: int,
    width: int,
    levels: int,
    device: torch.device,
    maximum_points_per_call: int,
    dtype: torch.dtype = torch.float32,
) -> wavelets.Subbands:
    """Project a point-defined field without constructing a raster tensor.

    ``maximum_points_per_call`` is source configuration, not a model or batch
    constant. It bounds transient field samples while amortizing one field
    invocation across as many complete lifting rows as the source permits.
    """

    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    rows_per_call = max(1, maximum_points_per_call // width)
    low_rows = []
    high_rows = []
    for row_start in range(0, height, rows_per_call):
        row_stop = min(height, row_start + rows_per_call)
        row_count = row_stop - row_start
        xy = torch.stack(
            (
                x.repeat(row_count),
                y[row_start:row_stop].repeat_interleave(width),
            ),
            dim=-1,
        )
        values = sample_scanline(xy).reshape(
            channels * row_count,
            width,
        )
        low, high = wavelets.dwt1(values)
        low_rows.append(
            low.reshape(channels, row_count, low.shape[-1])
        )
        high_rows.append(
            high.reshape(channels, row_count, high.shape[-1])
        )

    horizontal_low = torch.cat(low_rows, dim=-2)
    horizontal_high = torch.cat(high_rows, dim=-2)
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
