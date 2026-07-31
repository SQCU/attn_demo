"""Native-array execution of the exact even-axis four-level CDF 9/7 analysis.

The source layouts admitted by this execution scope are quantum-sixteen, so
both spatial axes remain even through all four levels.  CPU tensors expose
their storage to NumPy without a copy; the lifting steps below consequently
run as contiguous native vector loops while preserving the flat coefficient
document boundary used by the rest of the codec.
"""

import numpy
import torch

import wavelets


def _lifting_scalar(value: float, dtype: numpy.dtype) -> numpy.ndarray:
    return numpy.asarray(value, dtype=dtype)


def _dwt_even_last(
    values: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Lift an even final axis with the repository's replicated boundaries."""

    low = numpy.ascontiguousarray(values[..., 0::2])
    high = numpy.ascontiguousarray(values[..., 1::2])
    alpha = _lifting_scalar(wavelets.CDF97_ALPHA, values.dtype)
    beta = _lifting_scalar(wavelets.CDF97_BETA, values.dtype)
    gamma = _lifting_scalar(wavelets.CDF97_GAMMA, values.dtype)
    delta = _lifting_scalar(wavelets.CDF97_DELTA, values.dtype)
    gain_low = _lifting_scalar(
        2.0**0.5 / wavelets.CDF97_K,
        values.dtype,
    )
    gain_high = _lifting_scalar(
        wavelets.CDF97_K / 2.0**0.5,
        values.dtype,
    )

    high[..., :-1] += alpha * (
        low[..., :-1] + low[..., 1:]
    )
    high[..., -1:] += alpha * (
        low[..., -1:] + low[..., -1:]
    )
    low[..., :1] += beta * (
        high[..., :1] + high[..., :1]
    )
    low[..., 1:] += beta * (
        high[..., :-1] + high[..., 1:]
    )
    high[..., :-1] += gamma * (
        low[..., :-1] + low[..., 1:]
    )
    high[..., -1:] += gamma * (
        low[..., -1:] + low[..., -1:]
    )
    low[..., :1] += delta * (
        high[..., :1] + high[..., :1]
    )
    low[..., 1:] += delta * (
        high[..., :-1] + high[..., 1:]
    )
    low *= gain_low
    high *= gain_high
    return low, high


def _dwt2_even(
    values: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    horizontal_low, horizontal_high = _dwt_even_last(
        values.transpose(0, 2, 1)
    )
    ll, hl = _dwt_even_last(horizontal_low.transpose(2, 1, 0))
    lh, hh = _dwt_even_last(horizontal_high.transpose(2, 1, 0))
    return tuple(
        numpy.ascontiguousarray(band.transpose(2, 0, 1))
        for band in (ll, lh, hl, hh)
    )


def analyze_four_levels(
    values: torch.Tensor,
    height: int,
    width: int,
) -> tuple[
    torch.Tensor,
    tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ...,
    ],
]:
    """Return a flat LL and coarse-to-fine details from one CPU document."""

    channels = values.shape[-1]
    current = values.detach().numpy().reshape(height, width, channels)
    details = []
    for _ in range(4):
        current, lh, hl, hh = _dwt2_even(current)
        details.append((lh, hl, hh))
    details.reverse()

    def flat_tensor(array: numpy.ndarray) -> torch.Tensor:
        return torch.from_numpy(array.reshape(-1, channels))

    return (
        flat_tensor(current),
        tuple(
            tuple(flat_tensor(band) for band in detail)
            for detail in details
        ),
    )
