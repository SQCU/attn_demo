"""Common tensor product on the active blocks of a finite field, on any torch device."""
from __future__ import annotations

from functools import lru_cache
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

INVERSE_SQRT2 = 2.0 ** -0.5
CHIRP_RATE_Q16_DENOMINATOR = 1 << 16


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


def _chirp_phase(
    block_count: int,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    import torch
    domain_rank = block_extents.shape[0]
    phase = torch.zeros(
        (block_count,) + tuple(int(value) for value in block_extents),
        dtype=dtype,
        device=device,
    )
    rates = chirp_rates_q16.to(dtype) / float(CHIRP_RATE_Q16_DENOMINATOR)
    for axis in range(domain_rank):
        extent = int(block_extents[axis])
        local = (
            torch.arange(extent, dtype=dtype, device=device) + 0.5
        ) / float(extent) - 0.5
        local_shape = [1] * (domain_rank + 1)
        local_shape[axis + 1] = extent
        rate_shape = [block_count] + [1] * domain_rank
        phase = phase + rates[:, axis].reshape(rate_shape) * local.square().reshape(
            local_shape
        )
    return phase


def _modulation(count,extents,rates,dtype,device,sign):
    import torch
    if isinstance(rates,int):
        n, = extents
        return _one_window(int(n),rates,dtype,device,sign)
    phase = _chirp_phase(count,extents,rates,dtype,device)
    return torch.polar(torch.ones_like(phase),sign*2.0*math.pi*phase)


@lru_cache(maxsize=64)
def _one_window(n,rate,dtype,device,sign):
    # An explicit scalar rate denotes translation of one temporal window.
    # Keep the one row and broadcast it across the strips that consume it.
    import torch
    return _modulation(1,torch.tensor([n]),torch.tensor([[rate]],device=device),dtype,device,sign)


def _pair(a,b,axis,length,span,balanced,inverse=False):
    """For a partial final pair, align its smooth vector with a constant.

    Complete pairs use the ordinary butterfly. The last short subtree
    carries the square root of its actual number of leaves. The two by
    two orthogonal matrix is its own inverse.
    """
    import torch
    operation = butterfly_unfold if inverse else butterfly_fold
    if not balanced or not 0 < length%(2*span)-span < span:
        return operation(a,b)
    tail = length%(2*span)-span
    left = math.sqrt(span/(span+tail))
    right = math.sqrt(tail/(span+tail))
    n = a.size(axis)-1
    first,second = operation(a.narrow(axis,0,n),b.narrow(axis,0,n))
    u,v = a.narrow(axis,n,1),b.narrow(axis,n,1)
    return (torch.cat((first,left*u+right*v),axis),
            torch.cat((second,right*u-left*v),axis))


def _axis_haar_forward(tensor: torch.Tensor, axis: int, balanced=False) -> torch.Tensor:
    """Full-depth bounded orthonormal Haar along one axis, Mallat-packed.

    Detail bands of each fold level are appended after the smooth prefix,
    finest level last; an odd leftover passes through unchanged. Exactly
    invertible by `_axis_haar_inverse`.
    """

    import torch
    length = tensor.shape[axis]
    parts: list[torch.Tensor] = []
    current = tensor
    while current.shape[axis] > 1:
        even = current[(slice(None),) * axis + (slice(0, None, 2),)]
        odd = current[(slice(None),) * axis + (slice(1, None, 2),)]
        pairs = odd.shape[axis]
        smooth_pairs, detail = _pair(even.narrow(axis,0,pairs),odd,axis,length,
                                     1<<len(parts),balanced)
        smooth = torch.cat(
            (
                smooth_pairs,
                even.narrow(axis, pairs, even.shape[axis] - pairs),
            ),
            dim=axis,
        )
        parts.append(detail)
        current = smooth
    return torch.cat([current] + list(reversed(parts)), dim=axis)


def _axis_haar_inverse(tensor: torch.Tensor, axis: int, balanced=False) -> torch.Tensor:
    import torch
    length = tensor.shape[axis]
    fold_pairs: list[int] = []
    current_length = length
    while current_length > 1:
        fold_pairs.append(current_length // 2)
        current_length = current_length - current_length // 2
    current = tensor.narrow(axis, 0, current_length)
    cursor = current_length
    # Details were packed smooth-first then coarsest fold to finest fold;
    # reconstruction consumes them in that same order.
    for d,pairs in reversed(list(enumerate(fold_pairs))):
        detail = tensor.narrow(axis, cursor, pairs)
        cursor += pairs
        smooth_pairs = current.narrow(axis, 0, pairs)
        tail = current.narrow(axis, pairs, current.shape[axis] - pairs)
        even, odd = _pair(smooth_pairs,detail,axis,length,1<<d,balanced,inverse=True)
        child_shape = list(even.shape)
        child_shape[axis] = pairs * 2
        interleaved = torch.stack((even, odd), dim=axis + 1).reshape(
            child_shape
        )
        current = torch.cat((interleaved, tail), dim=axis)
    return current


def analyze_spatial_axes(blocks: torch.Tensor, axes: range) -> torch.Tensor:
    """Apply unmodulated Haar analysis, retaining real input precision."""
    for axis in axes:
        blocks = _axis_haar_forward(blocks,axis)
    return blocks


def synthesize_spatial_axes(blocks: torch.Tensor, axes: range) -> torch.Tensor:
    for axis in reversed(axes):
        blocks = _axis_haar_inverse(blocks,axis)
    return blocks


def fold_windows(coefficients):
    """Across-window per-bin unitary folds, with a balanced odd tail."""
    return _axis_haar_forward(coefficients,0,balanced=True)


def unfold_windows(coefficients):
    return _axis_haar_inverse(coefficients,0,balanced=True)


def analyze_blocks(
    blocks: torch.Tensor,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor | int,
    temporal_axis_count: int,
    *, centered: bool = True,
) -> torch.Tensor:
    """Apply the declared within-block basis to already selected blocks."""

    import torch
    modulation = _modulation(blocks.shape[0],block_extents,chirp_rates_q16,
                             blocks.dtype,blocks.device,-1)
    temporal_axes = tuple(range(1, temporal_axis_count + 1))
    coefficients = blocks.to(modulation.dtype) * modulation[..., None]
    if temporal_axes:
        coefficients = torch.fft.fftn(coefficients,dim=temporal_axes,norm="ortho")
        if centered:
            coefficients = torch.fft.fftshift(coefficients,dim=temporal_axes)
    return analyze_spatial_axes(
        coefficients,range(temporal_axis_count+1,block_extents.shape[0]+1))


def synthesize_blocks(
    coefficients: torch.Tensor,
    block_extents: torch.Tensor,
    chirp_rates_q16: torch.Tensor | int,
    temporal_axis_count: int,
    *, centered: bool = True,
) -> torch.Tensor:
    """Invert the same selected blocks, before cropping or placing the result."""
    import torch
    coefficients = synthesize_spatial_axes(
        coefficients,range(temporal_axis_count+1,block_extents.shape[0]+1))
    temporal_axes = tuple(range(1, temporal_axis_count + 1))
    blocks = coefficients
    if temporal_axes:
        blocks = torch.fft.ifftn(
            torch.fft.ifftshift(coefficients, dim=temporal_axes) if centered else coefficients,
            dim=temporal_axes,
            norm="ortho",
        )
    modulation = _modulation(blocks.shape[0],block_extents,chirp_rates_q16,
                             blocks.real.dtype,blocks.device,1)
    return (blocks * modulation[..., None]).real


def synthesize_time_at(spectrum, positions, rate_q16):
    """Evaluate one shifted temporal spectrum at real-valued sample indices.

    Use the centered frequency representatives of fftshift, including
    -N/2 for even N. This is the continuous extension inside one block.
    """
    import torch
    n = spectrum.shape[0]
    t = positions.to(device=spectrum.device,dtype=spectrum.real.dtype)
    k = torch.arange(n,dtype=t.dtype,device=t.device)-n//2
    u = (t+0.5)/n-0.5
    cycles = t[:,None]*(k/n)+(rate_q16/CHIRP_RATE_Q16_DENOMINATOR)*u[:,None].square()
    basis = torch.polar(torch.ones_like(cycles),2*math.pi*cycles)/math.sqrt(n)
    return (basis@spectrum.flatten(1)).real.reshape(len(t),*spectrum.shape[1:])
