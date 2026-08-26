"""Shared integer scheduling operations for source-owned sample programs."""

from __future__ import annotations

import torch


def exclusive_prefix_offsets(counts: torch.Tensor) -> torch.Tensor:
    """Lower one counted ragged relation to its exclusive prefix offsets."""

    offsets = torch.empty(
        counts.shape[0] + 1,
        dtype=counts.dtype,
        device=counts.device,
    )
    offsets[0] = 0
    torch.cumsum(counts, dim=0, out=offsets[1:])
    return offsets


def _signed64(value: int) -> int:
    return value if value < (1 << 63) else value - (1 << 64)


def _logical_right_shift(values: torch.Tensor, bits: int) -> torch.Tensor:
    return torch.bitwise_and(values >> bits, (1 << (64 - bits)) - 1)


def mix_uint64(values: torch.Tensor) -> torch.Tensor:
    """Mix signed int64 storage as unsigned 64-bit source identities."""

    values = values + _signed64(0x9E3779B97F4A7C15)
    values = (values ^ _logical_right_shift(values, 30)) * _signed64(
        0xBF58476D1CE4E5B9
    )
    values = (values ^ _logical_right_shift(values, 27)) * _signed64(
        0x94D049BB133111EB
    )
    return values ^ _logical_right_shift(values, 31)


def unsigned_remainder(
    values: torch.Tensor,
    moduli: torch.Tensor,
) -> torch.Tensor:
    """Return uint64 bit-pattern remainders using signed int64 tensors."""

    signed = torch.remainder(values, moduli)
    two_to_63 = torch.remainder(
        torch.remainder((1 << 63) - 1, moduli) + 1,
        moduli,
    )
    two_to_64 = torch.remainder(two_to_63 * 2, moduli)
    return torch.where(
        values >= 0,
        signed,
        torch.remainder(signed + two_to_64, moduli),
    )


__all__ = [
    "exclusive_prefix_offsets",
    "mix_uint64",
    "unsigned_remainder",
]
