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


def mixed_stream_seed(
    source_identity: int,
    sampling_seed: int,
    stream_ordinal: int,
) -> int:
    """Derive one reproducible pseudorandom stream without additive aliases."""

    operands = torch.tensor(
        (source_identity, sampling_seed, stream_ordinal),
        dtype=torch.int64,
    )
    mixed = mix_uint64(
        mix_uint64(
            mix_uint64(
                operands[0:1] ^ _signed64(0x243F6A8885A308D3)
            )
            ^ (operands[1:2] ^ _signed64(0x13198A2E03707344))
        )
        ^ (operands[2:3] ^ _signed64(0xA4093822299F31D0))
    )
    return int(torch.remainder(mixed[0], torch.iinfo(torch.int64).max))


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


def packed_owner_ids(owner_offsets: torch.Tensor) -> torch.Tensor:
    """Row-aligned owner ids from one arbitrary exclusive-offset relation."""

    counts = owner_offsets.diff()
    return torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=owner_offsets.device,
        ),
        counts,
    )


def packed_owner_local_positions(owner_offsets: torch.Tensor) -> torch.Tensor:
    """Row-aligned owner-local ordinals from one offset relation."""

    owners = packed_owner_ids(owner_offsets)
    return torch.arange(
        int(owner_offsets[-1]),
        dtype=torch.int64,
        device=owner_offsets.device,
    ) - owner_offsets.index_select(0, owners)


def integer_range(values):
    """Parse one declared inclusive [minimum, maximum] integer range."""

    match values:
        case [int() as minimum, int() as maximum]:
            return minimum, maximum
        case unsupported:
            raise TypeError(f"expected an integer range, got {unsupported!r}")


def float_range(values):
    """Parse one declared inclusive [minimum, maximum] float range."""

    match values:
        case [
            (float() | int()) as minimum,
            (float() | int()) as maximum,
        ]:
            return float(minimum), float(maximum)
        case unsupported:
            raise TypeError(f"expected a float range, got {unsupported!r}")


__all__ = [
    "exclusive_prefix_offsets",
    "float_range",
    "integer_range",
    "mix_uint64",
    "mixed_stream_seed",
    "packed_owner_ids",
    "packed_owner_local_positions",
    "unsigned_remainder",
]
