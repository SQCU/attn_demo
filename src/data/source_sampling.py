"""Shared scheduling and coordinate-random operations for sampled sources."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from codec.literal_numeric import literal_integer, literal_real


def exclusive_prefix_offsets(counts: torch.Tensor) -> torch.Tensor:
    """Lower one counted ragged relation to its exclusive prefix offsets."""

    offsets = torch.empty(
        counts.shape[0] + 1,
        dtype=counts.dtype,
        device=counts.device,
    )
    offsets[:1].zero_()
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


@triton.jit
def mix_uint64_tl(values):
    additive = tl.full(
        values.shape, -7046029254386353131, tl.int64
    ).to(tl.uint64)
    multiplier_a = tl.full(
        values.shape, -4658895280553007687, tl.int64
    ).to(tl.uint64)
    multiplier_b = tl.full(
        values.shape, -7723592293110705685, tl.int64
    ).to(tl.uint64)
    values += additive
    values = (values ^ (values >> 30)) * multiplier_a
    values = (values ^ (values >> 27)) * multiplier_b
    return values ^ (values >> 31)



@triton.jit
def right_closed_counter_uniforms_tl(source_identity, sampling_seed, stream_ordinal, counters):
    mixed = mix_uint64_tl(mix_uint64_tl(counters.to(tl.uint64) ^ source_identity.to(tl.uint64)) ^ sampling_seed.to(tl.uint64) ^ stream_ordinal.to(tl.uint64))
    return ((mixed & ((1 << 53) - 1)).to(tl.float64) + 1.0) * (2.0 ** -53)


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


def _counter_mixed_uint64(
    source_identity: int | torch.Tensor,
    sampling_seed: int | torch.Tensor,
    stream_ordinal: int,
    counters: torch.Tensor,
) -> torch.Tensor:
    identity = torch.as_tensor(
        source_identity,
        dtype=counters.dtype,
        device=counters.device,
    )
    seed = torch.as_tensor(
        sampling_seed,
        dtype=counters.dtype,
        device=counters.device,
    )
    stream = counters.new_tensor(stream_ordinal)
    return mix_uint64(mix_uint64(counters ^ identity) ^ seed ^ stream)


def _uint64_unit_uniforms(
    mixed: torch.Tensor,
    mantissa_offset: float,
) -> torch.Tensor:
    """Own the sole uint64-bit-pattern to float64 unit-uniform lowering."""

    mantissa_bits = 53
    mantissa = torch.bitwise_and(
        mixed,
        mixed.new_tensor((1 << mantissa_bits) - 1),
    )
    return (
        mantissa.to(torch.float64) + mantissa_offset
    ) * (2.0 ** -mantissa_bits)


def counter_uniforms(
    source_identity: int | torch.Tensor,
    sampling_seed: int | torch.Tensor,
    stream_ordinal: int,
    counters: torch.Tensor,
) -> torch.Tensor:
    """Return counter-keyed U(0,1) values without sequential RNG state.

    The counter is already the complete coordinate identity. Scalar or aligned
    packed identity and seed operands select the same source-neutral mixing
    law. Its midpoint convention is unchanged; coefficient replay uses the
    separately named right-closed convention below.
    """

    return _uint64_unit_uniforms(
        _counter_mixed_uint64(
            source_identity,
            sampling_seed,
            stream_ordinal,
            counters,
        ),
        0.5,
    )


def right_closed_counter_uniforms(
    source_identity: int | torch.Tensor,
    sampling_seed: int | torch.Tensor,
    stream_ordinal: int,
    counters: torch.Tensor,
) -> torch.Tensor:
    """Return counter-keyed U(0,1] values with the historical replay law."""

    return _uint64_unit_uniforms(
        _counter_mixed_uint64(
            source_identity,
            sampling_seed,
            stream_ordinal,
            counters,
        ),
        1.0,
    )


def coordinate_uniforms(
    source_identity: int | torch.Tensor,
    sampling_seed: int | torch.Tensor,
    stream_ordinal: int,
    coordinates: torch.Tensor,
) -> torch.Tensor:
    """Return one float32 U(0,1) value per explicit coordinate row.

    Coordinate rank is an operand, not a source case. Scalar or row-aligned
    packed identities and seeds use the same fold, so the same coordinate row
    and immutable stream identity produce the same value independently of
    request order or batching.
    """

    identity = torch.as_tensor(
        source_identity,
        dtype=coordinates.dtype,
        device=coordinates.device,
    )
    seed = torch.as_tensor(
        sampling_seed,
        dtype=coordinates.dtype,
        device=coordinates.device,
    )
    stream = coordinates.new_tensor(stream_ordinal)
    key = torch.remainder(
        mix_uint64(
            mix_uint64(
                mix_uint64(identity ^ _signed64(0x243F6A8885A308D3))
                ^ (seed ^ _signed64(0x13198A2E03707344))
            )
            ^ (stream ^ _signed64(0xA4093822299F31D0))
        ),
        torch.iinfo(torch.int64).max,
    ) + coordinates.new_zeros(coordinates.shape[0])
    for axis in range(coordinates.shape[1]):
        key = mix_uint64(
            key
            ^ (
                coordinates[:, axis]
                + (axis + 1) * 0x1E35A7BD
            )
        )
    mantissa = torch.bitwise_and(
        mix_uint64(key),
        (1 << 53) - 1,
    ).to(torch.float64)
    return ((mantissa + 0.5) / float(1 << 53)).to(torch.float32)


def box_muller_normal(
    radius_uniforms: torch.Tensor,
    angle_uniforms: torch.Tensor,
) -> torch.Tensor:
    """Map two aligned open-interval uniforms to one standard normal."""

    return torch.sqrt(-2.0 * torch.log(radius_uniforms)) * torch.cos(
        2.0 * math.pi * angle_uniforms
    )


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


def packed_owner_local_positions(
    owner_offsets: torch.Tensor,
    owners: torch.Tensor,
) -> torch.Tensor:
    """Owner-local ordinals aligned with an existing device row relation."""

    return torch.arange(
        owners.shape[0],
        dtype=torch.int64,
        device=owner_offsets.device,
    ) - owner_offsets.index_select(0, owners)


def aligned_ragged_cartesian_product_positions(
    left_offsets: torch.Tensor,
    right_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair two packed relations independently inside each shared owner."""

    left_counts = left_offsets.diff()
    right_counts = right_offsets.diff()
    pair_counts = left_counts * right_counts
    pair_offsets = exclusive_prefix_offsets(pair_counts)
    owners = packed_owner_ids(pair_offsets)
    local_positions = packed_owner_local_positions(pair_offsets, owners)
    owner_right_counts = right_counts.index_select(0, owners)
    return (
        left_offsets.index_select(0, owners)
        + torch.div(
            local_positions,
            owner_right_counts,
            rounding_mode="floor",
        ),
        right_offsets.index_select(0, owners)
        + local_positions.remainder(owner_right_counts),
    )


def integer_range(values: object) -> tuple[int, int]:
    """Parse one declared inclusive [minimum, maximum] integer range."""

    match values:
        case [minimum, maximum]:
            return (
                literal_integer(minimum, "integer range minimum"),
                literal_integer(maximum, "integer range maximum"),
            )
        case unsupported:
            raise TypeError(f"expected an integer range, got {unsupported!r}")


def float_range(values: object) -> tuple[float, float]:
    """Parse one declared inclusive [minimum, maximum] float range."""

    match values:
        case [minimum, maximum]:
            return (
                literal_real(minimum, "real range minimum"),
                literal_real(maximum, "real range maximum"),
            )
        case unsupported:
            raise TypeError(f"expected a float range, got {unsupported!r}")


__all__ = [
    "aligned_ragged_cartesian_product_positions",
    "box_muller_normal",
    "coordinate_uniforms",
    "counter_uniforms",
    "exclusive_prefix_offsets",
    "float_range",
    "integer_range",
    "mix_uint64",
    "mix_uint64_tl",
    "mixed_stream_seed",
    "packed_owner_ids",
    "packed_owner_local_positions",
    "right_closed_counter_uniforms",
    "right_closed_counter_uniforms_tl",
    "unsigned_remainder",
]
