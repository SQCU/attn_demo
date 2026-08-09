"""Device-resident per-document policy operands for one sparse codec NFE."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(slots=True)
class SparsePolicyOperandArena:
    """Reusable A/B policy choices and stochastic route controls."""

    document_capacity: int
    a_estimator_selections: torch.Tensor
    b_estimator_selections: torch.Tensor
    a_rng_keys: torch.Tensor
    b_rng_keys: torch.Tensor
    route_sampling_temperatures: torch.Tensor
    rng_counter: torch.Tensor


def allocate_sparse_policy_operand_arena(
    reference: torch.Tensor,
    *,
    document_capacity: int,
) -> SparsePolicyOperandArena:
    """Allocate policy tensors once at the outer physical-batch boundary."""

    device = reference.device
    return SparsePolicyOperandArena(
        document_capacity=document_capacity,
        a_estimator_selections=torch.empty(
            document_capacity, dtype=torch.bool, device=device
        ),
        b_estimator_selections=torch.empty(
            document_capacity, dtype=torch.bool, device=device
        ),
        a_rng_keys=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        b_rng_keys=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        route_sampling_temperatures=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
        rng_counter=torch.empty((), dtype=torch.int64, device=device),
    )


@triton.jit
def _mix_u64(value):
    value ^= value >> 30
    value *= tl.full(value.shape, 0xBF58476D1CE4E5B9, tl.uint64)
    value ^= value >> 27
    value *= tl.full(value.shape, 0x94D049BB133111EB, tl.uint64)
    value ^= value >> 31
    return value


@triton.jit
def _uniform_u24(value):
    return ((value >> 40) & 0xFFFFFF).to(tl.float32) * (
        1.0 / 16777216.0
    )


@triton.jit
def _fill_policy_operands_kernel(
    a_selections,
    b_selections,
    a_keys,
    b_keys,
    temperatures,
    counter_output,
    document_count,
    a_probability,
    b_probability,
    temperature,
    counter,
    seed,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_capacity = document < DOCUMENT_CAPACITY
    live = document < document_count
    address = document.to(tl.uint64)
    step = counter.to(tl.uint64)
    run_seed = seed.to(tl.uint64)
    base = address ^ (step * tl.full(
        address.shape, 0x9E3779B97F4A7C15, tl.uint64
    )) ^ run_seed
    a_draw = _mix_u64(
        base ^ tl.full(base.shape, 0x243F6A8885A308D3, tl.uint64)
    )
    b_draw = _mix_u64(
        base ^ tl.full(base.shape, 0x13198A2E03707344, tl.uint64)
    )
    a_key = _mix_u64(
        base ^ tl.full(base.shape, 0xA4093822299F31D0, tl.uint64)
    )
    b_key = _mix_u64(
        base ^ tl.full(base.shape, 0x082EFA98EC4E6C89, tl.uint64)
    )
    tl.store(
        a_selections + document,
        live & (_uniform_u24(a_draw) < a_probability),
        mask=in_capacity,
    )
    tl.store(
        b_selections + document,
        live & (_uniform_u24(b_draw) < b_probability),
        mask=in_capacity,
    )
    tl.store(a_keys + document, a_key.to(tl.int64), mask=live)
    tl.store(b_keys + document, b_key.to(tl.int64), mask=live)
    tl.store(temperatures + document, temperature, mask=live)
    tl.store(counter_output, counter, mask=document == 0)


def fill_sparse_policy_operand_arena(
    arena: SparsePolicyOperandArena,
    *,
    document_count: int,
    a_estimator_probability: float,
    b_estimator_probability: float,
    route_sampling_temperature: float,
    rng_counter: int,
    seed: int,
) -> None:
    """Publish one mixed-document policy without allocating per-step tensors."""

    _fill_policy_operands_kernel[(
        triton.cdiv(arena.document_capacity, 256),
    )](
        arena.a_estimator_selections,
        arena.b_estimator_selections,
        arena.a_rng_keys,
        arena.b_rng_keys,
        arena.route_sampling_temperatures,
        arena.rng_counter,
        document_count,
        a_estimator_probability,
        b_estimator_probability,
        route_sampling_temperature,
        rng_counter,
        seed,
        DOCUMENT_CAPACITY=arena.document_capacity,
        BLOCK=256,
    )


__all__ = [
    "SparsePolicyOperandArena",
    "allocate_sparse_policy_operand_arena",
    "fill_sparse_policy_operand_arena",
]
