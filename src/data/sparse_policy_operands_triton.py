"""Device-resident sparsity operands for the ordinary codec NFE."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl


EPSILON_ZTC_MASK_CATEGORY_COUNT = 16


class SparsityOperands(NamedTuple):
    """Compact mask-mod inputs; never a materialized logical-domain mask."""

    a_estimator_selections: torch.Tensor
    b_estimator_selections: torch.Tensor
    a_rvq_sampling_temperatures: torch.Tensor
    b_rvq_sampling_temperatures: torch.Tensor
    a_rvq_active_stage_counts: torch.Tensor
    b_rvq_active_stage_counts: torch.Tensor
    a_rvq_rng_state: torch.Tensor
    b_rvq_rng_state: torch.Tensor


@dataclass(slots=True)
class SparsePolicyOperandArena:
    """Reusable storage for one :class:`SparsityOperands` value."""

    document_capacity: int
    operands: SparsityOperands


def estimator_probability_from_route_nll(
    route_nll: float,
    *,
    category_count: int = 2,
) -> float:
    """Map uniform-to-certain route quality onto GT-to-model sampling.

    Work in cross-entropy space.  Computing perplexity first can overflow for
    an early confidently-wrong field and permanently poison an arithmetic EMA,
    even after the estimator becomes useful.
    """

    uniform_nll = math.log(category_count)
    if not math.isfinite(route_nll) or route_nll >= uniform_nll:
        return 0.0
    return min(
        1.0,
        max(
            0.0,
            (
                category_count - math.exp(float(route_nll))
            ) / (category_count - 1),
        ),
    )


def allocate_sparse_policy_operand_arena(
    reference: torch.Tensor,
    *,
    document_capacity: int,
) -> SparsePolicyOperandArena:
    """Allocate policy tensors once at the outer physical-batch boundary."""

    device = reference.device
    operands = SparsityOperands(
        a_estimator_selections=torch.empty(
            document_capacity, dtype=torch.bool, device=device
        ),
        b_estimator_selections=torch.empty(
            document_capacity, dtype=torch.bool, device=device
        ),
        a_rvq_sampling_temperatures=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
        b_rvq_sampling_temperatures=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
        a_rvq_active_stage_counts=torch.empty(
            document_capacity, dtype=torch.int32, device=device
        ),
        b_rvq_active_stage_counts=torch.empty(
            document_capacity, dtype=torch.int32, device=device
        ),
        a_rvq_rng_state=torch.empty(2, dtype=torch.int64, device=device),
        b_rvq_rng_state=torch.empty(2, dtype=torch.int64, device=device),
    )
    return SparsePolicyOperandArena(
        document_capacity=document_capacity,
        operands=operands,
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
    a_temperatures,
    b_temperatures,
    a_active_stage_counts,
    b_active_stage_counts,
    a_rng_state,
    b_rng_state,
    document_count,
    a_probability,
    b_probability,
    rvq_temperature,
    prefix_dropout_probability,
    minimum_prefix_tokens,
    maximum_prefix_tokens,
    counter,
    seed,
    DOCUMENT_CAPACITY,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_capacity = document < DOCUMENT_CAPACITY
    live = document < document_count
    address = document.to(tl.uint64)
    step = (document * 0 + counter).to(tl.uint64)
    run_seed = (document * 0 + seed).to(tl.uint64)
    base = address ^ (step * tl.full(
        address.shape, 0x9E3779B97F4A7C15, tl.uint64
    )) ^ run_seed
    a_draw = _mix_u64(
        base ^ tl.full(base.shape, 0x243F6A8885A308D3, tl.uint64)
    )
    b_draw = _mix_u64(
        base ^ tl.full(base.shape, 0x13198A2E03707344, tl.uint64)
    )
    a_prefix_draw = _mix_u64(
        base ^ tl.full(base.shape, 0xA4093822299F31D0, tl.uint64)
    )
    b_prefix_draw = _mix_u64(
        base ^ tl.full(base.shape, 0x082EFA98EC4E6C89, tl.uint64)
    )
    a_count_draw = _mix_u64(
        base ^ tl.full(base.shape, 0x452821E638D01377, tl.uint64)
    )
    b_count_draw = _mix_u64(
        base ^ tl.full(base.shape, 0xBE5466CF34E90C6C, tl.uint64)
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
    prefix_span = tl.maximum(
        maximum_prefix_tokens - minimum_prefix_tokens + 1, 1
    ).to(tl.int64)
    a_sampled_count = minimum_prefix_tokens + (
        (a_count_draw >> 32).to(tl.int64) % prefix_span
    ).to(tl.int32)
    b_sampled_count = minimum_prefix_tokens + (
        (b_count_draw >> 32).to(tl.int64) % prefix_span
    ).to(tl.int32)
    a_drop = _uniform_u24(a_prefix_draw) < prefix_dropout_probability
    b_drop = _uniform_u24(b_prefix_draw) < prefix_dropout_probability
    tl.store(
        a_active_stage_counts + document,
        tl.where(live, tl.where(a_drop, a_sampled_count, maximum_prefix_tokens), 0),
        mask=in_capacity,
    )
    tl.store(
        b_active_stage_counts + document,
        tl.where(live, tl.where(b_drop, b_sampled_count, maximum_prefix_tokens), 0),
        mask=in_capacity,
    )
    tl.store(
        a_temperatures + document,
        tl.where(live, rvq_temperature, 0.0),
        mask=in_capacity,
    )
    tl.store(
        b_temperatures + document,
        tl.where(live, rvq_temperature, 0.0),
        mask=in_capacity,
    )
    tl.store(a_rng_state, counter, mask=document == 0)
    tl.store(
        a_rng_state + 1,
        seed ^ 0x243F6A88,
        mask=document == 0,
    )
    tl.store(b_rng_state, counter, mask=document == 0)
    tl.store(
        b_rng_state + 1,
        seed ^ 0x13198A2E,
        mask=document == 0,
    )


def fill_sparse_policy_operand_arena(
    arena: SparsePolicyOperandArena,
    *,
    document_count: int,
    a_estimator_probability: float,
    b_estimator_probability: float,
    rvq_sampling_temperature: float,
    rvq_prefix_dropout_probability: float,
    minimum_rvq_prefix_tokens: int,
    maximum_rvq_prefix_tokens: int,
    rng_counter: int,
    seed: int,
) -> None:
    """Publish one mixed-document policy without allocating per-step tensors."""

    _fill_policy_operands_kernel[(
        triton.cdiv(arena.document_capacity, 256),
    )](
        arena.operands.a_estimator_selections,
        arena.operands.b_estimator_selections,
        arena.operands.a_rvq_sampling_temperatures,
        arena.operands.b_rvq_sampling_temperatures,
        arena.operands.a_rvq_active_stage_counts,
        arena.operands.b_rvq_active_stage_counts,
        arena.operands.a_rvq_rng_state,
        arena.operands.b_rvq_rng_state,
        document_count,
        a_estimator_probability,
        b_estimator_probability,
        rvq_sampling_temperature,
        rvq_prefix_dropout_probability,
        minimum_rvq_prefix_tokens,
        maximum_rvq_prefix_tokens,
        rng_counter,
        seed,
        DOCUMENT_CAPACITY=arena.document_capacity,
        BLOCK=256,
    )


__all__ = [
    "EPSILON_ZTC_MASK_CATEGORY_COUNT",
    "SparsityOperands",
    "SparsePolicyOperandArena",
    "allocate_sparse_policy_operand_arena",
    "estimator_probability_from_route_nll",
    "fill_sparse_policy_operand_arena",
]
