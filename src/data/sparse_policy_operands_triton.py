"""Device-resident per-document policy operands for one sparse codec NFE."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl


EPSILON_ZTC_MASK_CATEGORY_COUNT = 16


@dataclass(slots=True)
class SparsePolicyOperandArena:
    """Reusable per-document A/B GT-vs-estimator choices."""

    document_capacity: int
    a_estimator_selections: torch.Tensor
    b_estimator_selections: torch.Tensor


def estimator_probability_from_route_nll(
    route_nll: float,
) -> float:
    """Map uniform-to-certain route quality onto GT-to-model sampling.

    Work in cross-entropy space.  Computing perplexity first can overflow for
    an early confidently-wrong field and permanently poison an arithmetic EMA,
    even after the estimator becomes useful.
    """

    uniform_nll = math.log(EPSILON_ZTC_MASK_CATEGORY_COUNT)
    if not math.isfinite(route_nll) or route_nll >= uniform_nll:
        return 0.0
    return min(
        1.0,
        max(
            0.0,
            (
                EPSILON_ZTC_MASK_CATEGORY_COUNT - math.exp(float(route_nll))
            ) / (EPSILON_ZTC_MASK_CATEGORY_COUNT - 1),
        ),
    )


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
    document_count,
    a_probability,
    b_probability,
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


def fill_sparse_policy_operand_arena(
    arena: SparsePolicyOperandArena,
    *,
    document_count: int,
    a_estimator_probability: float,
    b_estimator_probability: float,
    rng_counter: int,
    seed: int,
) -> None:
    """Publish one mixed-document policy without allocating per-step tensors."""

    _fill_policy_operands_kernel[(
        triton.cdiv(arena.document_capacity, 256),
    )](
        arena.a_estimator_selections,
        arena.b_estimator_selections,
        document_count,
        a_estimator_probability,
        b_estimator_probability,
        rng_counter,
        seed,
        DOCUMENT_CAPACITY=arena.document_capacity,
        BLOCK=256,
    )


__all__ = [
    "EPSILON_ZTC_MASK_CATEGORY_COUNT",
    "SparsePolicyOperandArena",
    "allocate_sparse_policy_operand_arena",
    "estimator_probability_from_route_nll",
    "fill_sparse_policy_operand_arena",
]
