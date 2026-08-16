"""Device-resident sparsity operands staged with each coefficient batch."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from quack.sparse_policy_operands import (
    sparse_policy_operand_publication_out,
)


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
    active_scale_count: torch.Tensor
    minimum_threshold_scale: torch.Tensor
    budget_minimum_scale: torch.Tensor


class SparsePolicyOperandArena(NamedTuple):
    """One double-buffer slot for staged controls and derived operands."""

    document_capacity: int
    operands: SparsityOperands
    host_float_controls: torch.Tensor
    host_integer_controls: torch.Tensor
    device_float_controls: torch.Tensor
    device_integer_controls: torch.Tensor


def estimator_probability_from_route_nll(
    route_nll: float,
    *,
    category_count: int = 2,
) -> float:
    """Map uniform-to-certain route quality onto GT-to-model sampling."""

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
    """Allocate one coefficient-source-owned policy transaction slot."""

    device = reference.device
    operands = SparsityOperands(
        a_estimator_selections=torch.empty(
            document_capacity, dtype=torch.uint8, device=device
        ),
        b_estimator_selections=torch.empty(
            document_capacity, dtype=torch.uint8, device=device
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
        active_scale_count=torch.empty(1, dtype=torch.int64, device=device),
        minimum_threshold_scale=torch.empty(
            1, dtype=torch.int64, device=device
        ),
        budget_minimum_scale=torch.empty(
            1, dtype=torch.int64, device=device
        ),
    )
    return SparsePolicyOperandArena(
        document_capacity=document_capacity,
        operands=operands,
        host_float_controls=torch.empty(
            4, dtype=torch.float32, device="cpu", pin_memory=True
        ),
        host_integer_controls=torch.empty(
            8, dtype=torch.int64, device="cpu", pin_memory=True
        ),
        device_float_controls=torch.empty(
            4, dtype=torch.float32, device=device
        ),
        device_integer_controls=torch.empty(
            8, dtype=torch.int64, device=device
        ),
    )


def stage_sparse_policy_operand_arena(
    arena: SparsePolicyOperandArena,
    *,
    document_count: int,
    a_estimator_probability: float,
    b_estimator_probability: float,
    rvq_sampling_temperature: float,
    rvq_prefix_dropout_probability: float,
    minimum_rvq_prefix_tokens: int,
    maximum_rvq_prefix_tokens: int,
    active_scale_count: int,
    minimum_threshold_scale: int,
    budget_minimum_scale: int,
    rng_counter: int,
    seed: int,
) -> None:
    """Stage compact controls and publish all per-document operands in CuTe."""

    arena.host_float_controls[0] = a_estimator_probability
    arena.host_float_controls[1] = b_estimator_probability
    arena.host_float_controls[2] = rvq_sampling_temperature
    arena.host_float_controls[3] = rvq_prefix_dropout_probability
    arena.host_integer_controls[0] = document_count
    arena.host_integer_controls[1] = minimum_rvq_prefix_tokens
    arena.host_integer_controls[2] = maximum_rvq_prefix_tokens
    arena.host_integer_controls[3] = rng_counter
    arena.host_integer_controls[4] = seed
    arena.host_integer_controls[5] = active_scale_count
    arena.host_integer_controls[6] = minimum_threshold_scale
    arena.host_integer_controls[7] = budget_minimum_scale
    arena.device_float_controls.copy_(
        arena.host_float_controls, non_blocking=True
    )
    arena.device_integer_controls.copy_(
        arena.host_integer_controls, non_blocking=True
    )
    sparse_policy_operand_publication_out(
        arena.device_float_controls,
        arena.device_integer_controls,
        arena.operands.a_estimator_selections,
        arena.operands.b_estimator_selections,
        arena.operands.a_rvq_sampling_temperatures,
        arena.operands.b_rvq_sampling_temperatures,
        arena.operands.a_rvq_active_stage_counts,
        arena.operands.b_rvq_active_stage_counts,
        arena.operands.a_rvq_rng_state,
        arena.operands.b_rvq_rng_state,
        arena.operands.active_scale_count,
        arena.operands.minimum_threshold_scale,
        arena.operands.budget_minimum_scale,
    )


__all__ = [
    "EPSILON_ZTC_MASK_CATEGORY_COUNT",
    "SparsityOperands",
    "SparsePolicyOperandArena",
    "allocate_sparse_policy_operand_arena",
    "estimator_probability_from_route_nll",
    "stage_sparse_policy_operand_arena",
]
