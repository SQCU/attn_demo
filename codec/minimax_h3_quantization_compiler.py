"""Exact SwiGLU gauges and packed-candidate evaluation for sparse H3.

The permutations in this module change semantic channel membership in each
row-oriented 16-value HumanSand scale block.  They are construction-time
coordinate maps, not the physical scale-metadata swizzle performed by a
kernel packer after scales have already been chosen.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_sparse_compiler import H3SparseFFNWeights


class H3SwiGLUGauge(NamedTuple):
    """Every exact internal coordinate freedom used by the first compiler."""

    expert_permutation: torch.Tensor
    channel_permutation: torch.Tensor
    up_scale: torch.Tensor


class H3SwiGLUSwizzleStatistics(NamedTuple):
    """Positive channel statistics and their normalized joint coordinates."""

    activation: torch.Tensor
    weight: torch.Tensor
    downstream: torch.Tensor
    transpose: torch.Tensor
    inverse_cell_margin: torch.Tensor
    joint: torch.Tensor


class H3SwiGLUSwizzleCandidates(NamedTuple):
    """Fixed construction-time schedule with no implicit winner selection."""

    statistics: H3SwiGLUSwizzleStatistics
    gauges: tuple[H3SwiGLUGauge, ...]
    objectives: torch.Tensor


class H3PackedGaugeCandidate(NamedTuple):
    """One exact-function master representation and exact packed evaluation."""

    gauge: H3SwiGLUGauge
    weights: H3SparseFFNWeights
    payload: tuple[torch.Tensor, ...]
    objective: torch.Tensor
    forward_error: torch.Tensor
    transpose_error: torch.Tensor
    cell_margin: torch.Tensor


class H3PackedGaugeEvaluation(NamedTuple):
    """All fixed candidates and tensor objectives, with no implicit admission."""

    candidates: tuple[H3PackedGaugeCandidate, ...]
    objectives: torch.Tensor


_HUMANSAND_SCALE_BLOCK_WIDTH = 16


def h3_swiglu_swizzle_statistics(
    weights: H3SparseFFNWeights,
    activation_second_moment: torch.Tensor,
    input_sensitivity: torch.Tensor,
    output_sensitivity: torch.Tensor,
    transpose_second_moment: torch.Tensor,
    cell_margin: torch.Tensor,
) -> H3SwiGLUSwizzleStatistics:
    """Build the joint per-channel coordinates used for block assignment.

    Every returned scalar field is expert-by-channel.  ``activation`` comes
    from observed nonlinear SwiGLU features.  ``weight`` measures the gate and
    up rows in the input metric, while ``downstream`` measures the paired down
    column in the output metric.  ``transpose`` is supplied by the independent
    training-shadow observation, rather than inferred from forward packing.
    Low quantization-cell margin is represented as high severity.
    """

    gate_energy = torch.einsum(
        "ewh,h,ewh->ew",
        weights.gate,
        input_sensitivity,
        weights.gate,
    )
    up_energy = torch.einsum(
        "ewh,h,ewh->ew",
        weights.up,
        input_sensitivity,
        weights.up,
    )
    downstream_energy = torch.einsum(
        "ehw,h,ehw->ew",
        weights.down,
        output_sensitivity,
        weights.down,
    )
    weight_energy = gate_energy + up_energy
    tiny = torch.finfo(weights.gate.dtype).tiny
    positive_fields = torch.stack(
        (
            activation_second_moment.clamp_min(tiny),
            weight_energy.clamp_min(tiny),
            downstream_energy.clamp_min(tiny),
            transpose_second_moment.clamp_min(tiny),
            cell_margin.clamp_min(tiny).reciprocal(),
        ),
        dim=-1,
    )
    log_fields = positive_fields.log()
    centered = log_fields - log_fields.mean(dim=1, keepdim=True)
    scale = centered.square().mean(dim=1, keepdim=True).clamp_min(tiny).sqrt()
    joint = centered / scale
    return H3SwiGLUSwizzleStatistics(
        positive_fields[..., 0],
        positive_fields[..., 1],
        positive_fields[..., 2],
        positive_fields[..., 3],
        positive_fields[..., 4],
        joint,
    )


def construct_semantic_swiglu_swizzle_candidates(
    weights: H3SparseFFNWeights,
    activation_second_moment: torch.Tensor,
    input_sensitivity: torch.Tensor,
    output_sensitivity: torch.Tensor,
    transpose_second_moment: torch.Tensor,
    cell_margin: torch.Tensor,
    local_swap_rounds: int,
) -> H3SwiGLUSwizzleCandidates:
    """Construct deterministic 16-wide semantic block assignments.

    The schedule contains the identity assignment, a joint-statistic sorted
    baseline, and one candidate after every bounded balanced-swap round.  Each
    channel schedule is paired with both identity and statistic-sorted expert
    coordinates so exact packing can expose any expert-layout interaction.
    No candidate is selected for execution here.
    """

    statistics = h3_swiglu_swizzle_statistics(
        weights,
        activation_second_moment,
        input_sensitivity,
        output_sensitivity,
        transpose_second_moment,
        cell_margin,
    )
    joint = statistics.joint
    expert_count, channel_count, _ = joint.shape
    expert_ids = torch.arange(
        expert_count,
        device=weights.gate.device,
        dtype=torch.int64,
    )
    channel_ids = torch.arange(
        channel_count,
        device=weights.gate.device,
        dtype=torch.int64,
    )[None, :].expand(expert_count, -1)
    severity_weights = torch.pow(
        torch.tensor(0.5, device=joint.device, dtype=joint.dtype),
        torch.arange(joint.shape[-1], device=joint.device, dtype=joint.dtype),
    )
    channel_coordinate = joint @ severity_weights
    sorted_channels = torch.argsort(channel_coordinate, dim=1, stable=True)

    raw_expert_coordinate = torch.stack(
        (
            statistics.activation.log().mean(dim=1),
            statistics.weight.log().mean(dim=1),
            statistics.downstream.log().mean(dim=1),
            statistics.transpose.log().mean(dim=1),
            statistics.inverse_cell_margin.log().mean(dim=1),
        ),
        dim=-1,
    ) @ severity_weights
    sorted_experts = torch.argsort(raw_expert_coordinate, stable=True)

    schedule = [
        (channel_ids, _semantic_block_objective(joint, channel_ids)),
        (sorted_channels, _semantic_block_objective(joint, sorted_channels)),
    ]
    current = sorted_channels
    for _ in range(local_swap_rounds):
        current = _balanced_adjacent_block_swap(joint, current)
        schedule.append((current, _semantic_block_objective(joint, current)))

    balanced = sensitivity_balanced_swiglu_gauge(
        weights,
        input_sensitivity,
        output_sensitivity,
    )
    expert_schedules = (expert_ids, sorted_experts)
    gauges = tuple(
        H3SwiGLUGauge(
            expert_schedule,
            channel_schedule.index_select(0, expert_schedule),
            balanced.up_scale,
        )
        for channel_schedule, _ in schedule
        for expert_schedule in expert_schedules
    )
    objectives = torch.stack(
        tuple(
            objective
            for _, objective in schedule
            for _ in expert_schedules
        )
    )
    return H3SwiGLUSwizzleCandidates(statistics, gauges, objectives)


def _semantic_block_statistics(
    joint: torch.Tensor,
    channel_permutation: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Materialize the one semantic 16-wide block relation used by the solver."""

    ordered = joint.gather(
        1,
        channel_permutation[:, :, None].expand(-1, -1, joint.shape[-1]),
    )
    blocks = ordered.reshape(
        ordered.shape[0],
        -1,
        _HUMANSAND_SCALE_BLOCK_WIDTH,
        ordered.shape[-1],
    )
    block_sum = blocks.sum(dim=2)
    block_square_sum = blocks.square().sum(dim=2)
    block_objective = (
        blocks - blocks.mean(dim=2, keepdim=True)
    ).square().mean(dim=2).sum(dim=-1)
    return blocks, block_sum, block_square_sum, block_objective


def _semantic_block_objective(
    joint: torch.Tensor,
    channel_permutation: torch.Tensor,
) -> torch.Tensor:
    """Within-block joint log-dispersion for exact 16-channel ownership."""

    _, _, _, block_objective = _semantic_block_statistics(
        joint,
        channel_permutation,
    )
    return block_objective.sum()


def _balanced_adjacent_block_swap(
    joint: torch.Tensor,
    channel_permutation: torch.Tensor,
) -> torch.Tensor:
    """Apply one best improving channel exchange per expert, keeping 16-wide blocks."""

    blocks, block_sum, block_square_sum, block_objective = (
        _semantic_block_statistics(joint, channel_permutation)
    )
    left_value = blocks[:, :-1, :, None, :]
    right_value = blocks[:, 1:, None, :, :]
    left_sum = block_sum[:, :-1, None, None, :]
    right_sum = block_sum[:, 1:, None, None, :]
    left_square_sum = block_square_sum[:, :-1, None, None, :]
    right_square_sum = block_square_sum[:, 1:, None, None, :]
    exchanged_left_sum = left_sum - left_value + right_value
    exchanged_right_sum = right_sum - right_value + left_value
    exchanged_left_square_sum = (
        left_square_sum - left_value.square() + right_value.square()
    )
    exchanged_right_square_sum = (
        right_square_sum - right_value.square() + left_value.square()
    )
    inverse_width = 1.0 / _HUMANSAND_SCALE_BLOCK_WIDTH
    exchanged_cost = (
        exchanged_left_square_sum
        - inverse_width * exchanged_left_sum.square()
        + exchanged_right_square_sum
        - inverse_width * exchanged_right_sum.square()
    ).sum(dim=-1)
    current_cost = block_objective * _HUMANSAND_SCALE_BLOCK_WIDTH
    delta = exchanged_cost - (
        current_cost[:, :-1] + current_cost[:, 1:]
    )[:, :, None, None]
    flat_delta = delta.flatten(1)
    best_delta, flat_index = flat_delta.min(dim=1)
    exchanges_per_block_pair = _HUMANSAND_SCALE_BLOCK_WIDTH**2
    block_pair = flat_index // exchanges_per_block_pair
    within_pair = flat_index.remainder(exchanges_per_block_pair)
    left_channel = within_pair // _HUMANSAND_SCALE_BLOCK_WIDTH
    right_channel = within_pair.remainder(_HUMANSAND_SCALE_BLOCK_WIDTH)
    left_position = block_pair * _HUMANSAND_SCALE_BLOCK_WIDTH + left_channel
    right_position = (
        (block_pair + 1) * _HUMANSAND_SCALE_BLOCK_WIDTH + right_channel
    )
    old_left = channel_permutation.gather(1, left_position[:, None]).squeeze(1)
    old_right = channel_permutation.gather(1, right_position[:, None]).squeeze(1)
    improves = best_delta < 0
    next_permutation = channel_permutation.clone()
    next_permutation.scatter_(
        1,
        left_position[:, None],
        torch.where(improves, old_right, old_left)[:, None],
    )
    next_permutation.scatter_(
        1,
        right_position[:, None],
        torch.where(improves, old_left, old_right)[:, None],
    )
    return next_permutation


def sensitivity_balanced_swiglu_gauge(
    weights: H3SparseFFNWeights,
    input_sensitivity: torch.Tensor,
    output_sensitivity: torch.Tensor,
) -> H3SwiGLUGauge:
    """Initialize the exact up/down scale gauge in task-weighted coordinates."""

    up_energy = torch.einsum(
        "ewh,h,ewh->ew",
        weights.up,
        input_sensitivity,
        weights.up,
    ).clamp_min(torch.finfo(weights.up.dtype).tiny)
    down_energy = torch.einsum(
        "ehw,h,ehw->ew",
        weights.down,
        output_sensitivity,
        weights.down,
    ).clamp_min(torch.finfo(weights.down.dtype).tiny)
    up_scale = (down_energy / up_energy).pow(0.25)
    expert_ids = torch.arange(
        weights.gate.shape[0],
        device=weights.gate.device,
        dtype=torch.int64,
    )
    channel_ids = torch.arange(
        weights.gate.shape[1],
        device=weights.gate.device,
        dtype=torch.int64,
    )[None, :].expand(weights.gate.shape[0], -1)
    return H3SwiGLUGauge(expert_ids, channel_ids, up_scale)


def apply_exact_swiglu_gauge(
    weights: H3SparseFFNWeights,
    gauge: H3SwiGLUGauge,
) -> H3SparseFFNWeights:
    """Apply expert/channel permutations and the exact positive up/down balance."""

    gate = weights.gate.index_select(0, gauge.expert_permutation)
    up = weights.up.index_select(0, gauge.expert_permutation)
    gate_bias = weights.gate_bias.index_select(0, gauge.expert_permutation)
    up_bias = weights.up_bias.index_select(0, gauge.expert_permutation)
    down = weights.down.index_select(0, gauge.expert_permutation)
    channel_index = gauge.channel_permutation[:, :, None].expand(
        -1,
        -1,
        gate.shape[2],
    )
    gate = gate.gather(1, channel_index)
    up = up.gather(1, channel_index)
    gate_bias = gate_bias.gather(1, gauge.channel_permutation)
    up_bias = up_bias.gather(1, gauge.channel_permutation)
    down_index = gauge.channel_permutation[:, None, :].expand(
        -1,
        down.shape[1],
        -1,
    )
    down = down.gather(2, down_index)
    scale = gauge.up_scale.index_select(0, gauge.expert_permutation).gather(
        1,
        gauge.channel_permutation,
    )
    return H3SparseFFNWeights(
        gate,
        up * scale[:, :, None],
        gate_bias,
        up_bias * scale,
        down / scale[:, None, :],
        weights.atom_order,
        weights.copies_per_atom,
    )


def remap_expert_referents(
    expert_referents: torch.Tensor,
    expert_permutation: torch.Tensor,
) -> torch.Tensor:
    """Carry router/schedule IDs through ``new_expert -> old_expert`` mapping."""

    new_ids = torch.arange(
        expert_permutation.shape[0],
        device=expert_permutation.device,
        dtype=expert_permutation.dtype,
    )
    old_to_new = torch.empty_like(expert_permutation)
    old_to_new.scatter_(0, expert_permutation, new_ids)
    return old_to_new[expert_referents]


def evaluate_exact_packed_gauges(
    weights: H3SparseFFNWeights,
    gauges: tuple[H3SwiGLUGauge, ...],
    packer: torch.nn.Module,
    metric: torch.nn.Module,
) -> H3PackedGaugeEvaluation:
    """Measure every authored gauge without choosing executable configuration."""

    candidates = tuple(
        _evaluate_packed_gauge(weights, gauge, packer, metric)
        for gauge in gauges
    )
    objectives = torch.stack(tuple(candidate.objective for candidate in candidates))
    return H3PackedGaugeEvaluation(candidates, objectives)


def _evaluate_packed_gauge(
    weights: H3SparseFFNWeights,
    gauge: H3SwiGLUGauge,
    packer: torch.nn.Module,
    metric: torch.nn.Module,
) -> H3PackedGaugeCandidate:
    gauged = apply_exact_swiglu_gauge(weights, gauge)
    payload = packer(gauged)
    objective, forward_error, transpose_error, cell_margin = metric(
        gauged,
        payload,
    )
    return H3PackedGaugeCandidate(
        gauge,
        gauged,
        payload,
        objective,
        forward_error,
        transpose_error,
        cell_margin,
    )


__all__ = [
    "H3PackedGaugeCandidate",
    "H3PackedGaugeEvaluation",
    "H3SwiGLUGauge",
    "H3SwiGLUSwizzleCandidates",
    "H3SwiGLUSwizzleStatistics",
    "apply_exact_swiglu_gauge",
    "construct_semantic_swiglu_swizzle_candidates",
    "evaluate_exact_packed_gauges",
    "h3_swiglu_swizzle_statistics",
    "remap_expert_referents",
    "sensitivity_balanced_swiglu_gauge",
]
