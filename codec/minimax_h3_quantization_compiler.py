"""Exact SwiGLU gauges and packed-candidate selection for sparse H3."""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_sparse_compiler import H3SparseFFNWeights


class H3SwiGLUGauge(NamedTuple):
    """Every exact internal coordinate freedom used by the first compiler."""

    expert_permutation: torch.Tensor
    channel_permutation: torch.Tensor
    up_scale: torch.Tensor


class H3PackedGaugeCandidate(NamedTuple):
    """One exact-function master representation and exact packed evaluation."""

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
    "apply_exact_swiglu_gauge",
    "evaluate_exact_packed_gauges",
    "sensitivity_balanced_swiglu_gauge",
]
