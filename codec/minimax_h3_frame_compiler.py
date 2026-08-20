"""Exact residual-frame and value/output gauges for MiniMax-H3.

The residual-frame compiler distinguishes two legal constructions.  A general
Parseval isometry is deployably exact after each learned RMSNorm gain is folded
into its consumers and the expanded RMSNorm is non-affine.  Pullback followed
by pushforward normalization is retained only as a construction-time
diagnostic; it would add dense work not charged by the deployment cost model.
A coordinate injection is additionally compatible with ordinary learned
RMSNorm after the frame is scaled by ``sqrt(expanded_width / hidden_width)``.
The latter permits zero-capable, tile-aligned widening without changing the
represented full-precision function.  H3's bulk widths (5,376 residual,
14,336 FFN, and 128 per head) are already 128-aligned, so any widening here is
a numerical-frame intervention rather than padding.

Attention exposes an independent exact gauge after its probabilities: value
coordinates may be permuted and positively balanced within each head when the
inverse transform is folded into the corresponding output columns.  This
module deliberately does not expose Q/K rotations.  H3's per-head Q/K
normalization and RoPE constrain those coordinates, so an arbitrary Q/K
rotation is not an exact gauge.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from codec.minimax_h3_attention_compiler import H3AttentionProjectionRefit


class H3ResidualFrameSchedule(NamedTuple):
    """Construction-authored physical slots for one tile-aligned frame."""

    tile_width: int
    extra_tiles: int
    active_slots: torch.Tensor


class H3ResidualFrame(NamedTuple):
    """A scaled Parseval synthesis and its exact left inverse.

    ``isometry`` has shape ``[expanded, hidden]`` with orthonormal columns.
    ``synthesis`` is ``sqrt(expanded / hidden) * isometry`` and ``analysis``
    is its Moore-Penrose left inverse.  Thus ``analysis @ synthesis == I``.
    """

    isometry: torch.Tensor
    synthesis: torch.Tensor
    analysis: torch.Tensor


class H3FramedAffine(NamedTuple):
    """One affine projection expressed in expanded residual coordinates."""

    weight: torch.Tensor
    bias: torch.Tensor


class H3ResidualFrameRole(NamedTuple):
    """Multiplicity and residual incidence of one dense projection role."""

    output_width: int
    input_width: int
    output_is_residual: bool
    input_is_residual: bool
    count: int


class H3ResidualFrameCost(NamedTuple):
    """Dense deployable cost of a frame, including authored pack replicas."""

    base_parameters: int
    framed_parameters: int
    parameter_ratio: float
    base_active_bytes: float
    framed_active_bytes: float
    active_byte_ratio: float


class H3ValueOutputGauge(NamedTuple):
    """Independent value-coordinate permutation and positive scale per head."""

    channel_permutation: torch.Tensor
    value_scale: torch.Tensor


class H3PackedValueOutputCandidate(NamedTuple):
    """One exact V/O master chart and its packed numerical objectives."""

    refit: H3AttentionProjectionRefit
    gauge: H3ValueOutputGauge
    payload: tuple[torch.Tensor, ...]
    objective: torch.Tensor
    forward_error: torch.Tensor
    transpose_error: torch.Tensor
    cell_margin: torch.Tensor


class H3PackedValueOutputEvaluation(NamedTuple):
    """Every authored V/O candidate; this product does not select a winner."""

    candidates: tuple[H3PackedValueOutputCandidate, ...]
    objectives: torch.Tensor


class H3PackedResidualFrameCandidate(NamedTuple):
    """One exact frame and all invariance, packing, and deployment metrics."""

    frame: H3ResidualFrame
    cost: H3ResidualFrameCost
    payload: tuple[torch.Tensor, ...]
    objective: torch.Tensor
    invariance_error: torch.Tensor
    forward_error: torch.Tensor
    transpose_error: torch.Tensor
    cell_margin: torch.Tensor


class H3PackedResidualFrameEvaluation(NamedTuple):
    """All authored residual-frame candidates without runtime admission."""

    candidates: tuple[H3PackedResidualFrameCandidate, ...]
    objectives: torch.Tensor


def identity_h3_residual_frame_schedule(
    hidden_width: int,
    tile_width: int,
    device: torch.device,
) -> H3ResidualFrameSchedule:
    """Author the embedded-original candidate with no additional tiles."""

    return H3ResidualFrameSchedule(
        tile_width,
        0,
        torch.arange(hidden_width, device=device, dtype=torch.int64),
    )


def compile_tile_aligned_zero_residual_frame(
    hidden_width: int,
    schedule: H3ResidualFrameSchedule,
    dtype: torch.dtype,
) -> H3ResidualFrame:
    """Compile a zero-capable coordinate injection into authored physical slots.

    If ``d`` is the hidden width and ``D`` is the expanded width, the synthesis
    is ``A = sqrt(D / d) E`` for the coordinate isometry ``E``.  Its analysis
    is ``B = sqrt(d / D) E.T``.  Consequently ``B A = I`` and the RMS of
    ``A x`` over ``D`` coordinates equals the RMS of ``x`` over ``d``.
    """

    base_tiles = (hidden_width + schedule.tile_width - 1) // schedule.tile_width
    expanded_width = (base_tiles + schedule.extra_tiles) * schedule.tile_width
    isometry = torch.nn.functional.one_hot(
        schedule.active_slots,
        num_classes=expanded_width,
    ).transpose(0, 1).to(dtype=dtype)
    scale = math.sqrt(expanded_width / hidden_width)
    synthesis = isometry * scale
    analysis = isometry.transpose(0, 1) / scale
    return H3ResidualFrame(isometry, synthesis, analysis)


def compile_parseval_residual_frame(isometry: torch.Tensor) -> H3ResidualFrame:
    """Compile a caller-authored Parseval frame for frame-aware normalization."""

    expanded_width, hidden_width = isometry.shape
    scale = math.sqrt(expanded_width / hidden_width)
    synthesis = isometry * scale
    analysis = isometry.transpose(0, 1) / scale
    return H3ResidualFrame(isometry, synthesis, analysis)


def apply_h3_residual_coordinates(
    hidden: torch.Tensor,
    transform: torch.Tensor,
) -> torch.Tensor:
    """Apply one row-major synthesis or analysis coordinate map."""

    return torch.nn.functional.linear(hidden, transform)


def h3_frame_rms_norm(
    hidden: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    frame: H3ResidualFrame,
) -> torch.Tensor:
    """Diagnose exact pullback/base-RMSNorm/pushforward normalization.

    This is not the deployed dense-frame norm: deployment folds the learned
    gain into each consumer and uses ordinary non-affine RMSNorm directly in
    frame coordinates.  This diagnostic intentionally remains outside
    ``summarize_h3_residual_frame_cost``.
    """

    base = apply_h3_residual_coordinates(hidden, frame.analysis)
    denominator = base.float().square().mean(dim=-1, keepdim=True)
    normalized = base * torch.rsqrt(denominator + norm_eps).to(base.dtype)
    return apply_h3_residual_coordinates(
        normalized * norm_weight,
        frame.synthesis,
    )


def lift_h3_zero_frame_norm_weight(
    norm_weight: torch.Tensor,
    schedule: H3ResidualFrameSchedule,
) -> torch.Tensor:
    """Lift learned RMSNorm weights for the coordinate-injection frame.

    Inactive coordinates remain zero for every state in the frame range, so
    their unit weights do not affect exactness.  Active coordinates inherit
    the corresponding teacher weight.
    """

    base_tiles = (
        norm_weight.shape[0] + schedule.tile_width - 1
    ) // schedule.tile_width
    expanded_width = (base_tiles + schedule.extra_tiles) * schedule.tile_width
    lifted = torch.ones(
        expanded_width,
        device=norm_weight.device,
        dtype=norm_weight.dtype,
    )
    return lifted.index_copy(0, schedule.active_slots, norm_weight)


def lift_h3_residual_producer(
    weight: torch.Tensor,
    bias: torch.Tensor,
    frame: H3ResidualFrame,
) -> H3FramedAffine:
    """Push an affine projection's residual-valued output through ``A``."""

    framed_weight = frame.synthesis @ weight
    framed_bias = frame.synthesis @ bias
    return H3FramedAffine(framed_weight, framed_bias)


def lift_h3_residual_consumer(
    weight: torch.Tensor,
    bias: torch.Tensor,
    frame: H3ResidualFrame,
) -> H3FramedAffine:
    """Pull an affine projection's residual-valued input back through ``B``."""

    return H3FramedAffine(weight @ frame.analysis, bias)


def lift_h3_gain_folded_residual_consumer(
    weight: torch.Tensor,
    bias: torch.Tensor,
    norm_weight: torch.Tensor,
    frame: H3ResidualFrame,
) -> H3FramedAffine:
    """Fold a learned base RMSNorm gain into a framed branch consumer.

    With ``A = sqrt(D/d) E`` and ``B A = I``, ordinary non-affine RMSNorm
    obeys ``RMSNorm_D(A x) = A RMSNorm_d(x)``.  Therefore
    ``W diag(g) B`` after the framed non-affine norm exactly equals the
    original learned-gain consumer ``W diag(g)`` on the frame range.
    """

    return H3FramedAffine(
        (weight * norm_weight[None, :]) @ frame.analysis,
        bias,
    )


def lift_h3_residual_affine(
    weight: torch.Tensor,
    bias: torch.Tensor,
    frame: H3ResidualFrame,
) -> H3FramedAffine:
    """Conjugate a residual-to-residual affine map as ``A W B, A b``."""

    return H3FramedAffine(
        frame.synthesis @ weight @ frame.analysis,
        frame.synthesis @ bias,
    )


def summarize_h3_residual_frame_cost(
    frame: H3ResidualFrame,
    roles: tuple[H3ResidualFrameRole, ...],
    active_bytes_per_parameter: float,
    pack_replicas: int,
) -> H3ResidualFrameCost:
    """Publish deployable parameter/byte expansion for gain-folded frames.

    The synthesis and analysis are compile-time maps folded into boundary and
    branch projections.  The diagnostic dense frame norm is not deployable and
    is consequently not represented by this cost.
    """

    expanded_width = frame.synthesis.shape[0]
    base_parameters = sum(
        role.count * role.output_width * role.input_width for role in roles
    )
    framed_parameters = sum(
        role.count
        * (expanded_width if role.output_is_residual else role.output_width)
        * (expanded_width if role.input_is_residual else role.input_width)
        for role in roles
    )
    parameter_ratio = framed_parameters / base_parameters
    base_active_bytes = (
        base_parameters * active_bytes_per_parameter * pack_replicas
    )
    framed_active_bytes = (
        framed_parameters * active_bytes_per_parameter * pack_replicas
    )
    return H3ResidualFrameCost(
        base_parameters,
        framed_parameters,
        parameter_ratio,
        base_active_bytes,
        framed_active_bytes,
        framed_active_bytes / base_active_bytes,
    )


def identity_h3_value_output_gauge(
    value_width: int,
    heads: int,
    device: torch.device,
    dtype: torch.dtype,
) -> H3ValueOutputGauge:
    """Author the always-feasible unmodified V/O chart."""

    head_width = value_width // heads
    permutation = torch.arange(
        head_width,
        device=device,
        dtype=torch.int64,
    )[None, :].expand(heads, -1)
    scale = torch.ones(heads, head_width, device=device, dtype=dtype)
    return H3ValueOutputGauge(permutation, scale)


def sensitivity_balanced_h3_value_output_gauge(
    refit: H3AttentionProjectionRefit,
    heads: int,
    input_sensitivity: torch.Tensor,
    output_sensitivity: torch.Tensor,
    channel_permutation: torch.Tensor,
) -> H3ValueOutputGauge:
    """Balance each exact V/O coordinate in task-weighted matrix energy.

    For value row energy ``a`` and corresponding output-column energy ``b``,
    the positive diagonal gauge uses ``s = (b / a)**(1/4)``.  Scaling a value
    coordinate by ``s`` and its output column by ``1/s`` preserves attention.
    """

    value, _, output = _h3_value_output_axes(refit, heads)
    value_energy = torch.einsum(
        "hwi,i,hwi->hw",
        value,
        input_sensitivity,
        value,
    ).clamp_min(torch.finfo(value.dtype).tiny)
    output_energy = torch.einsum(
        "how,o,how->hw",
        output,
        output_sensitivity,
        output,
    ).clamp_min(torch.finfo(output.dtype).tiny)
    scale = (output_energy / value_energy).pow(0.25)
    return H3ValueOutputGauge(channel_permutation, scale)


def block_scale_ordered_h3_value_output_gauge(
    refit: H3AttentionProjectionRefit,
    heads: int,
    input_sensitivity: torch.Tensor,
    output_sensitivity: torch.Tensor,
) -> H3ValueOutputGauge:
    """Author a stable per-head swizzle after exact V/O energy balancing.

    The score is the larger post-balance absolute range contributed by the
    value row (including its bias) and corresponding output column.  Stable
    sorting places similar ranges in contiguous low-bit scale blocks.  The
    result remains only one published candidate; packed evaluation, not this
    constructor, measures whether the ordering helps a concrete backend.
    """

    identity = identity_h3_value_output_gauge(
        refit.value_weight.shape[0],
        heads,
        refit.value_weight.device,
        refit.value_weight.dtype,
    )
    balanced = sensitivity_balanced_h3_value_output_gauge(
        refit,
        heads,
        input_sensitivity,
        output_sensitivity,
        identity.channel_permutation,
    )
    value, value_bias, output = _h3_value_output_axes(refit, heads)
    value_range = torch.maximum(
        value.abs().amax(dim=-1),
        value_bias.abs(),
    ) * balanced.value_scale
    output_range = output.abs().amax(dim=1) / balanced.value_scale
    joint_range = torch.maximum(value_range, output_range)
    permutation = torch.argsort(joint_range, dim=1, stable=True)
    return H3ValueOutputGauge(permutation, balanced.value_scale)


def apply_exact_h3_value_output_gauge(
    refit: H3AttentionProjectionRefit,
    gauge: H3ValueOutputGauge,
) -> H3AttentionProjectionRefit:
    """Fold an exact per-head value permutation/balance into V and O."""

    heads, head_width = gauge.channel_permutation.shape
    value, value_bias, output = _h3_value_output_axes(refit, heads)
    value_index = gauge.channel_permutation[:, :, None].expand_as(value)
    output_index = gauge.channel_permutation[:, None, :].expand_as(output)
    value = value.gather(1, value_index)
    value_bias = value_bias.gather(1, gauge.channel_permutation)
    output = output.gather(2, output_index)
    scale = gauge.value_scale.gather(1, gauge.channel_permutation)
    value = value * scale[:, :, None]
    value_bias = value_bias * scale
    output = output / scale[:, None, :]
    return H3AttentionProjectionRefit(
        refit.query_weight,
        refit.query_bias,
        refit.key_weight,
        refit.key_bias,
        value.reshape_as(refit.value_weight),
        value_bias.reshape_as(refit.value_bias),
        output.permute(1, 0, 2).reshape_as(refit.output_weight),
        refit.output_bias,
        refit.input_residual,
        refit.output_residual,
    )


def _h3_value_output_axes(
    refit: H3AttentionProjectionRefit,
    heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose the one head-major V-row/O-column relation used by all gauges."""

    head_width = refit.value_weight.shape[0] // heads
    value = refit.value_weight.reshape(heads, head_width, -1)
    value_bias = refit.value_bias.reshape(heads, head_width)
    output = refit.output_weight.reshape(
        refit.output_weight.shape[0], heads, head_width
    ).permute(1, 0, 2)
    return value, value_bias, output


def evaluate_exact_packed_h3_value_output_gauges(
    refit: H3AttentionProjectionRefit,
    gauges: tuple[H3ValueOutputGauge, ...],
    packer: torch.nn.Module,
    metric: torch.nn.Module,
) -> H3PackedValueOutputEvaluation:
    """Pack and publish every authored V/O gauge without selecting one."""

    candidates = tuple(
        _evaluate_packed_h3_value_output_gauge(refit, gauge, packer, metric)
        for gauge in gauges
    )
    objectives = torch.stack(tuple(candidate.objective for candidate in candidates))
    return H3PackedValueOutputEvaluation(candidates, objectives)


def _evaluate_packed_h3_value_output_gauge(
    refit: H3AttentionProjectionRefit,
    gauge: H3ValueOutputGauge,
    packer: torch.nn.Module,
    metric: torch.nn.Module,
) -> H3PackedValueOutputCandidate:
    gauged = apply_exact_h3_value_output_gauge(refit, gauge)
    payload = packer(gauged)
    objective, forward_error, transpose_error, cell_margin = metric(
        gauged,
        payload,
    )
    return H3PackedValueOutputCandidate(
        gauged,
        gauge,
        payload,
        objective,
        forward_error,
        transpose_error,
        cell_margin,
    )


def evaluate_exact_packed_h3_residual_frames(
    frames: tuple[H3ResidualFrame, ...],
    costs: tuple[H3ResidualFrameCost, ...],
    packer: torch.nn.Module,
    metric: torch.nn.Module,
) -> H3PackedResidualFrameEvaluation:
    """Pack and publish every authored frame without runtime admission."""

    candidates = tuple(
        _evaluate_packed_h3_residual_frame(frame, cost, packer, metric)
        for frame, cost in zip(frames, costs, strict=True)
    )
    objectives = torch.stack(tuple(candidate.objective for candidate in candidates))
    return H3PackedResidualFrameEvaluation(candidates, objectives)


def _evaluate_packed_h3_residual_frame(
    frame: H3ResidualFrame,
    cost: H3ResidualFrameCost,
    packer: torch.nn.Module,
    metric: torch.nn.Module,
) -> H3PackedResidualFrameCandidate:
    payload = packer(frame)
    objective, invariance_error, forward_error, transpose_error, cell_margin = metric(
        frame,
        payload,
    )
    return H3PackedResidualFrameCandidate(
        frame,
        cost,
        payload,
        objective,
        invariance_error,
        forward_error,
        transpose_error,
        cell_margin,
    )


__all__ = [
    "H3FramedAffine",
    "H3PackedResidualFrameCandidate",
    "H3PackedResidualFrameEvaluation",
    "H3PackedValueOutputCandidate",
    "H3PackedValueOutputEvaluation",
    "H3ResidualFrame",
    "H3ResidualFrameCost",
    "H3ResidualFrameRole",
    "H3ResidualFrameSchedule",
    "H3ValueOutputGauge",
    "apply_h3_residual_coordinates",
    "apply_exact_h3_value_output_gauge",
    "block_scale_ordered_h3_value_output_gauge",
    "compile_parseval_residual_frame",
    "compile_tile_aligned_zero_residual_frame",
    "evaluate_exact_packed_h3_residual_frames",
    "evaluate_exact_packed_h3_value_output_gauges",
    "h3_frame_rms_norm",
    "identity_h3_residual_frame_schedule",
    "identity_h3_value_output_gauge",
    "lift_h3_residual_affine",
    "lift_h3_residual_consumer",
    "lift_h3_gain_folded_residual_consumer",
    "lift_h3_residual_producer",
    "lift_h3_zero_frame_norm_weight",
    "sensitivity_balanced_h3_value_output_gauge",
    "summarize_h3_residual_frame_cost",
]
