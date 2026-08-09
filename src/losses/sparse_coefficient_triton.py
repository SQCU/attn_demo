"""Counted flat sparse reconstruction statistics and exact gradients."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class CountedCoefficientStatistics(NamedTuple):
    scale_document: torch.Tensor
    scalar_counts: torch.Tensor
    epsilon_support: torch.Tensor
    excess_square_by_scale: torch.Tensor


@triton.jit
def _coefficient_statistics_kernel(
    prediction,
    target,
    target_scale_ids,
    target_document_ids,
    target_valid_counts,
    prediction_positions,
    prediction_present,
    logical_target_rows,
    document_rms_square,
    relative_epsilons,
    scale_document_statistics,
    scalar_counts,
    epsilon_support,
    ROW_WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    DOCUMENT_COUNT: tl.constexpr,
    EPSILON_COUNT: tl.constexpr,
    CHARBONNIER_EPSILON: tl.constexpr,
    GATE_TEMPERATURE: tl.constexpr,
    DENOMINATOR_EPSILON: tl.constexpr,
):
    row = tl.program_id(0)
    logical_rows = tl.load(logical_target_rows).to(tl.int64)
    row_live = row < logical_rows
    coordinates = tl.arange(0, ROW_BLOCK)
    valid_count = tl.load(target_valid_counts + row, mask=row_live, other=0).to(
        tl.int64
    )
    valid = row_live & (coordinates < valid_count) & (coordinates < ROW_WIDTH)
    scale = tl.load(target_scale_ids + row, mask=row_live, other=0).to(tl.int64)
    document = tl.load(
        target_document_ids + row, mask=row_live, other=0
    ).to(tl.int64)
    position = tl.load(
        prediction_positions + row, mask=row_live, other=0
    ).to(tl.int64)
    present = tl.load(prediction_present + row, mask=row_live, other=0).to(
        tl.int1
    )
    expected = tl.load(
        target + row * ROW_WIDTH + coordinates, mask=valid, other=0.0
    ).to(tl.float32)
    predicted = tl.load(
        prediction + position * ROW_WIDTH + coordinates,
        mask=valid & present,
        other=0.0,
    ).to(tl.float32)
    difference = predicted - expected
    cell = scale * DOCUMENT_COUNT + document
    base = cell * 6
    tl.atomic_add(
        scale_document_statistics + base + 0,
        tl.sum(
            tl.where(
                valid,
                tl.sqrt(difference * difference + CHARBONNIER_EPSILON**2)
                - CHARBONNIER_EPSILON,
                0.0,
            ),
            axis=0,
        ),
        mask=row_live,
    )
    tl.atomic_add(
        scale_document_statistics + base + 1,
        tl.sum(tl.where(valid, predicted, 0.0), axis=0),
        mask=row_live,
    )
    tl.atomic_add(
        scale_document_statistics + base + 2,
        tl.sum(tl.where(valid, predicted * predicted, 0.0), axis=0),
        mask=row_live,
    )
    tl.atomic_add(
        scale_document_statistics + base + 3,
        tl.sum(tl.where(valid, expected, 0.0), axis=0),
        mask=row_live,
    )
    tl.atomic_add(
        scale_document_statistics + base + 4,
        tl.sum(tl.where(valid, expected * expected, 0.0), axis=0),
        mask=row_live,
    )
    tl.atomic_add(
        scale_document_statistics + base + 5,
        tl.sum(tl.where(valid, difference * difference, 0.0), axis=0),
        mask=row_live,
    )
    tl.atomic_add(scalar_counts + cell, valid_count, mask=row_live)
    rms_square = tl.load(
        document_rms_square + document, mask=row_live, other=0.0
    ).to(tl.float32)
    for epsilon_index in tl.static_range(EPSILON_COUNT):
        relative_epsilon = tl.load(relative_epsilons + epsilon_index).to(
            tl.float32
        )
        epsilon = tl.sqrt(rms_square) * relative_epsilon + DENOMINATOR_EPSILON
        temperature = epsilon * GATE_TEMPERATURE + DENOMINATOR_EPSILON
        live_weight = 1.0 / (
            1.0 + tl.exp(-(tl.abs(expected) - epsilon) / temperature)
        )
        live_weight = tl.where(valid, live_weight, 0.0)
        inactive_weight = tl.where(valid, 1.0 - live_weight, 0.0)
        support_base = (cell * EPSILON_COUNT + epsilon_index) * 4
        tl.atomic_add(
            epsilon_support + support_base + 0,
            tl.sum(live_weight * expected * expected, axis=0),
            mask=row_live,
        )
        tl.atomic_add(
            epsilon_support + support_base + 1,
            tl.sum(live_weight * difference * difference, axis=0),
            mask=row_live,
        )
        tl.atomic_add(
            epsilon_support + support_base + 2,
            tl.sum(inactive_weight, axis=0),
            mask=row_live,
        )
        tl.atomic_add(
            epsilon_support + support_base + 3,
            tl.sum(inactive_weight * predicted * predicted, axis=0),
            mask=row_live,
        )


@triton.jit
def _excess_statistics_kernel(
    prediction,
    scale_ids,
    valid_counts,
    target_present,
    logical_prediction_rows,
    excess_square_by_scale,
    ROW_WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    logical_rows = tl.load(logical_prediction_rows).to(tl.int64)
    row_live = row < logical_rows
    present = tl.load(target_present + row, mask=row_live, other=1).to(tl.int1)
    coordinates = tl.arange(0, ROW_BLOCK)
    valid_count = tl.load(valid_counts + row, mask=row_live, other=0).to(tl.int64)
    valid = row_live & ~present & (coordinates < valid_count) & (
        coordinates < ROW_WIDTH
    )
    values = tl.load(
        prediction + row * ROW_WIDTH + coordinates, mask=valid, other=0.0
    ).to(tl.float32)
    scale = tl.load(scale_ids + row, mask=row_live, other=0).to(tl.int64)
    tl.atomic_add(
        excess_square_by_scale + scale,
        tl.sum(tl.where(valid, values * values, 0.0), axis=0),
        mask=row_live & ~present,
    )


@triton.jit
def _coefficient_backward_kernel(
    prediction,
    target,
    target_scale_ids,
    target_document_ids,
    target_valid_counts,
    prediction_positions,
    prediction_present,
    logical_target_rows,
    document_rms_square,
    relative_epsilons,
    scale_document_gradient,
    epsilon_support_gradient,
    prediction_gradient,
    ROW_WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    DOCUMENT_COUNT: tl.constexpr,
    EPSILON_COUNT: tl.constexpr,
    CHARBONNIER_EPSILON: tl.constexpr,
    GATE_TEMPERATURE: tl.constexpr,
    DENOMINATOR_EPSILON: tl.constexpr,
):
    row = tl.program_id(0)
    logical_rows = tl.load(logical_target_rows).to(tl.int64)
    row_live = row < logical_rows
    coordinates = tl.arange(0, ROW_BLOCK)
    valid_count = tl.load(target_valid_counts + row, mask=row_live, other=0).to(
        tl.int64
    )
    valid = row_live & (coordinates < valid_count) & (coordinates < ROW_WIDTH)
    scale = tl.load(target_scale_ids + row, mask=row_live, other=0).to(tl.int64)
    document = tl.load(
        target_document_ids + row, mask=row_live, other=0
    ).to(tl.int64)
    position = tl.load(
        prediction_positions + row, mask=row_live, other=0
    ).to(tl.int64)
    present = tl.load(prediction_present + row, mask=row_live, other=0).to(
        tl.int1
    )
    expected = tl.load(
        target + row * ROW_WIDTH + coordinates, mask=valid, other=0.0
    ).to(tl.float32)
    predicted = tl.load(
        prediction + position * ROW_WIDTH + coordinates,
        mask=valid & present,
        other=0.0,
    ).to(tl.float32)
    difference = predicted - expected
    cell = scale * DOCUMENT_COUNT + document
    base = cell * 6
    gradient = (
        tl.load(scale_document_gradient + base + 0).to(tl.float32)
        * difference
        / tl.sqrt(difference * difference + CHARBONNIER_EPSILON**2)
        + tl.load(scale_document_gradient + base + 1).to(tl.float32)
        + tl.load(scale_document_gradient + base + 2).to(tl.float32)
        * 2.0
        * predicted
        + tl.load(scale_document_gradient + base + 5).to(tl.float32)
        * 2.0
        * difference
    )
    rms_square = tl.load(
        document_rms_square + document, mask=row_live, other=0.0
    ).to(tl.float32)
    for epsilon_index in tl.static_range(EPSILON_COUNT):
        relative_epsilon = tl.load(relative_epsilons + epsilon_index).to(
            tl.float32
        )
        epsilon = tl.sqrt(rms_square) * relative_epsilon + DENOMINATOR_EPSILON
        temperature = epsilon * GATE_TEMPERATURE + DENOMINATOR_EPSILON
        live_weight = 1.0 / (
            1.0 + tl.exp(-(tl.abs(expected) - epsilon) / temperature)
        )
        live_weight = tl.where(valid, live_weight, 0.0)
        inactive_weight = tl.where(valid, 1.0 - live_weight, 0.0)
        support_base = (cell * EPSILON_COUNT + epsilon_index) * 4
        gradient += (
            tl.load(epsilon_support_gradient + support_base + 1).to(tl.float32)
            * 2.0
            * live_weight
            * difference
            + tl.load(epsilon_support_gradient + support_base + 3).to(tl.float32)
            * 2.0
            * inactive_weight
            * predicted
        )
    tl.atomic_add(
        prediction_gradient + position * ROW_WIDTH + coordinates,
        gradient,
        mask=valid & present,
    )


@triton.jit
def _excess_backward_kernel(
    prediction,
    scale_ids,
    valid_counts,
    target_present,
    logical_prediction_rows,
    excess_gradient,
    prediction_gradient,
    ROW_WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    logical_rows = tl.load(logical_prediction_rows).to(tl.int64)
    row_live = row < logical_rows
    present = tl.load(target_present + row, mask=row_live, other=1).to(tl.int1)
    coordinates = tl.arange(0, ROW_BLOCK)
    valid_count = tl.load(valid_counts + row, mask=row_live, other=0).to(tl.int64)
    valid = row_live & ~present & (coordinates < valid_count) & (
        coordinates < ROW_WIDTH
    )
    values = tl.load(
        prediction + row * ROW_WIDTH + coordinates, mask=valid, other=0.0
    ).to(tl.float32)
    scale = tl.load(scale_ids + row, mask=row_live, other=0).to(tl.int64)
    gradient = 2.0 * values * tl.load(excess_gradient + scale).to(tl.float32)
    tl.atomic_add(
        prediction_gradient + row * ROW_WIDTH + coordinates,
        gradient,
        mask=valid,
    )


class _CountedCoefficientStatistics(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        prediction,
        prediction_scale_ids,
        prediction_valid_counts,
        prediction_target_present,
        logical_prediction_rows,
        target,
        target_scale_ids,
        target_document_ids,
        target_valid_counts,
        prediction_positions,
        prediction_present,
        logical_target_rows,
        document_rms_square,
        relative_epsilons,
        scale_count,
        charbonnier_epsilon,
        gate_temperature,
        denominator_epsilon,
    ):
        document_count = document_rms_square.shape[0]
        epsilon_count = relative_epsilons.shape[0]
        row_width = target.shape[1]
        scale_document = torch.zeros(
            scale_count,
            document_count,
            6,
            dtype=torch.float32,
            device=prediction.device,
        )
        scalar_counts = torch.zeros(
            scale_count,
            document_count,
            dtype=torch.float32,
            device=prediction.device,
        )
        epsilon_support = torch.zeros(
            scale_count,
            document_count,
            epsilon_count,
            4,
            dtype=torch.float32,
            device=prediction.device,
        )
        excess = torch.zeros(
            scale_count, dtype=torch.float32, device=prediction.device
        )
        block = triton.next_power_of_2(row_width)
        _coefficient_statistics_kernel[(target.shape[0],)](
            prediction,
            target,
            target_scale_ids,
            target_document_ids,
            target_valid_counts,
            prediction_positions,
            prediction_present,
            logical_target_rows,
            document_rms_square,
            relative_epsilons,
            scale_document,
            scalar_counts,
            epsilon_support,
            ROW_WIDTH=row_width,
            ROW_BLOCK=block,
            DOCUMENT_COUNT=document_count,
            EPSILON_COUNT=epsilon_count,
            CHARBONNIER_EPSILON=charbonnier_epsilon,
            GATE_TEMPERATURE=gate_temperature,
            DENOMINATOR_EPSILON=denominator_epsilon,
            num_warps=1,
        )
        _excess_statistics_kernel[(prediction.shape[0],)](
            prediction,
            prediction_scale_ids,
            prediction_valid_counts,
            prediction_target_present,
            logical_prediction_rows,
            excess,
            ROW_WIDTH=row_width,
            ROW_BLOCK=block,
            num_warps=1,
        )
        ctx.save_for_backward(
            prediction,
            prediction_scale_ids,
            prediction_valid_counts,
            prediction_target_present,
            logical_prediction_rows,
            target,
            target_scale_ids,
            target_document_ids,
            target_valid_counts,
            prediction_positions,
            prediction_present,
            logical_target_rows,
            document_rms_square,
            relative_epsilons,
        )
        ctx.document_count = document_count
        ctx.epsilon_count = epsilon_count
        ctx.row_width = row_width
        ctx.charbonnier_epsilon = charbonnier_epsilon
        ctx.gate_temperature = gate_temperature
        ctx.denominator_epsilon = denominator_epsilon
        return scale_document, scalar_counts, epsilon_support, excess

    @staticmethod
    def backward(
        ctx,
        scale_document_gradient,
        _scalar_count_gradient,
        epsilon_support_gradient,
        excess_gradient,
    ):
        (
            prediction,
            prediction_scale_ids,
            prediction_valid_counts,
            prediction_target_present,
            logical_prediction_rows,
            target,
            target_scale_ids,
            target_document_ids,
            target_valid_counts,
            prediction_positions,
            prediction_present,
            logical_target_rows,
            document_rms_square,
            relative_epsilons,
        ) = ctx.saved_tensors
        prediction_gradient = torch.zeros_like(prediction)
        block = triton.next_power_of_2(ctx.row_width)
        _coefficient_backward_kernel[(target.shape[0],)](
            prediction,
            target,
            target_scale_ids,
            target_document_ids,
            target_valid_counts,
            prediction_positions,
            prediction_present,
            logical_target_rows,
            document_rms_square,
            relative_epsilons,
            scale_document_gradient.contiguous(),
            epsilon_support_gradient.contiguous(),
            prediction_gradient,
            ROW_WIDTH=ctx.row_width,
            ROW_BLOCK=block,
            DOCUMENT_COUNT=ctx.document_count,
            EPSILON_COUNT=ctx.epsilon_count,
            CHARBONNIER_EPSILON=ctx.charbonnier_epsilon,
            GATE_TEMPERATURE=ctx.gate_temperature,
            DENOMINATOR_EPSILON=ctx.denominator_epsilon,
            num_warps=1,
        )
        _excess_backward_kernel[(prediction.shape[0],)](
            prediction,
            prediction_scale_ids,
            prediction_valid_counts,
            prediction_target_present,
            logical_prediction_rows,
            excess_gradient.contiguous(),
            prediction_gradient,
            ROW_WIDTH=ctx.row_width,
            ROW_BLOCK=block,
            num_warps=1,
        )
        return (prediction_gradient,) + (None,) * 17


def counted_coefficient_statistics(
    *,
    prediction: torch.Tensor,
    prediction_scale_ids: torch.Tensor,
    prediction_valid_counts: torch.Tensor,
    prediction_target_present: torch.Tensor,
    logical_prediction_rows: torch.Tensor,
    target: torch.Tensor,
    target_scale_ids: torch.Tensor,
    target_document_ids: torch.Tensor,
    target_valid_counts: torch.Tensor,
    prediction_positions: torch.Tensor,
    prediction_present: torch.Tensor,
    logical_target_rows: torch.Tensor,
    document_rms_square: torch.Tensor,
    relative_epsilons: torch.Tensor,
    scale_count: int,
    charbonnier_epsilon: float,
    gate_temperature: float,
    denominator_epsilon: float,
) -> CountedCoefficientStatistics:
    values = _CountedCoefficientStatistics.apply(
        prediction,
        prediction_scale_ids,
        prediction_valid_counts,
        prediction_target_present,
        logical_prediction_rows,
        target,
        target_scale_ids,
        target_document_ids,
        target_valid_counts,
        prediction_positions,
        prediction_present,
        logical_target_rows,
        document_rms_square,
        relative_epsilons,
        scale_count,
        charbonnier_epsilon,
        gate_temperature,
        denominator_epsilon,
    )
    return CountedCoefficientStatistics(*values)


__all__ = ["CountedCoefficientStatistics", "counted_coefficient_statistics"]
