"""Counted flat sparse reconstruction statistics and exact gradients."""

from typing import NamedTuple
from typing import NamedTuple

import torch
import triton
import triton.language as tl


_COUNTED_MAX_PROGRAMS = 128
_ZERO_BLOCK_ROWS = 16
_ZERO_BLOCK_COLUMNS = 64


def _counted_program_count(row_capacity: int) -> int:
    return max(1, min(_COUNTED_MAX_PROGRAMS, row_capacity))


class CountedCoefficientStatistics(NamedTuple):
    scale_document: torch.Tensor
    scalar_counts: torch.Tensor
    epsilon_support: torch.Tensor
    excess_square_by_scale: torch.Tensor


class CountedCoefficientStatisticsWorkspace(NamedTuple):
    """Caller-owned joins, reductions, and counted prediction gradient.

    One workspace may back one outstanding autograd invocation. Overlapping
    forward graphs require distinct arenas from an outer workspace ring.
    Prediction-gradient suffix rows remain stale by design and are never read
    by a consumer that carries the same device logical terminal.
    """

    prediction_positions: torch.Tensor
    prediction_present: torch.Tensor
    prediction_gradient: torch.Tensor
    scale_document: torch.Tensor
    scalar_counts: torch.Tensor
    epsilon_support: torch.Tensor
    excess_square_by_scale: torch.Tensor


def allocate_counted_coefficient_statistics_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    row_width: int,
    document_capacity: int,
    scale_capacity: int,
    epsilon_count: int,
    prediction_dtype: torch.dtype,
) -> CountedCoefficientStatisticsWorkspace:
    """Allocate the complete loss arena outside the training NFE."""

    device = reference.device
    return CountedCoefficientStatisticsWorkspace(
        prediction_positions=torch.empty(
            row_capacity, dtype=torch.int64, device=device
        ),
        prediction_present=torch.empty(
            row_capacity, dtype=torch.bool, device=device
        ),
        prediction_gradient=torch.empty(
            row_capacity, row_width, dtype=prediction_dtype, device=device
        ),
        scale_document=torch.empty(
            scale_capacity,
            document_capacity,
            6,
            dtype=torch.float32,
            device=device,
        ),
        scalar_counts=torch.empty(
            scale_capacity,
            document_capacity,
            dtype=torch.float32,
            device=device,
        ),
        epsilon_support=torch.empty(
            scale_capacity,
            document_capacity,
            epsilon_count,
            4,
            dtype=torch.float32,
            device=device,
        ),
        excess_square_by_scale=torch.empty(
            scale_capacity, dtype=torch.float32, device=device
        ),
    )


@triton.jit(
    do_not_specialize=["TARGET_CAPACITY"],
    do_not_specialize_on_alignment=["TARGET_CAPACITY"],
)
def _coefficient_statistics_kernel(
    prediction,
    target,
    target_source_positions,
    target_source_present,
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
    SCALE_STATISTICS_SCALE_STRIDE: tl.constexpr,
    SCALE_STATISTICS_DOCUMENT_STRIDE: tl.constexpr,
    SCALE_STATISTICS_FIELD_STRIDE: tl.constexpr,
    SCALAR_COUNTS_SCALE_STRIDE: tl.constexpr,
    SCALAR_COUNTS_DOCUMENT_STRIDE: tl.constexpr,
    SUPPORT_SCALE_STRIDE: tl.constexpr,
    SUPPORT_DOCUMENT_STRIDE: tl.constexpr,
    SUPPORT_EPSILON_STRIDE: tl.constexpr,
    SUPPORT_FIELD_STRIDE: tl.constexpr,
    TARGET_CAPACITY,
    ROW_WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    EPSILON_COUNT: tl.constexpr,
    CHARBONNIER_EPSILON: tl.constexpr,
    GATE_TEMPERATURE: tl.constexpr,
    DENOMINATOR_EPSILON: tl.constexpr,
):
    logical_rows = tl.minimum(
        tl.maximum(tl.load(logical_target_rows).to(tl.int64), 0),
        TARGET_CAPACITY,
    )
    row = tl.program_id(0)
    row_step = tl.num_programs(0)
    coordinates = tl.arange(0, ROW_BLOCK)
    while row < logical_rows:
        valid_count = tl.minimum(
            tl.load(target_valid_counts + row).to(tl.int64),
            ROW_WIDTH,
        )
        valid = coordinates < valid_count
        scale = tl.load(target_scale_ids + row).to(tl.int64)
        document = tl.load(target_document_ids + row).to(tl.int64)
        position = tl.load(prediction_positions + row).to(tl.int64)
        present = tl.load(prediction_present + row).to(tl.int1)
        target_position = tl.load(target_source_positions + row).to(tl.int64)
        target_present = tl.load(target_source_present + row).to(tl.int1)
        expected = tl.load(
            target + target_position * ROW_WIDTH + coordinates,
            mask=valid & target_present,
            other=0.0,
        ).to(tl.float32)
        predicted = tl.load(
            prediction + position * ROW_WIDTH + coordinates,
            mask=valid & present,
            other=0.0,
        ).to(tl.float32)
        difference = predicted - expected
        statistics_base = (
            scale * SCALE_STATISTICS_SCALE_STRIDE
            + document * SCALE_STATISTICS_DOCUMENT_STRIDE
        )
        tl.atomic_add(
            scale_document_statistics
            + statistics_base
            + 0 * SCALE_STATISTICS_FIELD_STRIDE,
            tl.sum(
                tl.where(
                    valid,
                    tl.sqrt(
                        difference * difference + CHARBONNIER_EPSILON**2
                    )
                    - CHARBONNIER_EPSILON,
                    0.0,
                ),
                axis=0,
            ),
        )
        tl.atomic_add(
            scale_document_statistics
            + statistics_base
            + 1 * SCALE_STATISTICS_FIELD_STRIDE,
            tl.sum(tl.where(valid, predicted, 0.0), axis=0),
        )
        tl.atomic_add(
            scale_document_statistics
            + statistics_base
            + 2 * SCALE_STATISTICS_FIELD_STRIDE,
            tl.sum(tl.where(valid, predicted * predicted, 0.0), axis=0),
        )
        tl.atomic_add(
            scale_document_statistics
            + statistics_base
            + 3 * SCALE_STATISTICS_FIELD_STRIDE,
            tl.sum(tl.where(valid, expected, 0.0), axis=0),
        )
        tl.atomic_add(
            scale_document_statistics
            + statistics_base
            + 4 * SCALE_STATISTICS_FIELD_STRIDE,
            tl.sum(tl.where(valid, expected * expected, 0.0), axis=0),
        )
        tl.atomic_add(
            scale_document_statistics
            + statistics_base
            + 5 * SCALE_STATISTICS_FIELD_STRIDE,
            tl.sum(tl.where(valid, difference * difference, 0.0), axis=0),
        )
        tl.atomic_add(
            scalar_counts
            + scale * SCALAR_COUNTS_SCALE_STRIDE
            + document * SCALAR_COUNTS_DOCUMENT_STRIDE,
            valid_count,
        )
        rms_square = tl.load(document_rms_square + document).to(tl.float32)
        for epsilon_index in tl.static_range(EPSILON_COUNT):
            relative_epsilon = tl.load(relative_epsilons + epsilon_index).to(
                tl.float32
            )
            epsilon = (
                tl.sqrt(rms_square) * relative_epsilon
                + DENOMINATOR_EPSILON
            )
            temperature = epsilon * GATE_TEMPERATURE + DENOMINATOR_EPSILON
            live_weight = 1.0 / (
                1.0 + tl.exp(-(tl.abs(expected) - epsilon) / temperature)
            )
            live_weight = tl.where(valid, live_weight, 0.0)
            inactive_weight = tl.where(valid, 1.0 - live_weight, 0.0)
            support_base = (
                scale * SUPPORT_SCALE_STRIDE
                + document * SUPPORT_DOCUMENT_STRIDE
                + epsilon_index * SUPPORT_EPSILON_STRIDE
            )
            tl.atomic_add(
                epsilon_support
                + support_base
                + 0 * SUPPORT_FIELD_STRIDE,
                tl.sum(live_weight * expected * expected, axis=0),
            )
            tl.atomic_add(
                epsilon_support
                + support_base
                + 1 * SUPPORT_FIELD_STRIDE,
                tl.sum(live_weight * difference * difference, axis=0),
            )
            tl.atomic_add(
                epsilon_support
                + support_base
                + 2 * SUPPORT_FIELD_STRIDE,
                tl.sum(inactive_weight, axis=0),
            )
            tl.atomic_add(
                epsilon_support
                + support_base
                + 3 * SUPPORT_FIELD_STRIDE,
                tl.sum(inactive_weight * predicted * predicted, axis=0),
            )
        row += row_step


@triton.jit(
    do_not_specialize=["PREDICTION_CAPACITY"],
    do_not_specialize_on_alignment=["PREDICTION_CAPACITY"],
)
def _excess_statistics_kernel(
    prediction,
    scale_ids,
    valid_counts,
    target_present,
    logical_prediction_rows,
    excess_square_by_scale,
    EXCESS_SCALE_STRIDE: tl.constexpr,
    PREDICTION_CAPACITY,
    ROW_WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    logical_rows = tl.minimum(
        tl.maximum(tl.load(logical_prediction_rows).to(tl.int64), 0),
        PREDICTION_CAPACITY,
    )
    row = tl.program_id(0)
    row_step = tl.num_programs(0)
    coordinates = tl.arange(0, ROW_BLOCK)
    while row < logical_rows:
        present = tl.load(target_present + row).to(tl.int1)
        valid_count = tl.minimum(
            tl.load(valid_counts + row).to(tl.int64),
            ROW_WIDTH,
        )
        valid = ~present & (coordinates < valid_count)
        values = tl.load(
            prediction + row * ROW_WIDTH + coordinates,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        scale = tl.load(scale_ids + row).to(tl.int64)
        tl.atomic_add(
            excess_square_by_scale + scale * EXCESS_SCALE_STRIDE,
            tl.sum(tl.where(valid, values * values, 0.0), axis=0),
            mask=~present,
        )
        row += row_step


@triton.jit(
    do_not_specialize=["TARGET_CAPACITY"],
    do_not_specialize_on_alignment=["TARGET_CAPACITY"],
)
def _coefficient_backward_kernel(
    prediction,
    target,
    target_source_positions,
    target_source_present,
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
    SCALE_GRADIENT_SCALE_STRIDE: tl.constexpr,
    SCALE_GRADIENT_DOCUMENT_STRIDE: tl.constexpr,
    SCALE_GRADIENT_FIELD_STRIDE: tl.constexpr,
    SUPPORT_GRADIENT_SCALE_STRIDE: tl.constexpr,
    SUPPORT_GRADIENT_DOCUMENT_STRIDE: tl.constexpr,
    SUPPORT_GRADIENT_EPSILON_STRIDE: tl.constexpr,
    SUPPORT_GRADIENT_FIELD_STRIDE: tl.constexpr,
    TARGET_CAPACITY,
    ROW_WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    EPSILON_COUNT: tl.constexpr,
    CHARBONNIER_EPSILON: tl.constexpr,
    GATE_TEMPERATURE: tl.constexpr,
    DENOMINATOR_EPSILON: tl.constexpr,
):
    logical_rows = tl.minimum(
        tl.maximum(tl.load(logical_target_rows).to(tl.int64), 0),
        TARGET_CAPACITY,
    )
    row = tl.program_id(0)
    row_step = tl.num_programs(0)
    coordinates = tl.arange(0, ROW_BLOCK)
    while row < logical_rows:
        valid_count = tl.minimum(
            tl.load(target_valid_counts + row).to(tl.int64),
            ROW_WIDTH,
        )
        valid = coordinates < valid_count
        scale = tl.load(target_scale_ids + row).to(tl.int64)
        document = tl.load(target_document_ids + row).to(tl.int64)
        position = tl.load(prediction_positions + row).to(tl.int64)
        present = tl.load(prediction_present + row).to(tl.int1)
        target_position = tl.load(target_source_positions + row).to(tl.int64)
        target_present = tl.load(target_source_present + row).to(tl.int1)
        expected = tl.load(
            target + target_position * ROW_WIDTH + coordinates,
            mask=valid & target_present,
            other=0.0,
        ).to(tl.float32)
        predicted = tl.load(
            prediction + position * ROW_WIDTH + coordinates,
            mask=valid & present,
            other=0.0,
        ).to(tl.float32)
        difference = predicted - expected
        scale_gradient_base = (
            scale * SCALE_GRADIENT_SCALE_STRIDE
            + document * SCALE_GRADIENT_DOCUMENT_STRIDE
        )
        gradient = (
            tl.load(
                scale_document_gradient
                + scale_gradient_base
                + 0 * SCALE_GRADIENT_FIELD_STRIDE
            ).to(tl.float32)
            * difference
            / tl.sqrt(difference * difference + CHARBONNIER_EPSILON**2)
            + tl.load(
                scale_document_gradient
                + scale_gradient_base
                + 1 * SCALE_GRADIENT_FIELD_STRIDE
            ).to(tl.float32)
            + tl.load(
                scale_document_gradient
                + scale_gradient_base
                + 2 * SCALE_GRADIENT_FIELD_STRIDE
            ).to(tl.float32)
            * 2.0
            * predicted
            + tl.load(
                scale_document_gradient
                + scale_gradient_base
                + 5 * SCALE_GRADIENT_FIELD_STRIDE
            ).to(tl.float32)
            * 2.0
            * difference
        )
        rms_square = tl.load(document_rms_square + document).to(tl.float32)
        for epsilon_index in tl.static_range(EPSILON_COUNT):
            relative_epsilon = tl.load(
                relative_epsilons + epsilon_index
            ).to(tl.float32)
            epsilon = (
                tl.sqrt(rms_square) * relative_epsilon
                + DENOMINATOR_EPSILON
            )
            temperature = epsilon * GATE_TEMPERATURE + DENOMINATOR_EPSILON
            live_weight = 1.0 / (
                1.0 + tl.exp(-(tl.abs(expected) - epsilon) / temperature)
            )
            live_weight = tl.where(valid, live_weight, 0.0)
            inactive_weight = tl.where(valid, 1.0 - live_weight, 0.0)
            support_base = (
                scale * SUPPORT_GRADIENT_SCALE_STRIDE
                + document * SUPPORT_GRADIENT_DOCUMENT_STRIDE
                + epsilon_index * SUPPORT_GRADIENT_EPSILON_STRIDE
            )
            gradient += (
                tl.load(
                    epsilon_support_gradient
                    + support_base
                    + 1 * SUPPORT_GRADIENT_FIELD_STRIDE
                ).to(tl.float32)
                * 2.0
                * live_weight
                * difference
                + tl.load(
                    epsilon_support_gradient
                    + support_base
                    + 3 * SUPPORT_GRADIENT_FIELD_STRIDE
                ).to(tl.float32)
                * 2.0
                * inactive_weight
                * predicted
            )
        tl.atomic_add(
            prediction_gradient + position * ROW_WIDTH + coordinates,
            gradient,
            mask=valid & present,
        )
        row += row_step


@triton.jit(
    do_not_specialize=["PREDICTION_CAPACITY"],
    do_not_specialize_on_alignment=["PREDICTION_CAPACITY"],
)
def _excess_backward_kernel(
    prediction,
    scale_ids,
    valid_counts,
    target_present,
    logical_prediction_rows,
    excess_gradient,
    prediction_gradient,
    EXCESS_GRADIENT_STRIDE: tl.constexpr,
    PREDICTION_CAPACITY,
    ROW_WIDTH: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    logical_rows = tl.minimum(
        tl.maximum(tl.load(logical_prediction_rows).to(tl.int64), 0),
        PREDICTION_CAPACITY,
    )
    row = tl.program_id(0)
    row_step = tl.num_programs(0)
    coordinates = tl.arange(0, ROW_BLOCK)
    while row < logical_rows:
        present = tl.load(target_present + row).to(tl.int1)
        valid_count = tl.minimum(
            tl.load(valid_counts + row).to(tl.int64),
            ROW_WIDTH,
        )
        valid = ~present & (coordinates < valid_count)
        values = tl.load(
            prediction + row * ROW_WIDTH + coordinates,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        scale = tl.load(scale_ids + row).to(tl.int64)
        gradient = 2.0 * values * tl.load(
            excess_gradient + scale * EXCESS_GRADIENT_STRIDE
        ).to(tl.float32)
        tl.atomic_add(
            prediction_gradient + row * ROW_WIDTH + coordinates,
            gradient,
            mask=valid,
        )
        row += row_step


@triton.jit(
    do_not_specialize=["ROWS"],
    do_not_specialize_on_alignment=["ROWS"],
)
def _zero_counted_prediction_gradient_kernel(
    gradient,
    ROWS,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    row_start = tl.program_id(0) * BLOCK_ROWS
    row_step = tl.num_programs(0) * BLOCK_ROWS
    columns = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    while row_start < ROWS:
        rows = row_start + tl.arange(0, BLOCK_ROWS)
        live = rows < ROWS
        tl.store(
            gradient + rows[:, None] * WIDTH + columns[None, :],
            0.0,
            mask=live[:, None] & (columns[None, :] < WIDTH),
        )
        row_start += row_step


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
        target_source_positions,
        target_source_present,
        target_scale_ids,
        target_document_ids,
        target_valid_counts,
        prediction_positions,
        prediction_present,
        logical_target_rows,
        document_rms_square,
        relative_epsilons,
        workspace,
        scale_count,
        charbonnier_epsilon,
        gate_temperature,
        denominator_epsilon,
    ):
        prediction_gradient = workspace.prediction_gradient[:prediction.shape[0]]
        scale_document_storage = workspace.scale_document
        scalar_count_storage = workspace.scalar_counts
        epsilon_support_storage = workspace.epsilon_support
        excess_storage = workspace.excess_square_by_scale
        document_count = document_rms_square.shape[0]
        epsilon_count = relative_epsilons.shape[0]
        row_width = target.shape[1]
        scale_document = scale_document_storage[
            :scale_count, :document_count
        ]
        scalar_counts = scalar_count_storage[
            :scale_count, :document_count
        ]
        epsilon_support = epsilon_support_storage[
            :scale_count, :document_count, :epsilon_count
        ]
        excess = excess_storage[:scale_count]
        scale_document.zero_()
        scalar_counts.zero_()
        epsilon_support.zero_()
        excess.zero_()
        block = triton.next_power_of_2(row_width)
        _coefficient_statistics_kernel[
            (_counted_program_count(target_scale_ids.shape[0]),)
        ](
            prediction,
            target,
            target_source_positions,
            target_source_present,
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
            SCALE_STATISTICS_SCALE_STRIDE=scale_document.stride(0),
            SCALE_STATISTICS_DOCUMENT_STRIDE=scale_document.stride(1),
            SCALE_STATISTICS_FIELD_STRIDE=scale_document.stride(2),
            SCALAR_COUNTS_SCALE_STRIDE=scalar_counts.stride(0),
            SCALAR_COUNTS_DOCUMENT_STRIDE=scalar_counts.stride(1),
            SUPPORT_SCALE_STRIDE=epsilon_support.stride(0),
            SUPPORT_DOCUMENT_STRIDE=epsilon_support.stride(1),
            SUPPORT_EPSILON_STRIDE=epsilon_support.stride(2),
            SUPPORT_FIELD_STRIDE=epsilon_support.stride(3),
            TARGET_CAPACITY=target_scale_ids.shape[0],
            ROW_WIDTH=row_width,
            ROW_BLOCK=block,
            EPSILON_COUNT=epsilon_count,
            CHARBONNIER_EPSILON=charbonnier_epsilon,
            GATE_TEMPERATURE=gate_temperature,
            DENOMINATOR_EPSILON=denominator_epsilon,
            num_warps=1,
        )
        _excess_statistics_kernel[
            (_counted_program_count(prediction.shape[0]),)
        ](
            prediction,
            prediction_scale_ids,
            prediction_valid_counts,
            prediction_target_present,
            logical_prediction_rows,
            excess,
            EXCESS_SCALE_STRIDE=excess.stride(0),
            PREDICTION_CAPACITY=prediction.shape[0],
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
            target_source_positions,
            target_source_present,
            target_scale_ids,
            target_document_ids,
            target_valid_counts,
            prediction_positions,
            prediction_present,
            logical_target_rows,
            document_rms_square,
            relative_epsilons,
        )
        ctx.prediction_gradient = prediction_gradient
        ctx.epsilon_count = epsilon_count
        ctx.row_width = row_width
        ctx.charbonnier_epsilon = charbonnier_epsilon
        ctx.gate_temperature = gate_temperature
        ctx.denominator_epsilon = denominator_epsilon
        return (
            scale_document_storage,
            scalar_count_storage,
            epsilon_support_storage,
            excess_storage,
        )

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
            target_source_positions,
            target_source_present,
            target_scale_ids,
            target_document_ids,
            target_valid_counts,
            prediction_positions,
            prediction_present,
            logical_target_rows,
            document_rms_square,
            relative_epsilons,
        ) = ctx.saved_tensors
        prediction_gradient = ctx.prediction_gradient
        _zero_counted_prediction_gradient_kernel[
            (
                max(
                    1,
                    min(
                        _COUNTED_MAX_PROGRAMS,
                        triton.cdiv(
                            prediction.shape[0],
                            _ZERO_BLOCK_ROWS,
                        ),
                    ),
                ),
                triton.cdiv(ctx.row_width, _ZERO_BLOCK_COLUMNS),
            )
        ](
            prediction_gradient,
            ROWS=prediction.shape[0],
            WIDTH=ctx.row_width,
            BLOCK_ROWS=_ZERO_BLOCK_ROWS,
            BLOCK_COLUMNS=_ZERO_BLOCK_COLUMNS,
        )
        block = triton.next_power_of_2(ctx.row_width)
        _coefficient_backward_kernel[
            (_counted_program_count(target_scale_ids.shape[0]),)
        ](
            prediction,
            target,
            target_source_positions,
            target_source_present,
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
            SCALE_GRADIENT_SCALE_STRIDE=scale_document_gradient.stride(0),
            SCALE_GRADIENT_DOCUMENT_STRIDE=scale_document_gradient.stride(1),
            SCALE_GRADIENT_FIELD_STRIDE=scale_document_gradient.stride(2),
            SUPPORT_GRADIENT_SCALE_STRIDE=epsilon_support_gradient.stride(0),
            SUPPORT_GRADIENT_DOCUMENT_STRIDE=epsilon_support_gradient.stride(1),
            SUPPORT_GRADIENT_EPSILON_STRIDE=epsilon_support_gradient.stride(2),
            SUPPORT_GRADIENT_FIELD_STRIDE=epsilon_support_gradient.stride(3),
            TARGET_CAPACITY=target_scale_ids.shape[0],
            ROW_WIDTH=ctx.row_width,
            ROW_BLOCK=block,
            EPSILON_COUNT=ctx.epsilon_count,
            CHARBONNIER_EPSILON=ctx.charbonnier_epsilon,
            GATE_TEMPERATURE=ctx.gate_temperature,
            DENOMINATOR_EPSILON=ctx.denominator_epsilon,
            num_warps=1,
        )
        _excess_backward_kernel[
            (_counted_program_count(prediction.shape[0]),)
        ](
            prediction,
            prediction_scale_ids,
            prediction_valid_counts,
            prediction_target_present,
            logical_prediction_rows,
            excess_gradient,
            prediction_gradient,
            EXCESS_GRADIENT_STRIDE=excess_gradient.stride(0),
            PREDICTION_CAPACITY=prediction.shape[0],
            ROW_WIDTH=ctx.row_width,
            ROW_BLOCK=block,
            num_warps=1,
        )
        return (prediction_gradient,) + (None,) * 20


def counted_coefficient_statistics(
    *,
    prediction: torch.Tensor,
    prediction_scale_ids: torch.Tensor,
    prediction_valid_counts: torch.Tensor,
    prediction_target_present: torch.Tensor,
    logical_prediction_rows: torch.Tensor,
    target: torch.Tensor,
    target_source_positions: torch.Tensor,
    target_source_present: torch.Tensor,
    target_scale_ids: torch.Tensor,
    target_document_ids: torch.Tensor,
    target_valid_counts: torch.Tensor,
    prediction_positions: torch.Tensor,
    prediction_present: torch.Tensor,
    logical_target_rows: torch.Tensor,
    document_rms_square: torch.Tensor,
    relative_epsilons: torch.Tensor,
    workspace: CountedCoefficientStatisticsWorkspace,
    scale_count: int,
    charbonnier_epsilon: float,
    gate_temperature: float,
    denominator_epsilon: float,
) -> CountedCoefficientStatistics:
    document_count = document_rms_square.shape[0]
    values = _CountedCoefficientStatistics.apply(
        prediction,
        prediction_scale_ids,
        prediction_valid_counts,
        prediction_target_present,
        logical_prediction_rows,
        target,
        target_source_positions,
        target_source_present,
        target_scale_ids,
        target_document_ids,
        target_valid_counts,
        prediction_positions,
        prediction_present,
        logical_target_rows,
        document_rms_square,
        relative_epsilons,
        workspace,
        scale_count,
        charbonnier_epsilon,
        gate_temperature,
        denominator_epsilon,
    )
    return CountedCoefficientStatistics(
        scale_document=values[0][:scale_count, :document_count],
        scalar_counts=values[1][:scale_count, :document_count],
        epsilon_support=values[2][
            :scale_count,
            :document_count,
            :relative_epsilons.shape[0],
        ],
        excess_square_by_scale=values[3][:scale_count],
    )


__all__ = [
    "CountedCoefficientStatistics",
    "CountedCoefficientStatisticsWorkspace",
    "allocate_counted_coefficient_statistics_workspace",
    "counted_coefficient_statistics",
]
