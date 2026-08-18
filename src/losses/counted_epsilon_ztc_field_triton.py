"""Counted continuous ε-ZTC supervision over sparse graph rows."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class CountedEpsilonZTCFieldLossWorkspace(NamedTuple):
    """One loss reduction and its four differentiable field carriers."""

    statistics: torch.Tensor
    b_location_gradient: torch.Tensor
    b_precision_gradient: torch.Tensor
    a_location_gradient: torch.Tensor
    a_precision_gradient: torch.Tensor


def allocate_counted_epsilon_ztc_field_loss_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
) -> CountedEpsilonZTCFieldLossWorkspace:
    device = reference.device
    return CountedEpsilonZTCFieldLossWorkspace(
        statistics=torch.empty(11, dtype=torch.float32, device=device),
        b_location_gradient=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
        b_precision_gradient=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
        a_location_gradient=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
        a_precision_gradient=torch.empty(
            row_capacity, 4, dtype=torch.float32, device=device
        ),
    )


@triton.jit
def _binary_cross_entropy(logit, target):
    return tl.maximum(logit, 0.0) - logit * target + tl.log(
        1.0 + tl.exp(-tl.abs(logit))
    )


@triton.jit
def _field_edge_is_valid(
    document_ids,
    scale_ids,
    ordinals,
    coefficient_layout_geometry,
    row,
    edge,
    live,
    scale_count,
):
    document = tl.load(document_ids + row, mask=live, other=0)
    scale = tl.load(scale_ids + row, mask=live, other=0)
    ordinal = tl.load(ordinals + row, mask=live, other=0)
    geometry = coefficient_layout_geometry + document * 5
    height = tl.load(geometry, mask=live, other=0)
    width = tl.load(geometry + 1, mask=live, other=0)
    level = tl.load(geometry + 2, mask=live, other=0)
    cells_per_brick = tl.load(geometry + 3, mask=live, other=1)
    child_scale = scale + 1
    exponent = tl.where(child_scale <= 1, level, level - child_scale + 1)
    span = 1 << tl.maximum(exponent, 0)
    cells = ((height + span - 1) // span) * ((width + span - 1) // span)
    child_capacity = (cells + cells_per_brick - 1) // cells_per_brick
    child_ordinal = tl.where(scale == 0, ordinal, ordinal * 4 + edge)
    return (
        live
        & (child_scale < tl.minimum(level + 1, scale_count))
        & ((scale != 0) | (edge == 0))
        & (child_ordinal < child_capacity)
    )


@triton.jit(
    do_not_specialize=["row_capacity", "scale_count"],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _a_field_statistics_kernel(
    program_location,
    program_precision,
    direct_location,
    direct_precision,
    target_location,
    document_ids,
    scale_ids,
    ordinals,
    coefficient_layout_geometry,
    logical_row_count,
    scale_count,
    log_epsilon,
    statistics,
    row_capacity,
    EPSILONS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < row_capacity) & (row < tl.load(logical_row_count))
    target_nll = tl.zeros(row.shape, tl.float32)
    program_correct = tl.zeros(row.shape, tl.float32)
    direct_correct = tl.zeros(row.shape, tl.float32)
    valid_edge_count = tl.zeros(row.shape, tl.float32)
    for edge in range(4):
        edge_live = _field_edge_is_valid(
            document_ids,
            scale_ids,
            ordinals,
            coefficient_layout_geometry,
            row,
            edge,
            live,
            scale_count,
        )
        valid_edge_count += edge_live.to(tl.float32)
        target = tl.load(
            target_location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        location = tl.load(
            program_location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        precision = tl.load(
            program_precision + row * 4 + edge, mask=live, other=1.0
        ).to(tl.float32)
        direct_l = tl.load(
            direct_location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        direct_p = tl.load(
            direct_precision + row * 4 + edge, mask=live, other=1.0
        ).to(tl.float32)
        for epsilon_index in range(EPSILONS):
            epsilon = tl.load(log_epsilon + epsilon_index).to(tl.float32)
            exact = (target > epsilon).to(tl.float32)
            logit = (location - epsilon) * precision
            direct_logit = (direct_l - epsilon) * direct_p
            target_nll += tl.where(
                edge_live, _binary_cross_entropy(logit, exact), 0.0
            )
            program_correct += (edge_live & (
                (logit >= 0.0) == (exact > 0.0)
            )).to(
                tl.float32
            )
            direct_correct += (edge_live & (
                (direct_logit >= 0.0) == (exact > 0.0)
            )).to(tl.float32)
    tl.atomic_add(statistics + 2, tl.sum(tl.where(live, target_nll, 0.0)))
    tl.atomic_add(
        statistics + 4, tl.sum(tl.where(live, program_correct, 0.0))
    )
    tl.atomic_add(
        statistics + 6, tl.sum(tl.where(live, direct_correct, 0.0))
    )
    tl.atomic_add(statistics + 9, tl.sum(valid_edge_count))


@triton.jit(
    do_not_specialize=["row_capacity", "scale_count"],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _b_field_statistics_kernel(
    program_location,
    program_precision,
    direct_location,
    direct_precision,
    a_location,
    a_precision,
    target_location,
    document_ids,
    scale_ids,
    ordinals,
    coefficient_layout_geometry,
    logical_row_count,
    scale_count,
    log_epsilon,
    statistics,
    row_capacity,
    EPSILONS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < row_capacity) & (row < tl.load(logical_row_count))
    b_target_nll = tl.zeros(row.shape, tl.float32)
    a_distillation_nll = tl.zeros(row.shape, tl.float32)
    b_correct = tl.zeros(row.shape, tl.float32)
    b_direct_correct = tl.zeros(row.shape, tl.float32)
    b_location_error = tl.zeros(row.shape, tl.float32)
    a_b_location_error = tl.zeros(row.shape, tl.float32)
    valid_edge_count = tl.zeros(row.shape, tl.float32)
    lower = tl.full(row.shape, float("inf"), tl.float32)
    upper = tl.full(row.shape, -float("inf"), tl.float32)
    for epsilon_index in range(EPSILONS):
        coordinate = tl.load(log_epsilon + epsilon_index).to(tl.float32)
        lower = tl.minimum(lower, coordinate)
        upper = tl.maximum(upper, coordinate)
    for edge in range(4):
        edge_live = _field_edge_is_valid(
            document_ids,
            scale_ids,
            ordinals,
            coefficient_layout_geometry,
            row,
            edge,
            live,
            scale_count,
        )
        valid_edge_count += edge_live.to(tl.float32)
        target = tl.load(
            target_location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        b_location = tl.load(
            program_location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        b_precision = tl.load(
            program_precision + row * 4 + edge, mask=live, other=1.0
        ).to(tl.float32)
        direct_l = tl.load(
            direct_location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        direct_p = tl.load(
            direct_precision + row * 4 + edge, mask=live, other=1.0
        ).to(tl.float32)
        a_l = tl.load(
            a_location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        a_p = tl.load(
            a_precision + row * 4 + edge, mask=live, other=1.0
        ).to(tl.float32)
        b_location_error += tl.where(
            edge_live,
            tl.abs(b_location - tl.maximum(lower, tl.minimum(target, upper))),
            0.0,
        )
        a_b_location_error += tl.where(
            edge_live, tl.abs(a_l - b_location), 0.0
        )
        for epsilon_index in range(EPSILONS):
            epsilon = tl.load(log_epsilon + epsilon_index).to(tl.float32)
            exact = (target > epsilon).to(tl.float32)
            b_logit = (b_location - epsilon) * b_precision
            a_logit = (a_l - epsilon) * a_p
            direct_logit = (direct_l - epsilon) * direct_p
            b_probability = tl.sigmoid(b_logit)
            b_target_nll += tl.where(
                edge_live, _binary_cross_entropy(b_logit, exact), 0.0
            )
            a_distillation_nll += tl.where(
                edge_live,
                _binary_cross_entropy(a_logit, b_probability),
                0.0,
            )
            b_correct += (edge_live & (
                (b_logit >= 0.0) == (exact > 0.0)
            )).to(
                tl.float32
            )
            b_direct_correct += (edge_live & (
                (direct_logit >= 0.0) == (exact > 0.0)
            )).to(tl.float32)
    tl.atomic_add(
        statistics, tl.sum(tl.where(live, b_target_nll, 0.0))
    )
    tl.atomic_add(
        statistics + 1,
        tl.sum(tl.where(live, a_distillation_nll, 0.0)),
    )
    tl.atomic_add(
        statistics + 3, tl.sum(tl.where(live, b_correct, 0.0))
    )
    tl.atomic_add(
        statistics + 5, tl.sum(tl.where(live, b_direct_correct, 0.0))
    )
    tl.atomic_add(
        statistics + 7, tl.sum(tl.where(live, b_location_error, 0.0))
    )
    tl.atomic_add(
        statistics + 8, tl.sum(tl.where(live, a_b_location_error, 0.0))
    )
    tl.atomic_add(statistics + 10, tl.sum(valid_edge_count))


@triton.jit(
    do_not_specialize=["row_capacity", "scale_count"],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _b_field_gradient_kernel(
    location,
    precision,
    target_location,
    document_ids,
    scale_ids,
    ordinals,
    coefficient_layout_geometry,
    logical_row_count,
    scale_count,
    log_epsilon,
    statistic_gradient,
    location_gradient,
    precision_gradient,
    row_capacity,
    EPSILONS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < row_capacity) & (row < tl.load(logical_row_count))
    multiplier = tl.load(statistic_gradient).to(tl.float32)
    for edge in range(4):
        edge_live = _field_edge_is_valid(
            document_ids,
            scale_ids,
            ordinals,
            coefficient_layout_geometry,
            row,
            edge,
            live,
            scale_count,
        )
        target = tl.load(
            target_location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        loc = tl.load(
            location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        prec = tl.load(
            precision + row * 4 + edge, mask=live, other=1.0
        ).to(tl.float32)
        loc_gradient = tl.zeros(row.shape, tl.float32)
        prec_gradient = tl.zeros(row.shape, tl.float32)
        for epsilon_index in range(EPSILONS):
            epsilon = tl.load(log_epsilon + epsilon_index).to(tl.float32)
            exact = (target > epsilon).to(tl.float32)
            delta = tl.where(
                edge_live,
                (tl.sigmoid((loc - epsilon) * prec) - exact) * multiplier,
                0.0,
            )
            loc_gradient += delta * prec
            prec_gradient += delta * (loc - epsilon)
        tl.store(
            location_gradient + row * 4 + edge,
            loc_gradient,
            mask=live,
        )
        tl.store(
            precision_gradient + row * 4 + edge,
            prec_gradient,
            mask=live,
        )


@triton.jit(
    do_not_specialize=["row_capacity", "scale_count"],
    do_not_specialize_on_alignment=["row_capacity"],
)
def _a_distillation_gradient_kernel(
    a_location,
    a_precision,
    b_location,
    b_precision,
    document_ids,
    scale_ids,
    ordinals,
    coefficient_layout_geometry,
    logical_row_count,
    scale_count,
    log_epsilon,
    statistic_gradient,
    location_gradient,
    precision_gradient,
    row_capacity,
    EPSILONS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (row < row_capacity) & (row < tl.load(logical_row_count))
    multiplier = tl.load(statistic_gradient + 1).to(tl.float32)
    for edge in range(4):
        edge_live = _field_edge_is_valid(
            document_ids,
            scale_ids,
            ordinals,
            coefficient_layout_geometry,
            row,
            edge,
            live,
            scale_count,
        )
        a_l = tl.load(
            a_location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        a_p = tl.load(
            a_precision + row * 4 + edge, mask=live, other=1.0
        ).to(tl.float32)
        b_l = tl.load(
            b_location + row * 4 + edge, mask=live, other=0.0
        ).to(tl.float32)
        b_p = tl.load(
            b_precision + row * 4 + edge, mask=live, other=1.0
        ).to(tl.float32)
        loc_gradient = tl.zeros(row.shape, tl.float32)
        prec_gradient = tl.zeros(row.shape, tl.float32)
        for epsilon_index in range(EPSILONS):
            epsilon = tl.load(log_epsilon + epsilon_index).to(tl.float32)
            delta = tl.where(
                edge_live,
                (
                    tl.sigmoid((a_l - epsilon) * a_p)
                    - tl.sigmoid((b_l - epsilon) * b_p)
                ) * multiplier,
                0.0,
            )
            loc_gradient += delta * a_p
            prec_gradient += delta * (a_l - epsilon)
        tl.store(
            location_gradient + row * 4 + edge,
            loc_gradient,
            mask=live,
        )
        tl.store(
            precision_gradient + row * 4 + edge,
            prec_gradient,
            mask=live,
        )


class _CountedEpsilonZTCFieldStatistics(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a_program_location,
        a_program_precision,
        a_direct_location,
        a_direct_precision,
        a_target,
        a_document_ids,
        a_scale_ids,
        a_ordinals,
        a_count,
        b_program_location,
        b_program_precision,
        b_direct_location,
        b_direct_precision,
        b_target,
        b_document_ids,
        b_scale_ids,
        b_ordinals,
        b_count,
        a_distillation_location,
        a_distillation_precision,
        coefficient_layout_geometry,
        scale_count,
        log_epsilon,
        workspace,
    ):
        if torch.compiler.is_compiling():
            # Compile-visible: a fresh reduction target instead of the arena
            # (returning a graph-input alias leaks autograd identity).
            statistics = torch.zeros_like(workspace.statistics)
        else:
            statistics = workspace.statistics
            statistics.zero_()
        block = 128
        _a_field_statistics_kernel[(triton.cdiv(a_target.shape[0], block),)](
            a_program_location,
            a_program_precision,
            a_direct_location,
            a_direct_precision,
            a_target,
            a_document_ids,
            a_scale_ids,
            a_ordinals,
            coefficient_layout_geometry,
            a_count,
            scale_count,
            log_epsilon,
            statistics,
            a_target.shape[0],
            EPSILONS=log_epsilon.numel(),
            BLOCK=block,
        )
        _b_field_statistics_kernel[(triton.cdiv(b_target.shape[0], block),)](
            b_program_location,
            b_program_precision,
            b_direct_location,
            b_direct_precision,
            a_distillation_location,
            a_distillation_precision,
            b_target,
            b_document_ids,
            b_scale_ids,
            b_ordinals,
            coefficient_layout_geometry,
            b_count,
            scale_count,
            log_epsilon,
            statistics,
            b_target.shape[0],
            EPSILONS=log_epsilon.numel(),
            BLOCK=block,
        )
        ctx.save_for_backward(
            b_program_location,
            b_program_precision,
            b_target,
            b_document_ids,
            b_scale_ids,
            b_ordinals,
            b_count,
            a_distillation_location,
            a_distillation_precision,
            coefficient_layout_geometry,
            log_epsilon,
        )
        if torch.compiler.is_compiling():
            # Compile-visible: keep only the arena gradient geometry so the
            # traced backward can allocate fresh gradient tensors.
            ctx.workspace = None
            ctx.gradient_geometry = tuple(
                (tuple(gradient.shape), gradient.dtype)
                for gradient in (
                    workspace.b_location_gradient,
                    workspace.b_precision_gradient,
                    workspace.a_location_gradient,
                    workspace.a_precision_gradient,
                )
            )
        else:
            ctx.workspace = workspace
        ctx.scale_count = scale_count
        return statistics

    @staticmethod
    def backward(ctx, statistic_gradient):
        (
            b_location,
            b_precision,
            b_target,
            b_document_ids,
            b_scale_ids,
            b_ordinals,
            b_count,
            a_location,
            a_precision,
            coefficient_layout_geometry,
            log_epsilon,
        ) = ctx.saved_tensors
        workspace = ctx.workspace
        scale_count = ctx.scale_count
        if torch.compiler.is_compiling():
            # Compile-visible: fresh gradient tensors (live rows written by
            # the kernels, tail defined at zero) instead of arena buffers.
            (
                b_location_gradient,
                b_precision_gradient,
                a_location_gradient,
                a_precision_gradient,
            ) = tuple(
                torch.zeros(shape, dtype=dtype, device=b_target.device)
                for shape, dtype in ctx.gradient_geometry
            )
        else:
            b_location_gradient = workspace.b_location_gradient
            b_precision_gradient = workspace.b_precision_gradient
            a_location_gradient = workspace.a_location_gradient
            a_precision_gradient = workspace.a_precision_gradient
        block = 128
        _b_field_gradient_kernel[(triton.cdiv(b_target.shape[0], block),)](
            b_location,
            b_precision,
            b_target,
            b_document_ids,
            b_scale_ids,
            b_ordinals,
            coefficient_layout_geometry,
            b_count,
            scale_count,
            log_epsilon,
            statistic_gradient,
            b_location_gradient,
            b_precision_gradient,
            b_target.shape[0],
            EPSILONS=log_epsilon.numel(),
            BLOCK=block,
        )
        _a_distillation_gradient_kernel[(
            triton.cdiv(b_target.shape[0], block),
        )](
            a_location,
            a_precision,
            b_location,
            b_precision,
            b_document_ids,
            b_scale_ids,
            b_ordinals,
            coefficient_layout_geometry,
            b_count,
            scale_count,
            log_epsilon,
            statistic_gradient,
            a_location_gradient,
            a_precision_gradient,
            b_target.shape[0],
            EPSILONS=log_epsilon.numel(),
            BLOCK=block,
        )
        return (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            b_location_gradient,
            b_precision_gradient,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            a_location_gradient,
            a_precision_gradient,
            None,
            None,
            None,
            None,
        )


def counted_epsilon_ztc_field_statistics(
    *,
    a_estimate,
    b_estimate,
    a_field_on_b_execution,
    a_target: torch.Tensor,
    a_document_ids: torch.Tensor,
    a_scale_ids: torch.Tensor,
    a_ordinals: torch.Tensor,
    a_logical_row_count: torch.Tensor,
    b_target: torch.Tensor,
    b_document_ids: torch.Tensor,
    b_scale_ids: torch.Tensor,
    b_ordinals: torch.Tensor,
    b_logical_row_count: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
    scale_count: int,
    log_epsilon: torch.Tensor,
    workspace: CountedEpsilonZTCFieldLossWorkspace,
) -> torch.Tensor:
    """Reduce the exact B target and A←B distillation without row masks."""

    return _CountedEpsilonZTCFieldStatistics.apply(
        a_estimate.program.field.log_critical_epsilon,
        a_estimate.program.field.precision,
        a_estimate.field.log_critical_epsilon,
        a_estimate.field.precision,
        a_target,
        a_document_ids,
        a_scale_ids,
        a_ordinals,
        a_logical_row_count,
        b_estimate.program.field.log_critical_epsilon,
        b_estimate.program.field.precision,
        b_estimate.field.log_critical_epsilon,
        b_estimate.field.precision,
        b_target,
        b_document_ids,
        b_scale_ids,
        b_ordinals,
        b_logical_row_count,
        a_field_on_b_execution.log_critical_epsilon,
        a_field_on_b_execution.precision,
        coefficient_layout_geometry,
        scale_count,
        log_epsilon,
        workspace,
    )


__all__ = [
    "CountedEpsilonZTCFieldLossWorkspace",
    "allocate_counted_epsilon_ztc_field_loss_workspace",
    "counted_epsilon_ztc_field_statistics",
]
