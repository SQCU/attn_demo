"""Tensor algebra for factorized noise-task gradient optimization.

The five public functions are deliberately below trainer policy. A trainer
authors their operands and call order once; none of them discovers tasks,
parameter roles, schedules, or execution phases from observed values.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class TaskCoverBasis(NamedTuple):
    """One finite task cover and its exact target-measure first moment."""

    values: torch.Tensor
    target_mean: torch.Tensor
    chart_values: torch.Tensor


class ControlVariateState(NamedTuple):
    """Predictable coefficients and past-only least-squares statistics."""

    coefficients: torch.Tensor
    normal_matrix: torch.Tensor
    normal_cross: torch.Tensor
    observation_mass: torch.Tensor

    @staticmethod
    def allocate(
        basis_width: int,
        gradient_width: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "ControlVariateState":
        return ControlVariateState(
            coefficients=torch.zeros(
                basis_width,
                gradient_width,
                device=device,
                dtype=dtype,
            ),
            normal_matrix=torch.zeros(
                basis_width,
                basis_width,
                device=device,
                dtype=dtype,
            ),
            normal_cross=torch.zeros(
                basis_width,
                gradient_width,
                device=device,
                dtype=dtype,
            ),
            observation_mass=torch.zeros((), device=device, dtype=dtype),
        )


class ControlVariateStep(NamedTuple):
    """Current unbiased estimate plus state usable only by later draws."""

    gradient: torch.Tensor
    residual_rows: torch.Tensor
    state: ControlVariateState


class FactorizedMatrixGeometry(NamedTuple):
    """Chart-local Kronecker factors and neutral common-axis measurements."""

    chart_mass: torch.Tensor
    output_factors: torch.Tensor
    input_factors: torch.Tensor
    output_axes: torch.Tensor
    input_axes: torch.Tensor
    output_spectra: torch.Tensor
    input_spectra: torch.Tensor
    output_joint_diagonal_residual: torch.Tensor
    input_joint_diagonal_residual: torch.Tensor


class QuotientStatistics(NamedTuple):
    """Gradient-covector statistics expressed in one quotient chart."""

    momentum: torch.Tensor
    covariance: torch.Tensor
    metric: torch.Tensor


class ChartTrustStep(NamedTuple):
    """A fixed-program chart projection and its simultaneous certificate."""

    update: torch.Tensor
    dual_multipliers: torch.Tensor
    global_scale: torch.Tensor
    chart_values: torch.Tensor
    feasible_at_zero: torch.Tensor


def task_cover_basis(
    log_snr: torch.Tensor,
    chart_centers: torch.Tensor,
    chart_widths: torch.Tensor,
    frequencies: torch.Tensor,
    categorical_basis: torch.Tensor,
    target_mass: torch.Tensor,
) -> TaskCoverBasis:
    """Evaluate a partition-of-unity task cover and its target mean.

    target_mass is the semantic target measure on this finite schedule, not its
    Monte Carlo proposal. categorical_basis is authored by the task scheduler
    and may contain modality, route, phase, or archive columns.
    """

    coordinate = log_snr.reshape(-1)
    distance = (
        coordinate[:, None] - chart_centers[None, :]
    ).abs() / chart_widths[None, :]
    unnormalized_charts = (1.0 - distance).clamp_min(0.0)
    chart_values = unnormalized_charts / unnormalized_charts.sum(
        dim=1,
        keepdim=True,
    ).clamp_min(torch.finfo(unnormalized_charts.dtype).tiny)
    phase = coordinate[:, None] * frequencies[None, :]
    values = torch.cat(
        (
            torch.ones_like(coordinate[:, None]),
            chart_values,
            torch.sin(phase),
            torch.cos(phase),
            categorical_basis,
        ),
        dim=1,
    )
    normalized_mass = target_mass / target_mass.sum().clamp_min(
        torch.finfo(target_mass.dtype).tiny
    )
    return TaskCoverBasis(
        values=values,
        target_mean=normalized_mass @ values,
        chart_values=chart_values,
    )


def predictable_control_variate(
    gradient_rows: torch.Tensor,
    importance_ratio: torch.Tensor,
    basis: TaskCoverBasis,
    state: ControlVariateState,
    fit_mass: torch.Tensor,
    ridge: torch.Tensor,
) -> ControlVariateStep:
    """Remove a past-predictable task field without changing the mean.

    The current estimate uses state.coefficients before current normal
    equations are accumulated. The returned coefficients may therefore be
    used by the next draw, never retroactively by this one.
    """

    row_count = gradient_rows.shape[0]
    flattened = gradient_rows.reshape(row_count, -1)
    prediction = basis.values @ state.coefficients
    residual = flattened - prediction
    gradient = (
        (importance_ratio[:, None] * residual).mean(dim=0)
        + basis.target_mean @ state.coefficients
    )
    weighted_basis = fit_mass[:, None] * basis.values
    normal_matrix = (
        state.normal_matrix + basis.values.transpose(0, 1) @ weighted_basis
    )
    normal_cross = (
        state.normal_cross + weighted_basis.transpose(0, 1) @ flattened
    )
    regularized = normal_matrix + ridge * torch.eye(
        normal_matrix.shape[0],
        device=normal_matrix.device,
        dtype=normal_matrix.dtype,
    )
    next_coefficients = torch.linalg.solve(regularized, normal_cross)
    return ControlVariateStep(
        gradient=gradient.reshape(gradient_rows.shape[1:]),
        residual_rows=residual.reshape_as(gradient_rows),
        state=ControlVariateState(
            coefficients=next_coefficients,
            normal_matrix=normal_matrix,
            normal_cross=normal_cross,
            observation_mass=state.observation_mass + fit_mass.sum(),
        ),
    )


def factorized_matrix_geometry(
    input_rows: torch.Tensor,
    output_cotangents: torch.Tensor,
    chart_values: torch.Tensor,
    input_projection: torch.Tensor,
    output_projection: torch.Tensor,
) -> FactorizedMatrixGeometry:
    """Form conditional Kronecker factors and measure common-axis failure.

    The caller-authored projections keep both factor sides in retained,
    accelerator-affordable coordinates. Diagonalizing the mass-weighted
    aggregate does not assume that full CPC holds. The returned off-diagonal
    energy is the neutral, band-wise rejection statistic for that candidate
    common basis.
    """

    input_sketch = input_rows @ input_projection
    output_sketch = output_cotangents @ output_projection
    chart_mass = chart_values.sum(dim=0).clamp_min(
        torch.finfo(chart_values.dtype).tiny
    )
    output_factors = torch.einsum(
        "nc,no,np->cop",
        chart_values,
        output_sketch,
        output_sketch,
    ) / chart_mass[:, None, None]
    input_factors = torch.einsum(
        "nc,ni,nj->cij",
        chart_values,
        input_sketch,
        input_sketch,
    ) / chart_mass[:, None, None]
    normalized_mass = chart_mass / chart_mass.sum()
    output_aggregate = torch.einsum(
        "c,cop->op",
        normalized_mass,
        output_factors,
    )
    input_aggregate = torch.einsum(
        "c,cij->ij",
        normalized_mass,
        input_factors,
    )
    _, output_axes = torch.linalg.eigh(output_aggregate)
    _, input_axes = torch.linalg.eigh(input_aggregate)
    output_axes = output_axes.flip(dims=(1,))
    input_axes = input_axes.flip(dims=(1,))
    output_in_basis = torch.einsum(
        "oa,cop,pb->cab",
        output_axes,
        output_factors,
        output_axes,
    )
    input_in_basis = torch.einsum(
        "ia,cij,jb->cab",
        input_axes,
        input_factors,
        input_axes,
    )
    output_spectra = torch.diagonal(output_in_basis, dim1=1, dim2=2)
    input_spectra = torch.diagonal(input_in_basis, dim1=1, dim2=2)
    output_off_diagonal = output_in_basis - torch.diag_embed(output_spectra)
    input_off_diagonal = input_in_basis - torch.diag_embed(input_spectra)
    output_residual = output_off_diagonal.square().sum(
        dim=(1, 2)
    ).sqrt() / output_in_basis.square().sum(dim=(1, 2)).sqrt().clamp_min(
        torch.finfo(output_in_basis.dtype).tiny
    )
    input_residual = input_off_diagonal.square().sum(
        dim=(1, 2)
    ).sqrt() / input_in_basis.square().sum(dim=(1, 2)).sqrt().clamp_min(
        torch.finfo(input_in_basis.dtype).tiny
    )
    return FactorizedMatrixGeometry(
        chart_mass=chart_mass,
        output_factors=output_factors,
        input_factors=input_factors,
        output_axes=output_axes,
        input_axes=input_axes,
        output_spectra=output_spectra,
        input_spectra=input_spectra,
        output_joint_diagonal_residual=output_residual,
        input_joint_diagonal_residual=input_residual,
    )


def transport_quotient_statistics(
    tangent_map: torch.Tensor,
    statistics: QuotientStatistics,
) -> QuotientStatistics:
    """Transport gradient covectors and their quadratic forms under a regauge."""

    inverse_transpose_momentum = torch.linalg.solve(
        tangent_map.transpose(0, 1),
        statistics.momentum.reshape(tangent_map.shape[0], -1),
    ).reshape_as(statistics.momentum)

    def congruence(value: torch.Tensor) -> torch.Tensor:
        left = torch.linalg.solve(tangent_map.transpose(0, 1), value)
        return torch.linalg.solve(
            tangent_map.transpose(0, 1),
            left.transpose(0, 1),
        ).transpose(0, 1)

    return QuotientStatistics(
        momentum=inverse_transpose_momentum,
        covariance=congruence(statistics.covariance),
        metric=congruence(statistics.metric),
    )


def chart_trust_region_step(
    unconstrained_update: torch.Tensor,
    constraint_rows: torch.Tensor,
    metric_solved_constraint_rows: torch.Tensor,
    quadratic_factors: torch.Tensor,
    tolerances: torch.Tensor,
    confidence_radii: torch.Tensor,
) -> ChartTrustStep:
    """Project through all chart bounds with one fixed eight-step dual program.

    The dual handles the retained linear chart rows. An analytic global scale
    then certifies every supplied low-rank quadratic bound, so an approximate
    dual solve cannot violate the final chart contract.
    """

    update_shape = unconstrained_update.shape
    flattened = unconstrained_update.reshape(-1)
    raw_gram = constraint_rows @ metric_solved_constraint_rows.transpose(0, 1)
    gram = 0.5 * (raw_gram + raw_gram.transpose(0, 1))
    budget = tolerances - confidence_radii
    violation = constraint_rows @ flattened - budget
    spectral_radius = torch.linalg.eigvalsh(gram).amax().clamp_min(
        torch.finfo(gram.dtype).tiny
    )
    dual_step = spectral_radius.reciprocal()
    multipliers = torch.zeros_like(tolerances)
    for _iteration in range(8):
        dual_gradient = gram @ multipliers - violation
        multipliers = (multipliers - dual_step * dual_gradient).clamp_min(0.0)
    projected = (
        flattened
        - metric_solved_constraint_rows.transpose(0, 1) @ multipliers
    )
    linear = constraint_rows @ projected
    quadratic_coordinates = torch.einsum(
        "crd,d->cr",
        quadratic_factors,
        projected,
    )
    curvature = quadratic_coordinates.square().sum(dim=1)
    discriminant = (
        linear.square() + 2.0 * curvature * budget
    ).clamp_min(0.0)
    quadratic_root = (
        -linear + discriminant.sqrt()
    ) / curvature.clamp_min(torch.finfo(curvature.dtype).tiny)
    linear_root = torch.where(
        linear > 0.0,
        budget / linear.clamp_min(torch.finfo(linear.dtype).tiny),
        torch.ones_like(linear),
    )
    roots = torch.where(
        curvature > torch.finfo(curvature.dtype).tiny,
        quadratic_root,
        linear_root,
    ).clamp(0.0, 1.0)
    feasible_at_zero = confidence_radii <= tolerances
    global_scale = roots.amin() * feasible_at_zero.all().to(roots.dtype)
    update = global_scale * projected
    chart_values = (
        global_scale * linear
        + 0.5 * global_scale.square() * curvature
        + confidence_radii
    )
    return ChartTrustStep(
        update=update.reshape(update_shape),
        dual_multipliers=multipliers,
        global_scale=global_scale,
        chart_values=chart_values,
        feasible_at_zero=feasible_at_zero,
    )


__all__ = [
    "ChartTrustStep",
    "ControlVariateState",
    "ControlVariateStep",
    "FactorizedMatrixGeometry",
    "QuotientStatistics",
    "TaskCoverBasis",
    "chart_trust_region_step",
    "factorized_matrix_geometry",
    "predictable_control_variate",
    "task_cover_basis",
    "transport_quotient_statistics",
]
