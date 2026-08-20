"""Quantized sparse-H3 warmup objectives and factorized role updates."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch

from codec.factorized_noise_task_gradient import (
    ChartTrustStep,
    ControlVariateState,
    FactorizedMatrixGeometry,
    TaskCoverBasis,
    chart_trust_region_step,
    factorized_matrix_geometry,
    predictable_control_variate,
)
from codec.minimax_h3_task import H3TaskProgram


class H3WarmupObjectives(NamedTuple):
    """Whole-behavior losses used before masked-trajectory recovery."""

    total: torch.Tensor
    central_value: torch.Tensor
    retained_jvp: torch.Tensor
    dispersion: torch.Tensor
    route_imitation: torch.Tensor
    indexer_shadow: torch.Tensor


class H3FactorizedRoleState(NamedTuple):
    """Past-only control and chartwise Kronecker sufficient statistics."""

    control: ControlVariateState
    output_factor_sum: torch.Tensor
    input_factor_sum: torch.Tensor
    chart_mass: torch.Tensor

    @staticmethod
    def allocate(
        basis_width: int,
        output_width: int,
        input_width: int,
        chart_count: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "H3FactorizedRoleState":
        return H3FactorizedRoleState(
            control=ControlVariateState.allocate(
                basis_width,
                output_width * input_width,
                device=device,
                dtype=dtype,
            ),
            output_factor_sum=torch.zeros(
                chart_count,
                output_width,
                output_width,
                device=device,
                dtype=dtype,
            ),
            input_factor_sum=torch.zeros(
                chart_count,
                input_width,
                input_width,
                device=device,
                dtype=dtype,
            ),
            chart_mass=torch.zeros(chart_count, device=device, dtype=dtype),
        )


class H3FactorizedRoleStep(NamedTuple):
    """One retained role direction, next statistics, and admission evidence."""

    direction: torch.Tensor
    state: H3FactorizedRoleState
    batch_geometry: FactorizedMatrixGeometry
    trust: ChartTrustStep
    output_spectrum: torch.Tensor
    input_spectrum: torch.Tensor


class H3PackedMasterUpdate(NamedTuple):
    """Updated FP32 master and its construction-selected packed shadows."""

    master: torch.Tensor
    packed: object


def bonferroni_confidence_radii(
    standard_error: torch.Tensor,
    family_delta: torch.Tensor,
) -> torch.Tensor:
    """Allocate one declared familywise error budget across all chart rows."""

    row_count = torch.tensor(
        float(standard_error.numel()),
        device=standard_error.device,
        dtype=standard_error.dtype,
    )
    tail = family_delta / (2.0 * row_count)
    normal = torch.distributions.Normal(
        torch.zeros((), device=standard_error.device, dtype=standard_error.dtype),
        torch.ones((), device=standard_error.device, dtype=standard_error.dtype),
    )
    quantile = normal.icdf(1.0 - tail)
    return quantile * standard_error


def _congruence_batch(
    tangent_map: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    left = torch.linalg.solve(
        tangent_map.transpose(0, 1),
        values,
    )
    return torch.linalg.solve(
        tangent_map.transpose(0, 1),
        left.transpose(-1, -2),
    ).transpose(-1, -2)


def transport_h3_factorized_role_state(
    output_tangent_map: torch.Tensor,
    input_tangent_map: torch.Tensor,
    state: H3FactorizedRoleState,
) -> H3FactorizedRoleState:
    """Move every retained optimizer statistic under one declared regauge."""

    basis_width = state.control.coefficients.shape[0]
    output_width = output_tangent_map.shape[0]
    input_width = input_tangent_map.shape[0]

    def transport_rows(rows: torch.Tensor) -> torch.Tensor:
        matrices = rows.reshape(basis_width, output_width, input_width)
        left = torch.linalg.solve(
            output_tangent_map.transpose(0, 1),
            matrices,
        )
        transported = torch.linalg.solve(
            input_tangent_map.transpose(0, 1),
            left.transpose(-1, -2),
        ).transpose(-1, -2)
        return transported.reshape(basis_width, -1)

    return H3FactorizedRoleState(
        control=ControlVariateState(
            coefficients=transport_rows(state.control.coefficients),
            normal_matrix=state.control.normal_matrix,
            normal_cross=transport_rows(state.control.normal_cross),
            observation_mass=state.control.observation_mass,
        ),
        output_factor_sum=_congruence_batch(
            output_tangent_map,
            state.output_factor_sum,
        ),
        input_factor_sum=_congruence_batch(
            input_tangent_map,
            state.input_factor_sum,
        ),
        chart_mass=state.chart_mass,
    )


def retained_matrix_gradient_rows(
    input_rows: torch.Tensor,
    output_cotangents: torch.Tensor,
    input_projection: torch.Tensor,
    output_projection: torch.Tensor,
) -> torch.Tensor:
    """Capture exact per-draw matrix gradients after fixed retained projections."""

    retained_input = input_rows @ input_projection
    retained_output = output_cotangents @ output_projection
    return torch.einsum("no,ni->noi", retained_output, retained_input)


def lift_retained_matrix_direction(
    retained_direction: torch.Tensor,
    input_projection: torch.Tensor,
    output_projection: torch.Tensor,
) -> torch.Tensor:
    """Lift one retained matrix tangent back to its semantic master tensor."""

    return output_projection @ retained_direction @ input_projection.transpose(0, 1)


def h3_retained_behavior_objective(
    student_value: torch.Tensor,
    teacher_value: torch.Tensor,
    student_jvp: torch.Tensor,
    teacher_jvp: torch.Tensor,
    student_perturbation: torch.Tensor,
    teacher_perturbation: torch.Tensor,
    route_logits: torch.Tensor,
    route_utility: torch.Tensor,
    indexer_shadow_objective: torch.Tensor,
    value_projection: torch.Tensor,
    tangent_projection: torch.Tensor,
    value_weight: torch.Tensor,
    jvp_weight: torch.Tensor,
    dispersion_weight: torch.Tensor,
    route_weight: torch.Tensor,
    indexer_weight: torch.Tensor,
    dispersion_slack: torch.Tensor,
) -> H3WarmupObjectives:
    """Match central behavior and tangent geometry without layer activation MSE."""

    value_delta = (student_value - teacher_value) @ value_projection
    tangent_delta = torch.einsum(
        "...h,hr->...r",
        student_jvp - teacher_jvp,
        tangent_projection,
    )
    central_value = value_delta.float().square().mean()
    retained_jvp = tangent_delta.float().square().mean()
    student_dispersion = torch.einsum(
        "...h,hr->...r",
        student_perturbation,
        tangent_projection,
    ).float().square().sum(dim=-1)
    teacher_dispersion = torch.einsum(
        "...h,hr->...r",
        teacher_perturbation,
        tangent_projection,
    ).float().square().sum(dim=-1)
    dispersion = (
        student_dispersion - teacher_dispersion - dispersion_slack
    ).clamp_min(0.0).mean()
    utility_distribution = route_utility.clamp_min(0.0)
    utility_distribution = utility_distribution / utility_distribution.sum(
        dim=-1,
        keepdim=True,
    ).clamp_min(torch.finfo(utility_distribution.dtype).tiny)
    route_imitation = -(
        utility_distribution * torch.log_softmax(route_logits.float(), dim=-1)
    ).sum(dim=-1).mean()
    total = (
        value_weight * central_value
        + jvp_weight * retained_jvp
        + dispersion_weight * dispersion
        + route_weight * route_imitation
        + indexer_weight * indexer_shadow_objective
    )
    return H3WarmupObjectives(
        total,
        central_value,
        retained_jvp,
        dispersion,
        route_imitation,
        indexer_shadow_objective,
    )


def marchenko_pastur_spike_shrinkage(
    eigenvalues: torch.Tensor,
    noise_variance: torch.Tensor,
    aspect_ratio: torch.Tensor,
) -> torch.Tensor:
    """Invert the spiked-covariance sample map above the MP bulk edge.

    Bulk eigenvalues are replaced by the declared isotropic noise floor.
    Outliers use the positive population-spike inverse of
    ``y = x * (1 + gamma / (x - 1))``.
    """

    normalized = eigenvalues / noise_variance.clamp_min(
        torch.finfo(eigenvalues.dtype).tiny
    )
    edge = (1.0 + aspect_ratio.sqrt()).square()
    center = normalized + 1.0 - aspect_ratio
    discriminant = (center.square() - 4.0 * normalized).clamp_min(0.0)
    population = 0.5 * (center + discriminant.sqrt())
    return noise_variance * torch.where(
        normalized > edge,
        population,
        torch.ones_like(population),
    )


def _past_factor_axes(
    factor_sum: torch.Tensor,
    chart_mass: torch.Tensor,
    target_chart_mass: torch.Tensor,
    damping: torch.Tensor,
    noise_variance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = factor_sum / chart_mass[:, None, None].clamp_min(
        torch.finfo(factor_sum.dtype).tiny
    )
    aggregate = torch.einsum("c,cij->ij", target_chart_mass, normalized)
    aggregate = 0.5 * (aggregate + aggregate.transpose(0, 1))
    eigenvalues, axes = torch.linalg.eigh(aggregate)
    effective_samples = chart_mass.sum().clamp_min(1.0)
    aspect_ratio = torch.tensor(
        float(aggregate.shape[0]),
        device=aggregate.device,
        dtype=aggregate.dtype,
    ) / effective_samples
    shrunk = marchenko_pastur_spike_shrinkage(
        eigenvalues.clamp_min(0.0),
        noise_variance,
        aspect_ratio,
    )
    return axes, shrunk + damping


def _kronecker_inverse(
    matrix: torch.Tensor,
    output_axes: torch.Tensor,
    output_spectrum: torch.Tensor,
    input_axes: torch.Tensor,
    input_spectrum: torch.Tensor,
) -> torch.Tensor:
    rotated = output_axes.transpose(0, 1) @ matrix @ input_axes
    solved = rotated / (
        output_spectrum[:, None] * input_spectrum[None, :]
    )
    return output_axes @ solved @ input_axes.transpose(0, 1)


def factorized_h3_role_step(
    matrix_gradient_rows: torch.Tensor,
    input_rows: torch.Tensor,
    output_cotangents: torch.Tensor,
    task_rows: torch.Tensor,
    fit_mass: torch.Tensor,
    state: H3FactorizedRoleState,
    task: H3TaskProgram,
    input_projection: torch.Tensor,
    output_projection: torch.Tensor,
    constraint_rows: torch.Tensor,
    quadratic_factors: torch.Tensor,
    tolerances: torch.Tensor,
    confidence_radii: torch.Tensor,
    ridge: torch.Tensor,
    damping: torch.Tensor,
    noise_variance: torch.Tensor,
) -> H3FactorizedRoleStep:
    """Compose all five formal tensor programs for one semantic matrix role."""

    selected_basis = TaskCoverBasis(
        values=task.cover.values.index_select(0, task_rows),
        target_mean=task.cover.target_mean,
        chart_values=task.cover.chart_values.index_select(0, task_rows),
    )
    control = predictable_control_variate(
        matrix_gradient_rows,
        task.importance_ratio.index_select(0, task_rows),
        selected_basis,
        state.control,
        fit_mass,
        ridge,
    )
    batch_geometry = factorized_matrix_geometry(
        input_rows,
        output_cotangents,
        selected_basis.chart_values * fit_mass[:, None],
        input_projection,
        output_projection,
    )
    target_chart_mass = torch.einsum(
        "n,nc->c",
        task.target_mass,
        task.cover.chart_values,
    )
    target_chart_mass = target_chart_mass / target_chart_mass.sum().clamp_min(
        torch.finfo(target_chart_mass.dtype).tiny
    )
    output_axes, output_spectrum = _past_factor_axes(
        state.output_factor_sum,
        state.chart_mass,
        target_chart_mass,
        damping,
        noise_variance,
    )
    input_axes, input_spectrum = _past_factor_axes(
        state.input_factor_sum,
        state.chart_mass,
        target_chart_mass,
        damping,
        noise_variance,
    )
    unconstrained = -_kronecker_inverse(
        control.gradient,
        output_axes,
        output_spectrum,
        input_axes,
        input_spectrum,
    )
    solved_constraint_rows = torch.stack(
        tuple(
            _kronecker_inverse(
                row.reshape_as(unconstrained),
                output_axes,
                output_spectrum,
                input_axes,
                input_spectrum,
            ).reshape(-1)
            for row in constraint_rows
        ),
        dim=0,
    )
    trust = chart_trust_region_step(
        unconstrained,
        constraint_rows,
        solved_constraint_rows,
        quadratic_factors,
        tolerances,
        confidence_radii,
    )
    next_state = H3FactorizedRoleState(
        control=control.state,
        output_factor_sum=(
            state.output_factor_sum
            + batch_geometry.output_factors * batch_geometry.chart_mass[:, None, None]
        ),
        input_factor_sum=(
            state.input_factor_sum
            + batch_geometry.input_factors * batch_geometry.chart_mass[:, None, None]
        ),
        chart_mass=state.chart_mass + batch_geometry.chart_mass,
    )
    return H3FactorizedRoleStep(
        trust.update,
        next_state,
        batch_geometry,
        trust,
        output_spectrum,
        input_spectrum,
    )


def apply_h3_master_update(
    master: torch.Tensor,
    direction: torch.Tensor,
    learning_rate: torch.Tensor,
    pack_operation: Callable[[torch.Tensor], object],
) -> H3PackedMasterUpdate:
    """Mutate the FP32 master once, then publish both packed training shadows."""

    with torch.no_grad():
        master.add_(learning_rate * direction)
    return H3PackedMasterUpdate(master, pack_operation(master))


__all__ = [
    "H3FactorizedRoleState",
    "H3FactorizedRoleStep",
    "H3PackedMasterUpdate",
    "H3WarmupObjectives",
    "apply_h3_master_update",
    "bonferroni_confidence_radii",
    "factorized_h3_role_step",
    "h3_retained_behavior_objective",
    "marchenko_pastur_spike_shrinkage",
    "lift_retained_matrix_direction",
    "retained_matrix_gradient_rows",
    "transport_h3_factorized_role_state",
]
