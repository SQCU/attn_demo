"""Single-authority task algebra for MiniMax-H3 transplantation.

The task constructor resolves schedule semantics into tensors.  Model and
trainer programs consume those tensors directly; they never infer a schedule,
prediction convention, or modality normalization from runtime values.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.factorized_noise_task_gradient import TaskCoverBasis, task_cover_basis


class H3TaskProgram(NamedTuple):
    """Finite schedule and target/proposal measures for one trainer program."""

    log_snr: torch.Tensor
    alpha: torch.Tensor
    sigma: torch.Tensor
    teacher_state_to_clean: torch.Tensor
    teacher_prediction_to_clean: torch.Tensor
    target_mass: torch.Tensor
    proposal_mass: torch.Tensor
    importance_ratio: torch.Tensor
    modality_ids: torch.Tensor
    categorical_basis: torch.Tensor
    cover: TaskCoverBasis
    timestep_features: torch.Tensor


class H3DiagonalScaleContract(NamedTuple):
    """One fixed mean/diagonal-variance authority for every latent modality."""

    clean_mean: torch.Tensor
    clean_variance: torch.Tensor


class H3NormalizedPoint(NamedTuple):
    """Student input, normalized residual target, and reconstruction factors."""

    model_input: torch.Tensor
    target: torch.Tensor
    centered_state: torch.Tensor
    skip: torch.Tensor
    residual_scale: torch.Tensor


def h3_condition_indices(
    timestep_indices: torch.Tensor,
    modality_ids: torch.Tensor,
) -> torch.Tensor:
    """Map timestep rows and H3's three modalities into one condition base."""

    return timestep_indices.to(torch.int64) * 3 + modality_ids.to(torch.int64)


def construct_h3_task_program(
    log_snr: torch.Tensor,
    alpha: torch.Tensor,
    sigma: torch.Tensor,
    teacher_state_to_clean: torch.Tensor,
    teacher_prediction_to_clean: torch.Tensor,
    target_mass: torch.Tensor,
    proposal_mass: torch.Tensor,
    modality_ids: torch.Tensor,
    categorical_basis: torch.Tensor,
    chart_centers: torch.Tensor,
    chart_widths: torch.Tensor,
    frequencies: torch.Tensor,
) -> H3TaskProgram:
    """Construct every schedule-dependent operand before model execution.

    The two teacher conversion coefficients declare the scheduler identity

        x0 = state_to_clean * x_t + prediction_to_clean * teacher_prediction.

    They are derived by the caller from the selected H3 scheduler rather than
    guessed from a generic epsilon/velocity convention.
    """

    normalized_target = target_mass / target_mass.sum().clamp_min(
        torch.finfo(target_mass.dtype).tiny
    )
    normalized_proposal = proposal_mass / proposal_mass.sum().clamp_min(
        torch.finfo(proposal_mass.dtype).tiny
    )
    cover = task_cover_basis(
        log_snr,
        chart_centers,
        chart_widths,
        frequencies,
        categorical_basis,
        normalized_target,
    )
    phase = log_snr[:, None] * frequencies[None, :]
    timestep_features = torch.cat((torch.sin(phase), torch.cos(phase)), dim=1)
    return H3TaskProgram(
        log_snr=log_snr,
        alpha=alpha,
        sigma=sigma,
        teacher_state_to_clean=teacher_state_to_clean,
        teacher_prediction_to_clean=teacher_prediction_to_clean,
        target_mass=normalized_target,
        proposal_mass=normalized_proposal,
        importance_ratio=normalized_target
        / normalized_proposal.clamp_min(torch.finfo(normalized_proposal.dtype).tiny),
        modality_ids=modality_ids,
        categorical_basis=categorical_basis,
        cover=cover,
        timestep_features=timestep_features,
    )


def normalize_h3_flow_point(
    noisy_state: torch.Tensor,
    clean_state: torch.Tensor,
    alpha: torch.Tensor,
    sigma: torch.Tensor,
    modality_ids: torch.Tensor,
    scale_contract: H3DiagonalScaleContract,
) -> H3NormalizedPoint:
    """Apply the diagonal EDM-like boundary transform without changing shape."""

    mean = scale_contract.clean_mean.index_select(0, modality_ids)
    variance = scale_contract.clean_variance.index_select(0, modality_ids)
    alpha_rows = alpha.reshape(-1, *([1] * (noisy_state.ndim - 1)))
    sigma_rows = sigma.reshape(-1, *([1] * (noisy_state.ndim - 1)))
    centered_state = noisy_state - alpha_rows * mean
    covariance = alpha_rows.square() * variance + sigma_rows.square()
    input_scale = covariance.rsqrt()
    skip = alpha_rows * variance / covariance
    residual_variance = sigma_rows.square() * variance / covariance
    residual_scale = residual_variance.clamp_min(
        torch.finfo(residual_variance.dtype).tiny
    ).sqrt()
    clean_residual = clean_state - mean - skip * centered_state
    return H3NormalizedPoint(
        model_input=input_scale * centered_state,
        target=clean_residual / residual_scale,
        centered_state=centered_state,
        skip=skip,
        residual_scale=residual_scale,
    )


def teacher_prediction_to_student_target(
    noisy_state: torch.Tensor,
    teacher_prediction: torch.Tensor,
    task_rows: torch.Tensor,
    modality_ids: torch.Tensor,
    task: H3TaskProgram,
    scale_contract: H3DiagonalScaleContract,
) -> H3NormalizedPoint:
    """Convert the frozen teacher's native prediction into student coordinates."""

    state_scale = task.teacher_state_to_clean.index_select(0, task_rows)
    prediction_scale = task.teacher_prediction_to_clean.index_select(0, task_rows)
    broadcast_shape = (-1, *([1] * (noisy_state.ndim - 1)))
    clean = (
        state_scale.reshape(broadcast_shape) * noisy_state
        + prediction_scale.reshape(broadcast_shape) * teacher_prediction
    )
    return normalize_h3_flow_point(
        noisy_state,
        clean,
        task.alpha.index_select(0, task_rows),
        task.sigma.index_select(0, task_rows),
        modality_ids,
        scale_contract,
    )


def reconstruct_h3_clean_state(
    normalized_prediction: torch.Tensor,
    point: H3NormalizedPoint,
    modality_ids: torch.Tensor,
    scale_contract: H3DiagonalScaleContract,
) -> torch.Tensor:
    """Return the teacher-space clean latent represented by a student output."""

    mean = scale_contract.clean_mean.index_select(0, modality_ids)
    return (
        mean
        + point.skip * point.centered_state
        + point.residual_scale * normalized_prediction
    )


__all__ = [
    "H3DiagonalScaleContract",
    "H3NormalizedPoint",
    "H3TaskProgram",
    "construct_h3_task_program",
    "h3_condition_indices",
    "normalize_h3_flow_point",
    "reconstruct_h3_clean_state",
    "teacher_prediction_to_student_target",
]
