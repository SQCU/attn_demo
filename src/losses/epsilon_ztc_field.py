"""Sampled supervision for literal continuous epsilon/ZTC fields."""

from typing import NamedTuple

import torch
import torch.nn.functional as functional


class EpsilonZTCFieldLosses(NamedTuple):
    total: torch.Tensor
    b_target_nll: torch.Tensor
    a_distillation_nll: torch.Tensor
    a_target_nll: torch.Tensor
    b_accuracy: torch.Tensor
    a_accuracy: torch.Tensor
    b_unquantized_accuracy: torch.Tensor
    a_unquantized_accuracy: torch.Tensor
    b_location_mae: torch.Tensor
    a_b_location_mae: torch.Tensor
    rvq_fit_loss: torch.Tensor
    b_rvq_entropy_bits_per_document: torch.Tensor
    a_rvq_entropy_bits_per_document: torch.Tensor
    b_rvq_active_stages_per_document: torch.Tensor
    a_rvq_active_stages_per_document: torch.Tensor
    log_epsilon: torch.Tensor
    b_accuracy_by_epsilon: torch.Tensor
    a_accuracy_by_epsilon: torch.Tensor


def epsilon_ztc_log_epsilon_schedule(
    anchor_epsilons: tuple[float, ...],
    *,
    continuous_samples: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return every historical anchor plus fresh log-uniform coordinates."""

    anchors = torch.tensor(
        anchor_epsilons,
        dtype=torch.float32,
        device=device,
    ).log()
    return sample_epsilon_ztc_log_epsilon_schedule(
        anchors,
        continuous_samples=continuous_samples,
        generator=generator,
    )


def sample_epsilon_ztc_log_epsilon_schedule(
    log_anchors: torch.Tensor,
    *,
    continuous_samples: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Append fresh log-uniform coordinates to resident log anchors."""

    if continuous_samples <= 0:
        return log_anchors
    draws = torch.rand(
        continuous_samples,
        dtype=torch.float32,
        device=log_anchors.device,
        generator=generator,
    )
    continuous = log_anchors[0] + draws * (
        log_anchors[-1] - log_anchors[0]
    )
    return torch.cat((log_anchors, continuous))


def _weighted_mean(values: torch.Tensor, validity: torch.Tensor) -> torch.Tensor:
    weights = validity.to(values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    return (values * weights).sum() / weights.expand_as(values).sum().clamp_min(1)


def epsilon_ztc_field_objective(
    b_target_nll: torch.Tensor,
    a_distillation_nll: torch.Tensor,
    rvq_fit_loss: torch.Tensor,
    *,
    b_target_weight: float,
    a_distillation_weight: float,
    rvq_fit_weight: float,
) -> torch.Tensor:
    """Compose the one field objective shared by dense and counted carriers."""

    return (
        float(b_target_weight) * b_target_nll
        + float(a_distillation_weight) * a_distillation_nll
        + float(rvq_fit_weight) * rvq_fit_loss
    )


def epsilon_ztc_field_losses(
    a_estimate,
    b_estimate,
    targets,
    log_epsilon: torch.Tensor,
    *,
    b_target_weight: float,
    a_distillation_weight: float,
    rvq_fit_weight: float,
    accumulation_dtype: torch.dtype = torch.float32,
) -> EpsilonZTCFieldLosses:
    """Supervise B from targets and distill B into pre-encoder A."""

    exact = targets.log_critical_epsilon[:, None, :].gt(
        log_epsilon[None, :, None]
    ).to(accumulation_dtype)
    valid = targets.validity[:, None, :]
    b_logits = b_estimate.program.field.logits(log_epsilon).to(
        accumulation_dtype
    )
    a_logits = a_estimate.program.field.logits(log_epsilon).to(
        accumulation_dtype
    )
    b_unquantized_logits = b_estimate.field.logits(
        log_epsilon
    ).to(accumulation_dtype)
    a_unquantized_logits = a_estimate.field.logits(
        log_epsilon
    ).to(accumulation_dtype)
    b_events = functional.binary_cross_entropy_with_logits(
        b_logits,
        exact,
        reduction="none",
    )
    b_target_nll = _weighted_mean(b_events, valid)
    b_probability = b_logits.detach().sigmoid()
    distillation_events = functional.binary_cross_entropy_with_logits(
        a_logits,
        b_probability,
        reduction="none",
    )
    a_distillation_nll = _weighted_mean(
        distillation_events,
        valid,
    )
    a_target_nll = _weighted_mean(
        functional.binary_cross_entropy_with_logits(
            a_logits,
            exact,
            reduction="none",
        ),
        valid,
    )
    b_correct = b_logits.ge(0).eq(exact.bool()).to(
        accumulation_dtype
    )
    a_correct = a_logits.ge(0).eq(exact.bool()).to(
        accumulation_dtype
    )
    b_unquantized_correct = b_unquantized_logits.ge(0).eq(
        exact.bool()
    ).to(accumulation_dtype)
    a_unquantized_correct = a_unquantized_logits.ge(0).eq(
        exact.bool()
    ).to(accumulation_dtype)
    per_epsilon_denominator = (
        targets.validity.sum().clamp_min(1).to(accumulation_dtype)
    )
    b_accuracy_by_epsilon = (
        b_correct * valid.to(b_correct.dtype)
    ).sum(dim=(0, 2)) / per_epsilon_denominator
    a_accuracy_by_epsilon = (
        a_correct * valid.to(a_correct.dtype)
    ).sum(dim=(0, 2)) / per_epsilon_denominator
    b_unquantized_accuracy = _weighted_mean(
        b_unquantized_correct,
        valid,
    )
    a_unquantized_accuracy = _weighted_mean(
        a_unquantized_correct,
        valid,
    )
    lower = log_epsilon.min()
    upper = log_epsilon.max()
    target_location = targets.log_critical_epsilon.clamp(lower, upper)
    b_location_mae = _weighted_mean(
        (
            b_estimate.program.field.log_critical_epsilon - target_location
        ).abs(),
        targets.validity,
    )
    a_b_location_mae = _weighted_mean(
        (
            a_estimate.program.field.log_critical_epsilon
            - b_estimate.program.field.log_critical_epsilon.detach()
        ).abs(),
        targets.validity,
    )
    rvq_fit_loss = 0.5 * (
        b_estimate.program.fit_loss + a_estimate.program.fit_loss
    )
    return EpsilonZTCFieldLosses(
        total=epsilon_ztc_field_objective(
            b_target_nll,
            a_distillation_nll,
            rvq_fit_loss,
            b_target_weight=b_target_weight,
            a_distillation_weight=a_distillation_weight,
            rvq_fit_weight=rvq_fit_weight,
        ),
        b_target_nll=b_target_nll,
        a_distillation_nll=a_distillation_nll,
        a_target_nll=a_target_nll,
        b_accuracy=b_accuracy_by_epsilon.mean(),
        a_accuracy=a_accuracy_by_epsilon.mean(),
        b_unquantized_accuracy=b_unquantized_accuracy,
        a_unquantized_accuracy=a_unquantized_accuracy,
        b_location_mae=b_location_mae,
        a_b_location_mae=a_b_location_mae,
        rvq_fit_loss=rvq_fit_loss,
        b_rvq_entropy_bits_per_document=(
            b_estimate.program.entropy_bits_per_document
        ),
        a_rvq_entropy_bits_per_document=(
            a_estimate.program.entropy_bits_per_document
        ),
        b_rvq_active_stages_per_document=(
            b_estimate.program.active_stage_counts.float().mean()
        ),
        a_rvq_active_stages_per_document=(
            a_estimate.program.active_stage_counts.float().mean()
        ),
        log_epsilon=log_epsilon,
        b_accuracy_by_epsilon=b_accuracy_by_epsilon,
        a_accuracy_by_epsilon=a_accuracy_by_epsilon,
    )


__all__ = [
    "EpsilonZTCFieldLosses",
    "epsilon_ztc_field_losses",
    "epsilon_ztc_field_objective",
    "epsilon_ztc_log_epsilon_schedule",
    "sample_epsilon_ztc_log_epsilon_schedule",
]
