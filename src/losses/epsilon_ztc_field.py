"""Sampled supervision for literal continuous epsilon/ZTC fields."""

from typing import NamedTuple

import torch
import torch.nn.functional as functional


class EpsilonZTCFieldLosses(NamedTuple):
    total: torch.Tensor
    teacher_nll: torch.Tensor
    student_distillation_nll: torch.Tensor
    student_target_nll: torch.Tensor
    teacher_accuracy: torch.Tensor
    student_accuracy: torch.Tensor
    teacher_unquantized_accuracy: torch.Tensor
    student_unquantized_accuracy: torch.Tensor
    teacher_location_mae: torch.Tensor
    student_teacher_location_mae: torch.Tensor
    rvq_fit_loss: torch.Tensor
    teacher_rvq_entropy_bits_per_document: torch.Tensor
    student_rvq_entropy_bits_per_document: torch.Tensor
    log_epsilon: torch.Tensor
    teacher_accuracy_by_epsilon: torch.Tensor
    student_accuracy_by_epsilon: torch.Tensor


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
    if continuous_samples <= 0:
        return anchors
    draws = torch.rand(
        continuous_samples,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    continuous = anchors[0] + draws * (anchors[-1] - anchors[0])
    return torch.cat((anchors, continuous))


def _weighted_mean(values: torch.Tensor, validity: torch.Tensor) -> torch.Tensor:
    weights = validity.to(values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    return (values * weights).sum() / weights.expand_as(values).sum().clamp_min(1)


def epsilon_ztc_field_losses(
    predictions,
    targets,
    log_epsilon: torch.Tensor,
    *,
    teacher_weight: float,
    student_distillation_weight: float,
    rvq_fit_weight: float,
    accumulation_dtype: torch.dtype = torch.float32,
) -> EpsilonZTCFieldLosses:
    """Fit the deep field and distill it into the pre-transformer head."""

    exact = targets.log_critical_epsilon[:, None, :].gt(
        log_epsilon[None, :, None]
    ).to(accumulation_dtype)
    valid = targets.validity[:, None, :]
    teacher_logits = predictions.teacher.field.logits(log_epsilon).to(
        accumulation_dtype
    )
    student_logits = predictions.student.field.logits(log_epsilon).to(
        accumulation_dtype
    )
    teacher_unquantized_logits = predictions.teacher_unquantized.logits(
        log_epsilon
    ).to(accumulation_dtype)
    student_unquantized_logits = predictions.student_unquantized.logits(
        log_epsilon
    ).to(accumulation_dtype)
    teacher_events = functional.binary_cross_entropy_with_logits(
        teacher_logits,
        exact,
        reduction="none",
    )
    teacher_nll = _weighted_mean(teacher_events, valid)
    teacher_probability = teacher_logits.detach().sigmoid()
    distillation_events = functional.binary_cross_entropy_with_logits(
        student_logits,
        teacher_probability,
        reduction="none",
    )
    student_distillation_nll = _weighted_mean(
        distillation_events,
        valid,
    )
    student_target_nll = _weighted_mean(
        functional.binary_cross_entropy_with_logits(
            student_logits,
            exact,
            reduction="none",
        ),
        valid,
    )
    teacher_correct = teacher_logits.ge(0).eq(exact.bool()).to(
        accumulation_dtype
    )
    student_correct = student_logits.ge(0).eq(exact.bool()).to(
        accumulation_dtype
    )
    teacher_unquantized_correct = teacher_unquantized_logits.ge(0).eq(
        exact.bool()
    ).to(accumulation_dtype)
    student_unquantized_correct = student_unquantized_logits.ge(0).eq(
        exact.bool()
    ).to(accumulation_dtype)
    per_epsilon_denominator = (
        targets.validity.sum().clamp_min(1).to(accumulation_dtype)
    )
    teacher_accuracy_by_epsilon = (
        teacher_correct * valid.to(teacher_correct.dtype)
    ).sum(dim=(0, 2)) / per_epsilon_denominator
    student_accuracy_by_epsilon = (
        student_correct * valid.to(student_correct.dtype)
    ).sum(dim=(0, 2)) / per_epsilon_denominator
    teacher_unquantized_accuracy = _weighted_mean(
        teacher_unquantized_correct,
        valid,
    )
    student_unquantized_accuracy = _weighted_mean(
        student_unquantized_correct,
        valid,
    )
    lower = log_epsilon.min()
    upper = log_epsilon.max()
    target_location = targets.log_critical_epsilon.clamp(lower, upper)
    teacher_location_mae = _weighted_mean(
        (
            predictions.teacher.field.log_critical_epsilon - target_location
        ).abs(),
        targets.validity,
    )
    student_teacher_location_mae = _weighted_mean(
        (
            predictions.student.field.log_critical_epsilon
            - predictions.teacher.field.log_critical_epsilon.detach()
        ).abs(),
        targets.validity,
    )
    rvq_fit_loss = 0.5 * (
        predictions.teacher.fit_loss + predictions.student.fit_loss
    )
    return EpsilonZTCFieldLosses(
        total=(
            float(teacher_weight) * teacher_nll
            + float(student_distillation_weight)
            * student_distillation_nll
            + float(rvq_fit_weight) * rvq_fit_loss
        ),
        teacher_nll=teacher_nll,
        student_distillation_nll=student_distillation_nll,
        student_target_nll=student_target_nll,
        teacher_accuracy=teacher_accuracy_by_epsilon.mean(),
        student_accuracy=student_accuracy_by_epsilon.mean(),
        teacher_unquantized_accuracy=teacher_unquantized_accuracy,
        student_unquantized_accuracy=student_unquantized_accuracy,
        teacher_location_mae=teacher_location_mae,
        student_teacher_location_mae=student_teacher_location_mae,
        rvq_fit_loss=rvq_fit_loss,
        teacher_rvq_entropy_bits_per_document=(
            predictions.teacher.entropy_bits_per_document
        ),
        student_rvq_entropy_bits_per_document=(
            predictions.student.entropy_bits_per_document
        ),
        log_epsilon=log_epsilon,
        teacher_accuracy_by_epsilon=teacher_accuracy_by_epsilon,
        student_accuracy_by_epsilon=student_accuracy_by_epsilon,
    )


__all__ = [
    "EpsilonZTCFieldLosses",
    "epsilon_ztc_field_losses",
    "epsilon_ztc_log_epsilon_schedule",
]
