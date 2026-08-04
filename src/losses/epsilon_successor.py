"""Proper likelihood and early-student distillation for successor masks."""

from typing import NamedTuple

import torch
import torch.nn.functional as F


class EpsilonSuccessorLosses(NamedTuple):
    """Separately observable online teacher and early-student objectives."""

    total: torch.Tensor
    teacher_nll: torch.Tensor
    student_kl: torch.Tensor
    teacher_perplexity: torch.Tensor
    teacher_accuracy: torch.Tensor


def epsilon_successor_losses(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor | None,
    mask_ids: torch.Tensor,
    validity: torch.Tensor,
    *,
    teacher_weight: float,
    student_weight: float,
    accumulation_dtype: torch.dtype,
) -> EpsilonSuccessorLosses:
    """Score every valid packed successor event as a 16-way token target."""

    teacher = teacher_logits.to(dtype=accumulation_dtype)
    targets = mask_ids.to(torch.int64)
    valid = validity.to(dtype=teacher.dtype)
    event_count = valid.sum()
    teacher_event_nll = F.cross_entropy(
        teacher.reshape(-1, teacher.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(validity)
    teacher_nll = (teacher_event_nll * valid).sum() / event_count
    teacher_accuracy = (
        teacher.argmax(dim=-1).eq(targets).to(teacher.dtype) * valid
    ).sum() / event_count
    if student_logits is None:
        student_kl = teacher_nll.new_zeros(())
    else:
        student = student_logits.to(dtype=accumulation_dtype)
        teacher_probability = teacher.detach().softmax(dim=-1)
        event_kl = (
            teacher_probability
            * (
                teacher.detach().log_softmax(dim=-1)
                - student.log_softmax(dim=-1)
            )
        ).sum(dim=-1)
        student_kl = (event_kl * valid).sum() / event_count
    return EpsilonSuccessorLosses(
        total=(
            teacher_weight * teacher_nll
            + student_weight * student_kl
        ),
        teacher_nll=teacher_nll,
        student_kl=student_kl,
        teacher_perplexity=teacher_nll.exp(),
        teacher_accuracy=teacher_accuracy,
    )


__all__ = [
    "EpsilonSuccessorLosses",
    "epsilon_successor_losses",
]
