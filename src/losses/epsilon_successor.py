"""Proper likelihood and early-student distillation for successor masks."""

from typing import NamedTuple

import torch
import torch.nn.functional as F


class EpsilonSuccessorLosses(NamedTuple):
    """Separately observable online teacher and early-student objectives."""

    total: torch.Tensor
    teacher_nll: torch.Tensor
    student_kl: torch.Tensor
    decoder_nll: torch.Tensor
    information_gap: torch.Tensor
    information_gap_by_rate: torch.Tensor
    teacher_perplexity: torch.Tensor
    teacher_accuracy: torch.Tensor
    decoder_perplexity: torch.Tensor
    decoder_accuracy: torch.Tensor


def epsilon_successor_losses(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor | None,
    decoder_logits: torch.Tensor,
    mask_ids: torch.Tensor,
    validity: torch.Tensor,
    rate_ids: torch.Tensor,
    rate_count: int,
    *,
    teacher_weight: float,
    student_weight: float,
    decoder_weight: float,
    information_gap_weight: float,
    accumulation_dtype: torch.dtype,
) -> EpsilonSuccessorLosses:
    """Score support tokens and retained support information at every rate."""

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
    decoder = decoder_logits.to(dtype=accumulation_dtype)
    decoder_event_nll = F.cross_entropy(
        decoder.reshape(-1, decoder.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(validity)
    decoder_nll = (decoder_event_nll * valid).sum() / event_count
    decoder_accuracy = (
        decoder.argmax(dim=-1).eq(targets).to(decoder.dtype) * valid
    ).sum() / event_count
    information_gap = decoder_nll - teacher_nll.detach()
    rate_event_counts = valid.sum(dim=-1).new_zeros(rate_count).index_add(
        0,
        rate_ids,
        valid.sum(dim=-1),
    )
    teacher_nll_by_rate = teacher_event_nll.new_zeros(
        rate_count
    ).index_add(
        0,
        rate_ids,
        (teacher_event_nll * valid).sum(dim=-1),
    ) / rate_event_counts.clamp_min(1.0)
    decoder_nll_by_rate = decoder_event_nll.new_zeros(
        rate_count
    ).index_add(
        0,
        rate_ids,
        (decoder_event_nll * valid).sum(dim=-1),
    ) / rate_event_counts.clamp_min(1.0)
    information_gap_by_rate = (
        decoder_nll_by_rate - teacher_nll_by_rate.detach()
    )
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
            + decoder_weight * decoder_nll
            + information_gap_weight * information_gap
        ),
        teacher_nll=teacher_nll,
        student_kl=student_kl,
        decoder_nll=decoder_nll,
        information_gap=information_gap,
        information_gap_by_rate=information_gap_by_rate,
        teacher_perplexity=teacher_nll.exp(),
        teacher_accuracy=teacher_accuracy,
        decoder_perplexity=decoder_nll.exp(),
        decoder_accuracy=decoder_accuracy,
    )


__all__ = [
    "EpsilonSuccessorLosses",
    "epsilon_successor_losses",
]
