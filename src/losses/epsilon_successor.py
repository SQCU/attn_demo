"""Direct supervision and distribution telemetry for epsilon support heads."""

from typing import NamedTuple

import torch
import torch.nn.functional as F


class EpsilonSuccessorLosses(NamedTuple):
    """Separately observable online teacher and early-student objectives."""

    total: torch.Tensor
    teacher_nll: torch.Tensor
    student_nll: torch.Tensor
    decoder_nll: torch.Tensor
    information_gap: torch.Tensor
    information_gap_by_rate: torch.Tensor
    teacher_perplexity: torch.Tensor
    teacher_accuracy: torch.Tensor
    student_perplexity: torch.Tensor
    student_accuracy: torch.Tensor
    predicted_live_fraction: torch.Tensor
    target_live_fraction: torch.Tensor
    student_live_precision: torch.Tensor
    student_live_recall: torch.Tensor
    student_mask_distribution_js: torch.Tensor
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
        student_nll = teacher_nll.new_zeros(())
        student_accuracy = teacher_nll.new_zeros(())
        predicted_live_fraction = teacher_nll.new_zeros(())
        student_live_precision = teacher_nll.new_zeros(())
        student_live_recall = teacher_nll.new_zeros(())
        student_mask_distribution_js = teacher_nll.new_zeros(())
    else:
        student = student_logits.to(dtype=accumulation_dtype)
        student_event_nll = F.cross_entropy(
            student.reshape(-1, student.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).reshape_as(validity)
        student_nll = (student_event_nll * valid).sum() / event_count
        student_accuracy = (
            student.argmax(dim=-1).eq(targets).to(student.dtype) * valid
        ).sum() / event_count
        predicted_live_fraction = (
            (1.0 - student.softmax(dim=-1)[..., 0]) * valid
        ).sum() / event_count
        predicted_live = student.argmax(dim=-1).ne(0) & validity
        target_live = targets.ne(0) & validity
        true_live = predicted_live & target_live
        student_live_precision = (
            true_live.sum() / predicted_live.sum().clamp_min(1)
        )
        student_live_recall = (
            true_live.sum() / target_live.sum().clamp_min(1)
        )
        target_distribution = student.new_zeros(16).scatter_add(
            0,
            targets.reshape(-1),
            valid.reshape(-1),
        ) / event_count
        predicted_distribution = (
            student.softmax(dim=-1) * valid[..., None]
        ).sum(dim=(0, 1)) / event_count
        midpoint = (target_distribution + predicted_distribution) * 0.5
        student_mask_distribution_js = 0.5 * (
            (
                target_distribution
                * (
                    target_distribution.clamp_min(1.0e-12).log()
                    - midpoint.clamp_min(1.0e-12).log()
                )
            ).sum()
            + (
                predicted_distribution
                * (
                    predicted_distribution.clamp_min(1.0e-12).log()
                    - midpoint.clamp_min(1.0e-12).log()
                )
            ).sum()
        )
    target_live_fraction = (
        targets.ne(0).to(valid.dtype) * valid
    ).sum() / event_count
    return EpsilonSuccessorLosses(
        total=(
            teacher_weight * teacher_nll
            + student_weight * student_nll
            + decoder_weight * decoder_nll
            + information_gap_weight * information_gap
        ),
        teacher_nll=teacher_nll,
        student_nll=student_nll,
        decoder_nll=decoder_nll,
        information_gap=information_gap,
        information_gap_by_rate=information_gap_by_rate,
        teacher_perplexity=teacher_nll.exp(),
        teacher_accuracy=teacher_accuracy,
        student_perplexity=student_nll.exp(),
        student_accuracy=student_accuracy,
        predicted_live_fraction=predicted_live_fraction,
        target_live_fraction=target_live_fraction,
        student_live_precision=student_live_precision,
        student_live_recall=student_live_recall,
        student_mask_distribution_js=student_mask_distribution_js,
        decoder_perplexity=decoder_nll.exp(),
        decoder_accuracy=decoder_accuracy,
    )


__all__ = [
    "EpsilonSuccessorLosses",
    "epsilon_successor_losses",
]
