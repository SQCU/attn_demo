"""Epsilon-balanced reconstruction over live and inactive coefficient support."""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F


class SupportPreservingPrefixLosses(NamedTuple):
    """Historical prefix objective and every field used to observe it."""

    total: torch.Tensor
    prefix: torch.Tensor
    band_relative: torch.Tensor
    marginal_gain: torch.Tensor
    inactive_leakage: torch.Tensor
    document_mean: torch.Tensor
    document_rms: torch.Tensor
    document_covariance: torch.Tensor


class _PrefixLosses(NamedTuple):
    total: torch.Tensor
    charbonnier: torch.Tensor
    document_mean: torch.Tensor
    document_rms: torch.Tensor
    document_covariance: torch.Tensor


def _document_ids(
    offsets: torch.Tensor,
    *,
    rows: int,
    device: torch.device,
) -> torch.Tensor:
    documents = offsets.shape[0] - 1
    return torch.repeat_interleave(
        torch.arange(documents, dtype=torch.int64, device=device),
        offsets.diff().to(torch.int64),
        output_size=rows,
    )


def _active_document_mean(
    values: torch.Tensor,
    row_counts: torch.Tensor,
) -> torch.Tensor:
    active = row_counts.gt(0).to(values.dtype)
    return (values * active).sum() / active.sum().clamp_min(1.0)


def _prefix_losses(
    predicted: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    scale_document_offsets: Sequence[torch.Tensor],
    scale_validity: Sequence[torch.Tensor],
    scale_valid_coefficients: Sequence[torch.Tensor],
    *,
    charbonnier_weight: float,
    charbonnier_epsilon: float,
    document_mean_weight: float,
    document_rms_weight: float,
    document_covariance_weight: float,
) -> _PrefixLosses:
    documents = scale_document_offsets[0].shape[0] - 1
    scale_statistics = []
    scale_scalar_counts = []
    for prediction, target, offsets, validity, valid_coefficients in zip(
        predicted,
        expected,
        scale_document_offsets,
        scale_validity,
        scale_valid_coefficients,
        strict=True,
    ):
        ids = _document_ids(
            offsets,
            rows=prediction.shape[0],
            device=prediction.device,
        )
        valid = validity.to(dtype=prediction.dtype)
        difference = prediction - target
        row_statistics = torch.stack(
            (
                (
                    (
                        torch.sqrt(
                            difference.square() + charbonnier_epsilon**2
                        )
                        - charbonnier_epsilon
                    )
                    * valid
                ).sum(dim=-1),
                (prediction * valid).sum(dim=-1),
                (prediction.square() * valid).sum(dim=-1),
                (target * valid).sum(dim=-1),
                (target.square() * valid).sum(dim=-1),
            ),
            dim=-1,
        )
        scale_statistics.append(
            prediction.new_zeros(documents, 5).index_add(
                0, ids, row_statistics
            )
        )
        scale_scalar_counts.append(
            prediction.new_zeros(documents).index_add(
                0,
                ids,
                valid_coefficients.to(dtype=prediction.dtype),
            )
        )

    full_scalar_counts = torch.stack(tuple(scale_scalar_counts)).sum(0)
    scalar_counts = full_scalar_counts.clamp_min(1.0)
    previous = torch.zeros_like(scale_statistics[0])
    prefix_charbonnier = []
    prefix_mean = []
    prefix_rms = []
    prefix_covariance = []
    for current, offsets in zip(
        scale_statistics,
        scale_document_offsets,
        strict=True,
    ):
        statistics = previous.detach() + current
        (
            charbonnier_sum,
            predicted_sum,
            predicted_square_sum,
            expected_sum,
            expected_square_sum,
        ) = statistics.unbind(dim=-1)
        predicted_mean = predicted_sum / scalar_counts
        expected_mean = expected_sum / scalar_counts
        predicted_square_mean = predicted_square_sum / scalar_counts
        expected_square_mean = expected_square_sum / scalar_counts
        expected_rms_square = expected_square_mean + charbonnier_epsilon**2
        expected_rms = expected_rms_square.sqrt()
        predicted_rms = (
            predicted_square_mean + charbonnier_epsilon**2
        ).sqrt()
        predicted_covariance = (
            predicted_square_mean - predicted_mean.square()
        ).clamp_min(0)
        expected_covariance = (
            expected_square_mean - expected_mean.square()
        ).clamp_min(0)
        row_counts = offsets.diff().to(torch.int64)
        prefix_charbonnier.append(
            _active_document_mean(
                charbonnier_sum / scalar_counts / expected_rms,
                row_counts,
            )
        )
        prefix_mean.append(
            _active_document_mean(
                (predicted_mean - expected_mean).square()
                / expected_rms_square,
                row_counts,
            )
        )
        prefix_rms.append(
            _active_document_mean(
                (predicted_rms - expected_rms).square()
                / expected_rms_square,
                row_counts,
            )
        )
        prefix_covariance.append(
            _active_document_mean(
                (predicted_covariance - expected_covariance).square()
                / (
                    expected_covariance.square()
                    + charbonnier_epsilon**2
                ),
                row_counts,
            )
        )
        previous = previous + current

    charbonnier = torch.stack(tuple(prefix_charbonnier))
    document_mean = torch.stack(tuple(prefix_mean))
    document_rms = torch.stack(tuple(prefix_rms))
    document_covariance = torch.stack(tuple(prefix_covariance))
    total = (
        charbonnier_weight * charbonnier
        + document_mean_weight * document_mean
        + document_rms_weight * document_rms
        + document_covariance_weight * document_covariance
    )
    return _PrefixLosses(
        total=total,
        charbonnier=charbonnier,
        document_mean=document_mean,
        document_rms=document_rms,
        document_covariance=document_covariance,
    )


def _ragged_context(
    expected: tuple[torch.Tensor, ...],
    scale_document_offsets: Sequence[torch.Tensor],
    scale_validity: Sequence[torch.Tensor],
    denominator_epsilon: float,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    documents = scale_document_offsets[0].shape[0] - 1
    ids = tuple(
        _document_ids(
            offsets,
            rows=values.shape[0],
            device=values.device,
        )
        for values, offsets in zip(
            expected, scale_document_offsets, strict=True
        )
    )
    square_sum = expected[0].new_zeros(documents, dtype=torch.float32)
    scalar_count = expected[0].new_zeros(documents, dtype=torch.float32)
    for values, document_ids, validity in zip(
        expected, ids, scale_validity, strict=True
    ):
        valid = validity.float()
        square_sum.index_add_(
            0,
            document_ids,
            (values.float().square() * valid).sum(dim=-1),
        )
        scalar_count.index_add_(0, document_ids, valid.sum(dim=-1))
    rms_square = (
        square_sum / scalar_count.clamp_min(1.0) + denominator_epsilon
    ).detach()
    return ids, rms_square


def _epsilon_support_terms(
    predicted: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    scale_document_offsets: Sequence[torch.Tensor],
    scale_validity: Sequence[torch.Tensor],
    *,
    relative_epsilons: tuple[float, ...],
    gate_temperature: float,
    denominator_epsilon: float,
    document_rms_square: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids, rms_square = _ragged_context(
        expected,
        scale_document_offsets,
        scale_validity,
        denominator_epsilon,
    )
    if document_rms_square is not None:
        rms_square = document_rms_square.to(
            device=rms_square.device,
            dtype=rms_square.dtype,
        ).detach() + denominator_epsilon
    documents = rms_square.shape[0]
    distortions = []
    leakages = []
    for prediction, target, document_ids, validity, offsets in zip(
        predicted,
        expected,
        ids,
        scale_validity,
        scale_document_offsets,
        strict=True,
    ):
        prediction = prediction.float()
        target = target.float()
        valid = validity.float()
        epsilon_distortions = []
        epsilon_leakages = []
        for relative_epsilon in relative_epsilons:
            epsilon = (
                rms_square.sqrt().index_select(0, document_ids)[:, None]
                * relative_epsilon
                + denominator_epsilon
            )
            temperature = epsilon * gate_temperature + denominator_epsilon
            live = torch.sigmoid(
                (target.detach().abs() - epsilon) / temperature
            ) * valid
            target_energy = target.new_zeros(documents).index_add(
                0, document_ids, (live * target.square()).sum(dim=-1)
            )
            error_energy = target.new_zeros(documents).index_add(
                0,
                document_ids,
                (live * (prediction - target).square()).sum(dim=-1),
            )
            relative = error_energy / (
                target_energy.detach() + denominator_epsilon
            )
            gradient_balanced = error_energy / (
                target_energy.detach() + denominator_epsilon
            ).sqrt()
            epsilon_distortions.append(
                gradient_balanced
                + (relative - gradient_balanced).detach()
            )

            inactive = (1.0 - live) * valid
            inactive_mass = target.new_zeros(documents).index_add(
                0, document_ids, inactive.sum(dim=-1)
            )
            null_energy = (
                rms_square * inactive_mass + denominator_epsilon
            ).detach()
            leakage_energy = target.new_zeros(documents).index_add(
                0,
                document_ids,
                (inactive * prediction.square()).sum(dim=-1),
            )
            leakage_relative = leakage_energy / null_energy
            bounded_gradient = (2.0**0.5) * leakage_energy / (
                null_energy + leakage_energy.detach()
            ).sqrt()
            epsilon_leakages.append(
                bounded_gradient
                + (leakage_relative - bounded_gradient).detach()
            )
        row_counts = offsets.diff().to(torch.int64)
        distortions.append(
            _active_document_mean(
                torch.stack(tuple(epsilon_distortions)).mean(0),
                row_counts,
            )
        )
        leakages.append(
            _active_document_mean(
                torch.stack(tuple(epsilon_leakages)).mean(0),
                row_counts,
            )
        )
    return torch.stack(tuple(distortions)), torch.stack(tuple(leakages))


def reduce_support_preserving_prefix_terms(
    *,
    prefix_charbonnier: torch.Tensor,
    prefix_document_mean: torch.Tensor,
    prefix_document_rms: torch.Tensor,
    prefix_document_covariance: torch.Tensor,
    band_relative: torch.Tensor,
    inactive_leakage: torch.Tensor,
    scale_weights: torch.Tensor,
    inactive_leakage_scale_weights: torch.Tensor,
    configuration: Mapping[str, object],
) -> SupportPreservingPrefixLosses:
    """Apply the canonical SIT reconstruction reduction to scale terms."""

    prefix_total = (
        float(configuration["charbonnier_weight"]) * prefix_charbonnier
        + float(configuration["document_mean_weight"])
        * prefix_document_mean
        + float(configuration["document_rms_weight"])
        * prefix_document_rms
        + float(configuration["document_covariance_weight"])
        * prefix_document_covariance
    )
    gain_temperature = float(configuration["marginal_gain_temperature"])
    marginal_gain = gain_temperature * F.softplus(
        (
            band_relative
            - (1.0 - float(configuration["minimum_marginal_recovery"]))
        )
        / gain_temperature
    )
    active_scales = scale_weights.ne(0).to(band_relative.dtype)
    unweighted = (
        float(configuration["prefix_weight"]) * prefix_total
        + float(configuration["band_relative_weight"]) * band_relative
        + float(configuration["marginal_gain_weight"]) * marginal_gain
        + float(configuration["inactive_leakage_weight"])
        * inactive_leakage
        * inactive_leakage_scale_weights
    )
    return SupportPreservingPrefixLosses(
        total=(
            unweighted
            * scale_weights
            * active_scales
            * scale_weights.shape[0]
            / (scale_weights * active_scales).sum().clamp_min(1.0)
        ),
        prefix=prefix_charbonnier,
        band_relative=band_relative,
        marginal_gain=marginal_gain,
        inactive_leakage=inactive_leakage,
        document_mean=prefix_document_mean,
        document_rms=prefix_document_rms,
        document_covariance=prefix_document_covariance,
    )


def support_preserving_prefix_losses(
    predicted: tuple[torch.Tensor, ...],
    training_context: Mapping[str, object],
    *,
    configuration: Mapping[str, object],
    accumulation_dtype: torch.dtype,
) -> SupportPreservingPrefixLosses:
    """Restore the pre-f92df3a support-preserving objective as one branch."""

    expected = tuple(
        values.to(dtype=accumulation_dtype)
        for values in training_context["target_scale_values"]
    )
    predicted = tuple(
        values.to(dtype=accumulation_dtype) for values in predicted
    )
    scale_document_offsets = training_context["scale_document_offsets"]
    scale_validity = training_context["scale_validity"]
    prefix = _prefix_losses(
        predicted,
        expected,
        scale_document_offsets,
        scale_validity,
        training_context["scale_valid_coefficients"],
        charbonnier_weight=float(configuration["charbonnier_weight"]),
        charbonnier_epsilon=float(configuration["charbonnier_epsilon"]),
        document_mean_weight=float(configuration["document_mean_weight"]),
        document_rms_weight=float(configuration["document_rms_weight"]),
        document_covariance_weight=float(
            configuration["document_covariance_weight"]
        ),
    )
    band_relative, inactive_leakage = _epsilon_support_terms(
        predicted,
        expected,
        scale_document_offsets,
        scale_validity,
        relative_epsilons=tuple(
            float(value) for value in configuration["relative_epsilons"]
        ),
        gate_temperature=float(configuration["gate_temperature"]),
        denominator_epsilon=float(configuration["denominator_epsilon"]),
        document_rms_square=training_context.get("document_rms_square"),
    )
    leakage_scale_weights = torch.as_tensor(
        configuration["inactive_leakage_scale_weights"],
        device=band_relative.device,
        dtype=band_relative.dtype,
    )
    scale_weights = torch.as_tensor(
        configuration["scale_weights"],
        device=band_relative.device,
        dtype=band_relative.dtype,
    )
    active_scales = torch.stack(tuple(
        offsets[-1].gt(0) for offsets in scale_document_offsets
    )).to(scale_weights.dtype)
    return reduce_support_preserving_prefix_terms(
        prefix_charbonnier=prefix.charbonnier,
        prefix_document_mean=prefix.document_mean,
        prefix_document_rms=prefix.document_rms,
        prefix_document_covariance=prefix.document_covariance,
        band_relative=band_relative,
        inactive_leakage=inactive_leakage,
        scale_weights=scale_weights * active_scales,
        inactive_leakage_scale_weights=leakage_scale_weights,
        configuration=configuration,
    )


__all__ = [
    "SupportPreservingPrefixLosses",
    "reduce_support_preserving_prefix_terms",
    "support_preserving_prefix_losses",
]
