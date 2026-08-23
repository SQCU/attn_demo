"""Epsilon-balanced reconstruction over live and inactive coefficient support."""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from src.dnn.modules.counted_document_ids import counted_document_ids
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


def _scale_weights(
    values: Sequence[float],
    scale_count: int,
    reference: torch.Tensor,
) -> torch.Tensor:
    configured = torch.as_tensor(
        values,
        device=reference.device,
        dtype=reference.dtype,
    )
    indices = torch.arange(
        scale_count,
        device=reference.device,
    ).clamp_max(configured.shape[0] - 1)
    return configured.index_select(0, indices)


def reduce_support_preserving_statistics(
    scale_document_statistics: torch.Tensor,
    scalar_counts: torch.Tensor,
    epsilon_support_statistics: torch.Tensor,
    document_rms_square: torch.Tensor,
    *,
    configuration: Mapping[str, object],
) -> SupportPreservingPrefixLosses:
    """Reduce canonical sufficient statistics for either coefficient carrier.

    Dense ragged rows and counted sparse rows differ only in how they
    accumulate these tensors.  Their reconstruction task, detachments,
    normalization, configured weights, and gradients all pass through this
    one reduction.
    """

    statistics = scale_document_statistics
    counts = scalar_counts
    active_documents = counts.gt(0).to(statistics.dtype)
    active_document_counts = active_documents.sum(1).clamp_min(1.0)
    full_scalar_counts = counts.sum(0).clamp_min(1.0)
    cumulative = statistics.cumsum(0)
    prefix_statistics = statistics + (cumulative - statistics).detach()
    (
        charbonnier_sum,
        predicted_sum,
        predicted_square_sum,
        expected_sum,
        expected_square_sum,
        *_unused,
    ) = prefix_statistics.unbind(-1)
    predicted_mean = predicted_sum / full_scalar_counts
    expected_mean = expected_sum / full_scalar_counts
    predicted_square_mean = predicted_square_sum / full_scalar_counts
    expected_square_mean = expected_square_sum / full_scalar_counts
    charbonnier_epsilon = float(configuration["charbonnier_epsilon"])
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

    def active_mean(values: torch.Tensor) -> torch.Tensor:
        return (
            (values * active_documents).sum(1) / active_document_counts
        )

    prefix_charbonnier = active_mean(
        charbonnier_sum / full_scalar_counts / expected_rms
    )
    prefix_mean = active_mean(
        (predicted_mean - expected_mean).square() / expected_rms_square
    )
    prefix_rms = active_mean(
        (predicted_rms - expected_rms).square() / expected_rms_square
    )
    prefix_covariance = active_mean(
        (predicted_covariance - expected_covariance).square()
        / (expected_covariance.square() + charbonnier_epsilon**2)
    )
    target_energy, error_energy, inactive_mass, leakage_energy = (
        epsilon_support_statistics.unbind(-1)
    )
    denominator_epsilon = float(configuration["denominator_epsilon"])
    relative = error_energy / (
        target_energy.detach() + denominator_epsilon
    )
    gradient_balanced = error_energy / (
        target_energy.detach() + denominator_epsilon
    ).sqrt()
    distortion = gradient_balanced + (relative - gradient_balanced).detach()
    stabilized_rms_square = document_rms_square.to(statistics.dtype)
    null_energy = (
        stabilized_rms_square[None, :, None] * inactive_mass
        + denominator_epsilon
    ).detach()
    leakage_relative = leakage_energy / null_energy
    bounded_leakage_gradient = (2.0**0.5) * leakage_energy / (
        null_energy + leakage_energy.detach()
    ).sqrt()
    leakage = bounded_leakage_gradient + (
        leakage_relative - bounded_leakage_gradient
    ).detach()
    band_relative = active_mean(distortion.mean(2))
    inactive_leakage = active_mean(leakage.mean(2))
    scale_count = statistics.shape[0]
    scale_weights = _scale_weights(
        configuration["scale_weights"],
        scale_count,
        statistics,
    )
    inactive_leakage_scale_weights = _scale_weights(
        configuration["inactive_leakage_scale_weights"],
        scale_count,
        statistics,
    )
    active_scales = counts.sum(1).gt(0).to(statistics.dtype)
    return reduce_support_preserving_prefix_terms(
        prefix_charbonnier=prefix_charbonnier,
        prefix_document_mean=prefix_mean,
        prefix_document_rms=prefix_rms,
        prefix_document_covariance=prefix_covariance,
        band_relative=band_relative,
        inactive_leakage=inactive_leakage,
        scale_weights=scale_weights * active_scales,
        inactive_leakage_scale_weights=inactive_leakage_scale_weights,
        configuration=configuration,
    )


def _document_ids(
    offsets: torch.Tensor,
    *,
    rows: int,
    device: torch.device,
) -> torch.Tensor:
    return counted_document_ids(offsets, rows)


def _ragged_support_preserving_statistics(
    predicted: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    scale_document_offsets: Sequence[torch.Tensor],
    scale_valid_counts: Sequence[torch.Tensor],
    *,
    charbonnier_epsilon: float,
    relative_epsilons: tuple[float, ...],
    gate_temperature: float,
    denominator_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Accumulate the canonical statistics from the legacy ragged carrier."""

    documents = scale_document_offsets[0].shape[0] - 1
    document_square_sum = expected[0].new_zeros(
        documents, dtype=torch.float32
    )
    document_scalar_count = expected[0].new_zeros(
        documents, dtype=torch.float32
    )
    document_ids = []
    for target, offsets, valid_counts in zip(
        expected,
        scale_document_offsets,
        scale_valid_counts,
        strict=True,
    ):
        ids = _document_ids(
            offsets,
            rows=target.shape[0],
            device=target.device,
        )
        valid = (
            torch.arange(target.shape[-1], device=target.device)[None, :]
            < valid_counts[:, None]
        ).to(dtype=target.dtype)
        document_ids.append(ids)
        document_square_sum.index_add_(
            0,
            ids,
            (target.square() * valid).sum(dim=-1),
        )
        document_scalar_count.index_add_(
            0,
            ids,
            valid.sum(dim=-1),
        )
    document_rms_square = (
        document_square_sum
        / document_scalar_count.clamp_min(1.0)
        + denominator_epsilon
    ).detach()
    relative = expected[0].new_tensor(relative_epsilons)
    scale_statistics = []
    scale_scalar_counts = []
    scale_epsilon_support = []
    for prediction, target, ids, valid_counts in zip(
        predicted,
        expected,
        document_ids,
        scale_valid_counts,
        strict=True,
    ):
        valid = (
            torch.arange(
                prediction.shape[-1],
                device=prediction.device,
            )[None, :] < valid_counts[:, None]
        ).to(dtype=prediction.dtype)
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
                (difference.square() * valid).sum(dim=-1),
            ),
            dim=-1,
        )
        scale_statistics.append(
            prediction.new_zeros(documents, 6).index_add(
                0, ids, row_statistics
            )
        )
        scale_scalar_counts.append(
            prediction.new_zeros(documents).index_add(
                0,
                ids,
                valid_counts.to(dtype=prediction.dtype),
            )
        )
        epsilon = (
            document_rms_square.sqrt().index_select(0, ids)[:, None, None]
            * relative[None, :, None]
            + denominator_epsilon
        )
        temperature = epsilon * gate_temperature + denominator_epsilon
        live = torch.sigmoid(
            (target.detach().abs()[:, None, :] - epsilon) / temperature
        ) * valid[:, None, :]
        inactive = valid[:, None, :] - live
        row_epsilon_statistics = torch.stack(
            (
                (live * target.square()[:, None, :]).sum(dim=-1),
                (live * difference.square()[:, None, :]).sum(dim=-1),
                inactive.sum(dim=-1),
                (inactive * prediction.square()[:, None, :]).sum(dim=-1),
            ),
            dim=-1,
        )
        scale_epsilon_support.append(
            prediction.new_zeros(
                documents,
                relative.shape[0],
                4,
            ).index_add(
                0,
                ids,
                row_epsilon_statistics,
            )
        )
    return (
        torch.stack(tuple(scale_statistics)),
        torch.stack(tuple(scale_scalar_counts)),
        torch.stack(tuple(scale_epsilon_support)),
        document_rms_square,
    )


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
    (
        scale_document_statistics,
        scalar_counts,
        epsilon_support_statistics,
        document_rms_square,
    ) = _ragged_support_preserving_statistics(
        predicted,
        expected,
        training_context["scale_document_offsets"],
        training_context["scale_valid_counts"],
        charbonnier_epsilon=float(configuration["charbonnier_epsilon"]),
        relative_epsilons=tuple(
            float(value) for value in configuration["relative_epsilons"]
        ),
        gate_temperature=float(configuration["gate_temperature"]),
        denominator_epsilon=float(configuration["denominator_epsilon"]),
    )
    return reduce_support_preserving_statistics(
        scale_document_statistics,
        scalar_counts,
        epsilon_support_statistics,
        document_rms_square,
        configuration=configuration,
    )


__all__ = [
    "SupportPreservingPrefixLosses",
    "reduce_support_preserving_prefix_terms",
    "reduce_support_preserving_statistics",
    "support_preserving_prefix_losses",
]
