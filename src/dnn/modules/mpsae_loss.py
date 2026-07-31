"""Metric-neutral reduction for packed multi-rate reconstruction."""

from collections.abc import Callable
from typing import NamedTuple

import torch

from src.data import CoefficientBatch


class PackedReconstructionLosses(NamedTuple):
    """Coefficient-native reconstruction geometry at every token rate."""

    total: torch.Tensor
    charbonnier: torch.Tensor
    document_mean: torch.Tensor
    document_rms: torch.Tensor
    document_covariance: torch.Tensor


def packed_document_means(
    block_values: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    """Average all block values within each independently packed document."""

    counts = document_offsets[1:] - document_offsets[:-1]
    document_ids = torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=counts.device,
        ),
        counts,
        output_size=block_values.shape[0],
    )
    document_sums = block_values.new_zeros(counts.shape[0]).scatter_add_(
        0,
        document_ids,
        block_values,
    )
    return (
        document_sums
        / counts.to(dtype=block_values.dtype)
    )


def packed_document_mean(
    block_values: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    """Average document means without weighting by document length."""

    return packed_document_means(
        block_values,
        document_offsets,
    ).mean()


def multi_rate_reconstruction_loss(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
    block_metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Reduce any caller-selected per-coefficient-block metric over prefixes."""

    metric_values = block_metric(
        reconstruction.bricks,
        target.bricks,
    )
    block_values = metric_values.reshape(
        metric_values.shape[0],
        -1,
    ).mean(dim=-1)
    return packed_document_mean(
        block_values,
        target.document_offsets,
    )


def multi_rate_reconstruction_losses(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
    block_metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    rates: int,
) -> torch.Tensor:
    """Return one named-rate loss from document-major prefix replicas."""

    metric_values = block_metric(
        reconstruction.bricks,
        target.bricks,
    )
    block_values = metric_values.reshape(
        metric_values.shape[0],
        -1,
    ).mean(dim=-1)
    return packed_document_means(
        block_values,
        target.document_offsets,
    ).reshape(-1, rates).mean(dim=0)


def _packed_feature_means(
    values: torch.Tensor,
    document_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    counts = document_offsets.diff()
    document_ids = torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=values.device,
        ),
        counts,
        output_size=values.shape[0],
    )
    sums = values.new_zeros(
        counts.shape[0],
        values.shape[-1],
    ).index_add_(0, document_ids, values)
    return sums / counts[:, None].to(values.dtype), document_ids


def coefficient_reconstruction_losses(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
    *,
    rates: int,
    charbonnier_weight: float,
    charbonnier_epsilon: float,
    document_mean_weight: float,
    document_rms_weight: float,
    document_covariance_weight: float,
) -> PackedReconstructionLosses:
    """Measure value, bulk, energy, and covariance recovery in coefficient space.

    No term interprets coefficient coordinates as pixels or color channels.
    Every document is weighted equally despite its independent resolution and
    aspect ratio, then document-major replicas are reduced by token rate.
    """

    predicted = reconstruction.bricks
    expected = target.bricks
    difference = predicted - expected
    offsets = target.document_offsets

    charbonnier_blocks = (
        torch.sqrt(
            difference.square() + charbonnier_epsilon**2
        )
        - charbonnier_epsilon
    ).mean(dim=-1)
    charbonnier = packed_document_means(
        charbonnier_blocks,
        offsets,
    )

    predicted_mean, document_ids = _packed_feature_means(
        predicted,
        offsets,
    )
    expected_mean, _ = _packed_feature_means(expected, offsets)
    document_mean = (
        predicted_mean - expected_mean
    ).square().mean(dim=-1)

    predicted_square_mean, _ = _packed_feature_means(
        predicted.square(),
        offsets,
    )
    expected_square_mean, _ = _packed_feature_means(
        expected.square(),
        offsets,
    )
    document_rms = (
        torch.sqrt(predicted_square_mean + charbonnier_epsilon**2)
        - torch.sqrt(expected_square_mean + charbonnier_epsilon**2)
    ).square().mean(dim=-1)

    predicted_centered = (
        predicted - predicted_mean.index_select(0, document_ids)
    )
    expected_centered = (
        expected - expected_mean.index_select(0, document_ids)
    )
    feature_dim = predicted.shape[-1]
    document_count = predicted_mean.shape[0]
    predicted_products = (
        predicted_centered[:, :, None]
        * predicted_centered[:, None, :]
    ).reshape(predicted.shape[0], -1)
    expected_products = (
        expected_centered[:, :, None]
        * expected_centered[:, None, :]
    ).reshape(expected.shape[0], -1)
    counts = offsets.diff().to(predicted.dtype)
    predicted_covariance = predicted.new_zeros(
        document_count,
        feature_dim * feature_dim,
    ).index_add_(
        0,
        document_ids,
        predicted_products,
    ) / counts[:, None]
    expected_covariance = expected.new_zeros(
        document_count,
        feature_dim * feature_dim,
    ).index_add_(
        0,
        document_ids,
        expected_products,
    ) / counts[:, None]
    document_covariance = (
        predicted_covariance - expected_covariance
    ).square().mean(dim=-1)

    def by_rate(values: torch.Tensor) -> torch.Tensor:
        return values.reshape(-1, rates).mean(dim=0)

    charbonnier = by_rate(charbonnier)
    document_mean = by_rate(document_mean)
    document_rms = by_rate(document_rms)
    document_covariance = by_rate(document_covariance)
    total = (
        charbonnier_weight * charbonnier
        + document_mean_weight * document_mean
        + document_rms_weight * document_rms
        + document_covariance_weight * document_covariance
    )
    return PackedReconstructionLosses(
        total=total,
        charbonnier=charbonnier,
        document_mean=document_mean,
        document_rms=document_rms,
        document_covariance=document_covariance,
    )


__all__ = [
    "PackedReconstructionLosses",
    "coefficient_reconstruction_losses",
    "multi_rate_reconstruction_loss",
    "multi_rate_reconstruction_losses",
    "packed_document_mean",
    "packed_document_means",
]
