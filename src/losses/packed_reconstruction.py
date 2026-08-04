"""Metric-neutral reductions for packed multi-rate reconstruction."""

from collections.abc import Callable
from typing import NamedTuple

import torch

from src.data.coefficients import CoefficientBatch


class PackedReconstructionLosses(NamedTuple):
    """Coefficient-native reconstruction geometry at every token rate."""

    total: torch.Tensor
    coefficient: torch.Tensor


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
    return document_sums / counts.to(dtype=block_values.dtype)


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
    """Return one named-rate loss from document-major causal outputs."""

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


def coefficient_reconstruction_losses(
    reconstruction: CoefficientBatch,
    target: CoefficientBatch,
    *,
    rates: int,
) -> PackedReconstructionLosses:
    """Measure direct squared error in the serialized coefficient basis."""

    coefficient = multi_rate_reconstruction_losses(
        reconstruction,
        target,
        lambda predicted, expected: (predicted - expected).square(),
        rates,
    )
    return PackedReconstructionLosses(
        total=coefficient,
        coefficient=coefficient,
    )


__all__ = [
    "PackedReconstructionLosses",
    "coefficient_reconstruction_losses",
    "multi_rate_reconstruction_loss",
    "multi_rate_reconstruction_losses",
    "packed_document_mean",
    "packed_document_means",
]
