"""Metric-neutral reduction for packed multi-rate reconstruction."""

from collections.abc import Callable

import torch

from src.data import CoefficientBatch


def packed_document_mean(
    block_values: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    """Average all block values within documents, then average documents."""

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


__all__ = [
    "multi_rate_reconstruction_loss",
    "packed_document_mean",
]
