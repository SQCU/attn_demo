"""Source-neutral reductions over explicit packed group ownership."""

from __future__ import annotations

import torch


def grouped_sum(
    values: torch.Tensor,
    group_ids: torch.Tensor,
    group_count: int,
) -> torch.Tensor:
    """Sum rank-one or trailing-dimensional rows by compact integer group."""

    return values.new_zeros((group_count,) + values.shape[1:]).index_add(
        0,
        group_ids,
        values,
    )


def grouped_mean(
    values: torch.Tensor,
    group_ids: torch.Tensor,
    group_offsets: torch.Tensor,
) -> torch.Tensor:
    """Mean rows by the explicit packed offsets of their compact groups."""

    counts = group_offsets.diff()
    sums = grouped_sum(values, group_ids, counts.shape[0])
    denominator = counts.clamp_min(1).to(values.dtype)
    return sums / denominator.reshape((-1,) + (1,) * (values.ndim - 1))


__all__ = ["grouped_mean", "grouped_sum"]
