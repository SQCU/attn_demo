"""Shared named-dual measurements for finite-product chirplet fields."""

from __future__ import annotations

import torch

from codec.task_basis_metric_types import TaskBasisSecondaryRelation
from src.data.task_metric_relation import sum_by


def finite_product_dual_secondary_relation(
    target,
    reconstruction,
    *,
    functional_name: str,
) -> TaskBasisSecondaryRelation:
    """Measure error only after the explicitly named exact dual functional."""

    document_count = target.document_offsets.shape[0] - 1
    document_ids = torch.repeat_interleave(
        torch.arange(
            document_count,
            dtype=torch.int64,
            device=target.values.device,
        ),
        target.document_offsets.diff(),
    )
    lane_ids = torch.arange(
        target.values.shape[1],
        dtype=torch.int64,
        device=target.values.device,
    )[None, :]
    live = lane_ids < target.runtime_scalar_counts.index_select(
        0,
        document_ids,
    )[:, None]
    squared_error = (
        (target.values - reconstruction.values).to(torch.float32).square()
        * live
    ).sum(1)
    scalar_counts = (
        target.document_offsets.diff()
        * target.runtime_scalar_counts
    ).to(torch.float32)
    mse = sum_by(
        squared_error,
        document_ids,
        document_count,
    ) / scalar_counts
    return TaskBasisSecondaryRelation(
        source_identities=target.source_identities,
        metric_names=(
            f"secondary_amplitude_mse_after_{functional_name}",
        ),
        metric_columns=mse[:, None],
    )


__all__ = ["finite_product_dual_secondary_relation"]
