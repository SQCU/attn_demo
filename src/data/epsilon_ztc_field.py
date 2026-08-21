"""Continuous epsilon zero-tree fields over packed Morton successor edges."""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from .coefficients import CoefficientBatch
from .epsilon_successor import _document_rms


class EpsilonZTCFieldTargets(NamedTuple):
    """Exact continuous edge thresholds aligned with encoder content rows.

    ``log_critical_epsilon[row, child]`` is the document-relative epsilon at
    which that successor changes from live to dead.  It is therefore a
    literal continuous encoding of every epsilon-indexed ZTC mask for the
    row, rather than a collection of labels at a fixed epsilon grid.
    """

    log_critical_epsilon: torch.Tensor
    validity: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    rate_ids: torch.Tensor
    rate_count: int


def prepare_epsilon_ztc_field_targets(
    coefficients: CoefficientBatch,
    *,
    scale_values: Sequence[torch.Tensor],
    scale_validity: Sequence[torch.Tensor],
    scale_document_offsets: Sequence[torch.Tensor],
    scale_sequence_indices: Sequence[torch.Tensor],
    cells_per_patch: Sequence[int],
    content_document_offsets: torch.Tensor,
    positions: torch.Tensor,
    normalization_epsilon: float,
) -> EpsilonZTCFieldTargets:
    """Measure the critical epsilon of every packed four-child edge.

    The operation has the same row storage as the encoder sequence.  It does
    not enumerate a dense tree, an epsilon axis, or absent descendants.
    """

    rms = _document_rms(coefficients, normalization_epsilon)
    total_rows = positions.shape[0]
    target = torch.empty(
        total_rows,
        4,
        dtype=torch.float32,
        device=coefficients.bricks.device,
    )
    validity = torch.zeros(
        total_rows,
        4,
        dtype=torch.bool,
        device=coefficients.bricks.device,
    )
    rate_ids = torch.empty(
        total_rows,
        dtype=torch.int64,
        device=coefficients.bricks.device,
    )
    minimum = torch.finfo(torch.float32).tiny
    for rate, (values, valid, offsets, indices, cells) in enumerate(zip(
        scale_values,
        scale_validity,
        scale_document_offsets,
        scale_sequence_indices,
        cells_per_patch,
        strict=True,
    )):
        groups = values.shape[-1] // cells
        # Child significance is the max over the child's cells of the
        # CELL-VECTOR NORM across the brick's groups: the statistic sees
        # vector energy per cell; no axis is named, max-reduced, or
        # carried as a constant anywhere downstream.
        child_magnitude = (
            values.float()
            .reshape(values.shape[0], groups, 4, cells // 4)
            .mul(
                valid.reshape(
                    values.shape[0], groups, 4, cells // 4
                )
            )
            .square()
            .sum(dim=1)
            .sqrt()
            .amax(dim=2)
        )
        child_validity = valid.reshape(
            values.shape[0], groups, 4, cells // 4
        ).any(dim=(1, 3))
        row_rms = rms.repeat_interleave(
            offsets.diff().to(torch.int64),
            output_size=values.shape[0],
        )
        critical = (
            child_magnitude / row_rms[:, None].clamp_min(minimum)
        ).clamp_min(minimum).log()
        target.index_copy_(0, indices, critical)
        validity.index_copy_(0, indices, child_validity)
        rate_ids.index_fill_(0, indices, rate)
    return EpsilonZTCFieldTargets(
        log_critical_epsilon=target,
        validity=validity,
        document_offsets=content_document_offsets,
        positions=positions,
        rate_ids=rate_ids,
        rate_count=len(scale_values),
    )


__all__ = [
    "EpsilonZTCFieldTargets",
    "prepare_epsilon_ztc_field_targets",
]
