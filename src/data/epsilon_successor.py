"""Coefficient-native targets for epsilon-conditioned successor prediction."""

from typing import NamedTuple

import torch

from .coefficients import CoefficientBatch
from .spectral_patches import PackedSpectralPatches


class EpsilonSuccessorTargets(NamedTuple):
    """Ordered four-child support codes aligned with packed content rows."""

    conditions: torch.Tensor
    mask_ids: torch.Tensor
    validity: torch.Tensor
    document_offsets: torch.Tensor
    positions: torch.Tensor
    rate_ids: torch.Tensor
    rate_count: int


def _document_rms(
    coefficients: CoefficientBatch,
    normalization_epsilon: float,
) -> torch.Tensor:
    offsets = coefficients.document_offsets
    counts = offsets.diff().to(torch.int64)
    document_ids = torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=offsets.device,
        ),
        counts,
        output_size=coefficients.bricks.shape[0],
    )
    bricks = coefficients.bricks.float()
    square_sums = bricks.new_zeros(counts.shape[0]).index_add(
        0,
        document_ids,
        bricks.square().sum(dim=-1),
    )
    scalar_counts = counts.to(bricks.dtype) * bricks.shape[-1]
    return (
        square_sums / scalar_counts
        + normalization_epsilon * normalization_epsilon
    ).sqrt()


def prepare_epsilon_successor_targets(
    patches: PackedSpectralPatches,
    coefficients: CoefficientBatch,
    *,
    relative_epsilons: tuple[float, ...],
    normalization_epsilon: float,
) -> EpsilonSuccessorTargets:
    """Measure one ordered successor-mask law per spectral content row.

    Every Morton chunk is one local quadtree node. Its four contiguous Morton
    subspans are the ordered successors. A successor is live when any valid
    coefficient in that subspan exceeds the passed document-relative epsilon.
    Targets are packed in the exact content sequence order consumed by the
    encoder; no dense spatial support plane is materialized.
    """

    framing = patches.framing
    relative = torch.tensor(
        relative_epsilons,
        dtype=torch.float32,
        device=coefficients.bricks.device,
    )
    rms = _document_rms(coefficients, normalization_epsilon)
    total_rows = int(framing.document_offsets[-1])
    masks = torch.zeros(
        total_rows,
        relative.shape[0],
        dtype=torch.int64,
        device=coefficients.bricks.device,
    )
    validity = torch.zeros(
        total_rows,
        relative.shape[0],
        dtype=torch.bool,
        device=coefficients.bricks.device,
    )
    rate_ids = torch.zeros(
        total_rows,
        dtype=torch.int64,
        device=coefficients.bricks.device,
    )
    weights = torch.tensor(
        (1, 2, 4, 8),
        dtype=torch.int64,
        device=coefficients.bricks.device,
    )
    for rate, (values, valid_counts, offsets, sequence_indices, cells) in enumerate(zip(
        patches.scale_values,
        framing.scale_valid_counts,
        framing.scale_document_offsets,
        framing.scale_sequence_indices,
        framing.cells_per_patch,
        strict=True,
    )):
        valid = (
            torch.arange(values.shape[-1], device=values.device)[None, :]
            < valid_counts[:, None]
        )
        groups = values.shape[-1] // cells
        child_magnitude = (
            values.float()
            .abs()
            .reshape(values.shape[0], groups, 4, cells // 4)
            .mul(
                valid.reshape(
                    values.shape[0], groups, 4, cells // 4
                )
            )
            .amax(dim=(1, 3))
        )
        row_rms = rms.repeat_interleave(
            offsets.diff().to(torch.int64),
            output_size=values.shape[0],
        )
        live = child_magnitude[:, None, :].gt(
            row_rms[:, None, None] * relative[None, :, None]
        )
        scale_masks = (
            live.to(torch.int64) * weights[None, None, :]
        ).sum(dim=-1)
        row_valid = valid.any(dim=-1, keepdim=True).expand(
            -1,
            relative.shape[0],
        )
        masks.index_copy_(0, sequence_indices, scale_masks)
        validity.index_copy_(0, sequence_indices, row_valid)
        rate_ids.index_fill_(0, sequence_indices, rate)
    return EpsilonSuccessorTargets(
        conditions=relative.log()[None, :, None].expand(
            total_rows,
            -1,
            -1,
        ),
        mask_ids=masks,
        validity=validity,
        document_offsets=framing.document_offsets,
        positions=framing.positions,
        rate_ids=rate_ids,
        rate_count=len(patches.scale_values),
    )


__all__ = [
    "EpsilonSuccessorTargets",
    "prepare_epsilon_successor_targets",
]
