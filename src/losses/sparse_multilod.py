"""Coefficient-native objectives for exact event-sparse multi-LOD SIT."""

from typing import NamedTuple

import torch
import torch.nn.functional as functional


class SparseMultiLODLosses(NamedTuple):
    """Losses reduced over retained events, never over dense geometry."""

    total: torch.Tensor
    coefficient: torch.Tensor
    coefficient_by_scale: torch.Tensor
    route_nll: torch.Tensor
    route_accuracy: torch.Tensor
    route_perplexity: torch.Tensor
    route_exception_fraction: torch.Tensor
    metadata_rvq_fit: torch.Tensor


def _document_mean(
    values: torch.Tensor,
    document_offsets: torch.Tensor,
) -> torch.Tensor:
    counts = document_offsets.diff().to(torch.int64)
    document_ids = torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=values.device,
        ),
        counts,
        output_size=values.shape[0],
    )
    sums = values.new_zeros(counts.shape[0]).index_add(
        0,
        document_ids,
        values,
    )
    active = counts.gt(0)
    means = sums / counts.clamp_min(1).to(values.dtype)
    return means[active].mean()


def sparse_multilod_losses(
    encoder_forward,
    decoding,
    prepared,
    *,
    route_weight: float,
    metadata_rvq_weight: float,
    accumulation_dtype: torch.dtype = torch.float32,
) -> SparseMultiLODLosses:
    """Score exact sparse coefficient events and learned tree transport.

    Exact route exceptions make decoded and target addresses identical. The
    coefficient objective can therefore compare packed rows directly, while
    route cross entropy trains those exceptions toward the six-code floor.
    A width-at-most-144 validity field is constructed per retained event; no
    tensor is indexed by image pixels or by a scale's dense capacity.
    """

    scale_row_losses = []
    scale_losses = []
    for predicted, rows, input_scale in zip(
        decoding.scale_values,
        prepared.coefficients.scales,
        prepared.event_tokens.scale_input_scales,
        strict=True,
    ):
        difference = (
            predicted.to(accumulation_dtype)
            - rows.values.to(accumulation_dtype)
        ) * input_scale.to(accumulation_dtype)
        coordinate_ids = torch.arange(
            difference.shape[-1],
            dtype=torch.int64,
            device=difference.device,
        )
        valid = coordinate_ids[None, :].lt(rows.valid_counts[:, None])
        row_loss = (
            difference.square() * valid.to(difference.dtype)
        ).sum(dim=-1) / rows.valid_counts.clamp_min(1).to(difference.dtype)
        scale_row_losses.append(row_loss)
        scale_losses.append(_document_mean(row_loss, rows.document_offsets))

    scale_major = torch.cat(tuple(scale_row_losses))
    sequence_row_losses = scale_major.new_empty(scale_major.shape).index_copy(
        0,
        torch.cat(prepared.event_tokens.scale_sequence_indices),
        scale_major,
    )
    coefficient = _document_mean(
        sequence_row_losses,
        prepared.event_tokens.content_document_offsets,
    )
    route_nll = functional.cross_entropy(
        encoder_forward.successor_logits.to(accumulation_dtype),
        encoder_forward.successor_targets,
    )
    event_count = max(encoder_forward.successor_targets.shape[0], 1)
    exception_fraction = (
        encoder_forward.encoding.route_exception_count.to(
            accumulation_dtype
        )
        / event_count
    )
    metadata_fit = encoder_forward.encoding.metadata_rvq_fit_loss.to(
        accumulation_dtype
    )
    return SparseMultiLODLosses(
        total=(
            coefficient
            + float(route_weight) * route_nll
            + float(metadata_rvq_weight) * metadata_fit
        ),
        coefficient=coefficient,
        coefficient_by_scale=torch.stack(tuple(scale_losses)),
        route_nll=route_nll,
        route_accuracy=encoder_forward.encoding.route_accuracy,
        route_perplexity=route_nll.exp(),
        route_exception_fraction=exception_fraction,
        metadata_rvq_fit=metadata_fit,
    )


__all__ = ["SparseMultiLODLosses", "sparse_multilod_losses"]
