"""Coefficient-native objectives for exact row-sparse multi-LOD SIT."""

from typing import NamedTuple

import torch
import torch.nn.functional as functional

from src.data.sparse_frontier_sampling import SparseFrontierSamplingTrace
from src.data.sparse_tree_statistics import (
    SparseTreeLaw,
    combine_sparse_tree_laws,
    sparse_tree_law_from_packed_rows,
)


class SparseMultiLODLosses(NamedTuple):
    """Losses reduced over retained rows, never over dense geometry."""

    total: torch.Tensor
    coefficient: torch.Tensor
    coefficient_by_scale: torch.Tensor
    route_nll: torch.Tensor
    route_accuracy: torch.Tensor
    route_perplexity: torch.Tensor
    route_exception_fraction: torch.Tensor
    metadata_rvq_fit: torch.Tensor


class SparseFrontierLosses(NamedTuple):
    """Causal ε-ZTC estimator quality over only visited frontier rows."""

    nll: torch.Tensor
    perplexity: torch.Tensor
    perplexity_by_scale: torch.Tensor
    accuracy: torch.Tensor
    predicted_live_fraction: torch.Tensor
    target_live_fraction: torch.Tensor
    estimator_selection_fraction: torch.Tensor
    mask_distribution_js: torch.Tensor
    row_count: int


class SparseReconstructionTreeStatistics(NamedTuple):
    """Decoded and GT sparse-tree laws without a dense support field."""

    target_scale_row_counts: torch.Tensor
    reconstructed_scale_row_counts: torch.Tensor
    scale_row_distribution_js: torch.Tensor
    reconstructed_to_target_row_ratio: torch.Tensor
    successor_mask_distribution_js: torch.Tensor
    successor_mask_accuracy: torch.Tensor
    target_successor_mask_counts: torch.Tensor
    reconstructed_successor_mask_counts: torch.Tensor
    successor_mask_correct_count: torch.Tensor
    successor_mask_row_count: int
    reconstructed_law: SparseTreeLaw


def _categorical_js(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_probability = left / left.sum().clamp_min(1.0)
    right_probability = right / right.sum().clamp_min(1.0)
    midpoint = (left_probability + right_probability) * 0.5
    return 0.5 * (
        (
            left_probability
            * (
                left_probability.clamp_min(1.0e-12).log()
                - midpoint.clamp_min(1.0e-12).log()
            )
        ).sum()
        + (
            right_probability
            * (
                right_probability.clamp_min(1.0e-12).log()
                - midpoint.clamp_min(1.0e-12).log()
            )
        ).sum()
    )


def sparse_frontier_losses(
    traces: tuple[SparseFrontierSamplingTrace, ...],
    *,
    accumulation_dtype: torch.dtype = torch.float32,
) -> SparseFrontierLosses:
    logits = torch.cat(
        tuple(logits for trace in traces for logits in trace.scale_logits)
    ).to(accumulation_dtype)
    targets = torch.cat(
        tuple(target for trace in traces for target in trace.scale_target_masks)
    ).to(torch.int64)
    selections = torch.cat(
        tuple(
            selection
            for trace in traces
            for selection in trace.scale_estimator_selections
        )
    )
    nll = functional.cross_entropy(logits, targets)
    scale_count = max(len(trace.scale_logits) for trace in traces)
    perplexity_by_scale = torch.stack(tuple(
        functional.cross_entropy(
            torch.cat(tuple(
                trace.scale_logits[scale]
                for trace in traces
                if scale < len(trace.scale_logits)
            )).to(accumulation_dtype),
            torch.cat(tuple(
                trace.scale_target_masks[scale]
                for trace in traces
                if scale < len(trace.scale_target_masks)
            )).to(torch.int64),
        ).exp()
        for scale in range(scale_count)
    ))
    predicted = logits.argmax(dim=-1)
    target_counts = torch.bincount(targets, minlength=16).to(torch.float32)
    predicted_counts = torch.bincount(predicted, minlength=16).to(torch.float32)
    return SparseFrontierLosses(
        nll=nll,
        perplexity=nll.exp(),
        perplexity_by_scale=perplexity_by_scale,
        accuracy=predicted.eq(targets).to(torch.float32).mean(),
        predicted_live_fraction=predicted.ne(0).to(torch.float32).mean(),
        target_live_fraction=targets.ne(0).to(torch.float32).mean(),
        estimator_selection_fraction=selections.to(torch.float32).mean(),
        mask_distribution_js=_categorical_js(predicted_counts, target_counts),
        row_count=targets.shape[0],
    )


def sparse_reconstruction_tree_statistics(
    decoding,
    prepared,
    traces: tuple[SparseFrontierSamplingTrace, ...],
) -> SparseReconstructionTreeStatistics:
    """Rebuild decoded ε-ZTC liveness through only physically present rows."""

    coefficients = prepared.coefficients
    scale_count = len(decoding.scale_values)
    direct_significance = []
    for values, offsets in zip(
        decoding.scale_values,
        decoding.scale_document_offsets,
        strict=True,
    ):
        document_ids = torch.repeat_interleave(
            torch.arange(
                coefficients.document_count,
                dtype=torch.int64,
                device=values.device,
            ),
            offsets.diff().to(torch.int64),
            output_size=values.shape[0],
        )
        thresholds = (
            coefficients.document_rms.to(values.device)
            * coefficients.relative_epsilon
        ).index_select(0, document_ids)
        direct_significance.append(
            values.float().abs().amax(dim=-1).gt(thresholds)
        )

    reconstructed_masks = [
        torch.zeros(
            values.shape[0],
            dtype=torch.uint8,
            device=values.device,
        )
        for values in decoding.scale_values
    ]
    reconstructed_live = list(direct_significance)
    for parent_scale in reversed(range(scale_count - 1)):
        parent_ordinals = decoding.scale_ordinals[parent_scale]
        parent_offsets = decoding.scale_document_offsets[parent_scale]
        child_ordinals = decoding.scale_ordinals[parent_scale + 1]
        child_offsets = decoding.scale_document_offsets[parent_scale + 1]
        mask = reconstructed_masks[parent_scale].to(torch.int64)
        for document in range(coefficients.document_count):
            parent_start = int(parent_offsets[document])
            parent_stop = int(parent_offsets[document + 1])
            child_start = int(child_offsets[document])
            child_stop = int(child_offsets[document + 1])
            selected = reconstructed_live[parent_scale + 1][
                child_start:child_stop
            ]
            live_children = child_ordinals[child_start:child_stop][selected]
            if parent_scale == 0:
                destinations = live_children
                bits = torch.ones_like(live_children)
            else:
                destinations = live_children.bitwise_right_shift(2)
                slots = live_children.bitwise_and(3)
                bits = torch.ones_like(slots) << slots
            document_parents = parent_ordinals[parent_start:parent_stop]
            positions = torch.searchsorted(document_parents, destinations)
            matched = positions.lt(document_parents.shape[0])
            clamped = positions.clamp(
                max=max(document_parents.shape[0] - 1, 0)
            )
            matched &= document_parents.index_select(0, clamped).eq(
                destinations
            )
            mask.index_add_(
                0,
                clamped[matched] + parent_start,
                bits[matched],
            )
        reconstructed_masks[parent_scale] = mask.to(torch.uint8)
        reconstructed_live[parent_scale] = (
            direct_significance[parent_scale] | mask.ne(0)
        )

    target_scale_counts = torch.zeros(
        scale_count,
        dtype=torch.float32,
        device=decoding.scale_values[0].device,
    )
    for trace in traces:
        counts = trace.scale_ground_truth_row_counts[:scale_count]
        target_scale_counts[: len(counts)] += target_scale_counts.new_tensor(
            counts
        )
    reconstructed_scale_counts = torch.stack(
        tuple(live.to(torch.float32).sum() for live in reconstructed_live)
    )
    target_masks = torch.cat(tuple(
        torch.cat(tuple(
            trace.scale_target_masks[scale]
            for trace in traces
            if scale < len(trace.scale_target_masks)
        ))
        for scale in range(scale_count)
    )).to(torch.int64)
    predicted_masks = torch.cat(tuple(reconstructed_masks)).to(torch.int64)
    target_mask_counts = torch.bincount(
        target_masks,
        minlength=16,
    ).to(torch.float32)
    predicted_mask_counts = torch.bincount(
        predicted_masks,
        minlength=16,
    ).to(torch.float32)
    return SparseReconstructionTreeStatistics(
        target_scale_row_counts=target_scale_counts,
        reconstructed_scale_row_counts=reconstructed_scale_counts,
        scale_row_distribution_js=_categorical_js(
            reconstructed_scale_counts,
            target_scale_counts,
        ),
        reconstructed_to_target_row_ratio=(
            reconstructed_scale_counts.sum()
            / target_scale_counts.sum().clamp_min(1.0)
        ),
        successor_mask_distribution_js=_categorical_js(
            predicted_mask_counts,
            target_mask_counts,
        ),
        successor_mask_accuracy=predicted_masks.eq(target_masks).to(
            torch.float32
        ).mean(),
        target_successor_mask_counts=target_mask_counts,
        reconstructed_successor_mask_counts=predicted_mask_counts,
        successor_mask_correct_count=predicted_masks.eq(target_masks).to(
            torch.float32
        ).sum(),
        successor_mask_row_count=target_masks.shape[0],
        reconstructed_law=sparse_tree_law_from_packed_rows(
            scale_document_offsets=decoding.scale_document_offsets,
            scale_live_rows=reconstructed_live,
            scale_successor_masks=reconstructed_masks,
        ),
    )


def combine_sparse_reconstruction_tree_statistics(
    statistics: tuple[SparseReconstructionTreeStatistics, ...],
) -> SparseReconstructionTreeStatistics:
    """Combine token-bounded microbatches into one exact update statistic."""

    if not statistics:
        raise ValueError("at least one sparse reconstruction statistic is required")
    scale_count = max(
        value.target_scale_row_counts.shape[0] for value in statistics
    )
    target_scale_counts = statistics[0].target_scale_row_counts.new_zeros(
        scale_count
    )
    reconstructed_scale_counts = target_scale_counts.clone()
    for value in statistics:
        target_scale_counts[: value.target_scale_row_counts.shape[0]].add_(
            value.target_scale_row_counts
        )
        reconstructed_scale_counts[
            : value.reconstructed_scale_row_counts.shape[0]
        ].add_(value.reconstructed_scale_row_counts)
    target_mask_counts = torch.stack(tuple(
        value.target_successor_mask_counts for value in statistics
    )).sum(dim=0)
    reconstructed_mask_counts = torch.stack(tuple(
        value.reconstructed_successor_mask_counts for value in statistics
    )).sum(dim=0)
    correct = torch.stack(tuple(
        value.successor_mask_correct_count for value in statistics
    )).sum()
    row_count = sum(value.successor_mask_row_count for value in statistics)
    return SparseReconstructionTreeStatistics(
        target_scale_row_counts=target_scale_counts,
        reconstructed_scale_row_counts=reconstructed_scale_counts,
        scale_row_distribution_js=_categorical_js(
            reconstructed_scale_counts,
            target_scale_counts,
        ),
        reconstructed_to_target_row_ratio=(
            reconstructed_scale_counts.sum()
            / target_scale_counts.sum().clamp_min(1.0)
        ),
        successor_mask_distribution_js=_categorical_js(
            reconstructed_mask_counts,
            target_mask_counts,
        ),
        successor_mask_accuracy=correct / max(row_count, 1),
        target_successor_mask_counts=target_mask_counts,
        reconstructed_successor_mask_counts=reconstructed_mask_counts,
        successor_mask_correct_count=correct,
        successor_mask_row_count=row_count,
        reconstructed_law=combine_sparse_tree_laws(tuple(
            value.reconstructed_law for value in statistics
        )),
    )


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
    """Score exact sparse coefficient rows and learned tree transport.

    Exact route exceptions make decoded and target addresses identical. The
    coefficient objective can therefore compare packed rows directly, while
    route cross entropy trains those exceptions toward the six-code floor.
    A width-at-most-144 validity field is constructed per retained row; no
    tensor is indexed by image pixels or by a scale's dense capacity.
    """

    scale_row_losses = []
    scale_losses = []
    for predicted, rows, input_scale in zip(
        decoding.scale_values,
        prepared.coefficients.scales,
        prepared.coefficient_tokens.scale_input_scales,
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
        torch.cat(prepared.coefficient_tokens.scale_sequence_indices),
        scale_major,
    )
    coefficient = _document_mean(
        sequence_row_losses,
        prepared.coefficient_tokens.content_document_offsets,
    )
    route_nll = functional.cross_entropy(
        encoder_forward.successor_logits.to(accumulation_dtype),
        encoder_forward.successor_targets,
    )
    row_count = max(encoder_forward.successor_targets.shape[0], 1)
    exception_fraction = (
        encoder_forward.encoding.route_exception_count.to(
            accumulation_dtype
        )
        / row_count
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


__all__ = [
    "SparseFrontierLosses",
    "SparseReconstructionTreeStatistics",
    "SparseMultiLODLosses",
    "combine_sparse_reconstruction_tree_statistics",
    "sparse_frontier_losses",
    "sparse_reconstruction_tree_statistics",
    "sparse_multilod_losses",
]
