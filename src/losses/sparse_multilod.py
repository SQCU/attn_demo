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
    policy_route_nll: torch.Tensor
    policy_route_accuracy: torch.Tensor
    route_missed_support_nll: torch.Tensor
    route_excess_support_nll: torch.Tensor
    policy_route_missed_support_nll: torch.Tensor
    policy_route_excess_support_nll: torch.Tensor
    support_false_negative_fraction: torch.Tensor
    support_excess_to_target_fraction: torch.Tensor
    executed_to_target_row_ratio: torch.Tensor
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
    executed_law: SparseTreeLaw
    decoded_coefficient_law: SparseTreeLaw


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
    on_policy_targets,
) -> SparseReconstructionTreeStatistics:
    """Measure the learned B execution against its sampled sparse target."""

    coefficients = prepared.coefficients
    scale_count = max(
        len(decoding.scale_values),
        len(coefficients.scales),
    )

    target_scale_counts = torch.zeros(
        scale_count,
        dtype=torch.float32,
        device=decoding.scale_values[0].device,
    )
    target_scale_counts[: len(coefficients.scales)] = target_scale_counts.new_tensor(
        tuple(rows.row_count for rows in coefficients.scales)
    )
    reconstructed_scale_counts = target_scale_counts.new_zeros(scale_count)
    reconstructed_scale_counts[: len(decoding.scale_values)] = (
        target_scale_counts.new_tensor(
            tuple(values.shape[0] for values in decoding.scale_values)
        )
    )
    target_masks = torch.cat(tuple(
        rows.successor_masks for rows in coefficients.scales
    )).to(torch.int64)
    predicted_masks = torch.cat(
        decoding.scale_successor_masks
    ).to(torch.int64)
    target_mask_counts = torch.bincount(
        target_masks,
        minlength=16,
    ).to(torch.float32)
    predicted_mask_counts = torch.bincount(
        predicted_masks,
        minlength=16,
    ).to(torch.float32)
    correct = target_scale_counts.new_zeros(())
    comparison_rows = 0
    document_count = coefficients.document_count
    reference_offsets = coefficients.scales[0].document_offsets
    for scale in range(scale_count):
        if scale < len(decoding.scale_ordinals):
            predicted_ordinals = decoding.scale_ordinals[scale]
            predicted_offsets = decoding.scale_document_offsets[scale]
            predicted_scale_masks = decoding.scale_successor_masks[scale]
        else:
            predicted_ordinals = coefficients.scales[scale].ordinals[:0]
            predicted_offsets = reference_offsets.new_zeros(document_count + 1)
            predicted_scale_masks = coefficients.scales[
                scale
            ].successor_masks[:0]
        if scale < len(coefficients.scales):
            rows = coefficients.scales[scale]
            target_ordinals = rows.ordinals
            target_offsets = rows.document_offsets
            target_scale_masks = rows.successor_masks
        else:
            target_ordinals = predicted_ordinals[:0]
            target_offsets = reference_offsets.new_zeros(document_count + 1)
            target_scale_masks = predicted_scale_masks[:0]
        predicted_indices, target_indices, union_documents = (
            _sparse_address_union(
                predicted_ordinals,
                predicted_offsets,
                target_ordinals,
                target_offsets,
            )
        )
        union_predicted_masks = torch.zeros(
            union_documents.shape[0],
            dtype=torch.int64,
            device=union_documents.device,
        ).index_copy(
            0, predicted_indices, predicted_scale_masks.to(torch.int64)
        )
        union_target_masks = torch.zeros_like(union_predicted_masks).index_copy(
            0, target_indices, target_scale_masks.to(torch.int64)
        )
        predicted_present = torch.zeros_like(
            union_predicted_masks, dtype=torch.bool
        ).index_fill(0, predicted_indices, True)
        target_present = torch.zeros_like(predicted_present).index_fill(
            0, target_indices, True
        )
        correct.add_(
            (
                predicted_present
                & target_present
                & union_predicted_masks.eq(union_target_masks)
            ).to(torch.float32).sum()
        )
        comparison_rows += union_documents.shape[0]
    executed_live = tuple(
        torch.ones(
            values.shape[0], dtype=torch.bool, device=values.device
        )
        for values in decoding.scale_values
    )
    direct_significance = []
    for values, offsets, valid_counts in zip(
        decoding.scale_values,
        decoding.scale_document_offsets,
        on_policy_targets.scale_valid_counts[: len(decoding.scale_values)],
        strict=True,
    ):
        document_ids = _row_document_ids(offsets, values.shape[0])
        thresholds = (
            coefficients.document_rms.to(values.device)
            * coefficients.relative_epsilon
        ).index_select(0, document_ids)
        coordinates = torch.arange(
            values.shape[-1],
            dtype=torch.int64,
            device=values.device,
        )
        valid = coordinates[None, :].lt(valid_counts[:, None])
        magnitude = torch.where(
            valid,
            values.float().abs(),
            torch.zeros((), dtype=torch.float32, device=values.device),
        ).amax(dim=-1)
        direct_significance.append(magnitude.gt(thresholds))
    decoded_masks = [
        torch.zeros_like(masks, dtype=torch.uint8)
        for masks in decoding.scale_successor_masks
    ]
    decoded_live = list(direct_significance)
    for parent_scale in reversed(range(len(decoded_live) - 1)):
        parent_ordinals = decoding.scale_ordinals[parent_scale]
        parent_offsets = decoding.scale_document_offsets[parent_scale]
        child_ordinals = decoding.scale_ordinals[parent_scale + 1]
        child_offsets = decoding.scale_document_offsets[parent_scale + 1]
        parent_documents = _row_document_ids(
            parent_offsets, parent_ordinals.shape[0]
        )
        child_documents = _row_document_ids(
            child_offsets, child_ordinals.shape[0]
        )
        child_is_live = decoded_live[parent_scale + 1]
        live_child_ordinals = child_ordinals[child_is_live]
        live_child_documents = child_documents[child_is_live]
        if parent_scale == 0:
            destinations = live_child_ordinals
            bits = torch.ones_like(destinations)
        else:
            destinations = live_child_ordinals.bitwise_right_shift(2)
            bits = torch.ones_like(destinations) << (
                live_child_ordinals.bitwise_and(3)
            )
        addresses = torch.cat((
            torch.stack((parent_documents, parent_ordinals), dim=-1),
            torch.stack((live_child_documents, destinations), dim=-1),
        ))
        _, inverse = torch.unique(
            addresses,
            dim=0,
            sorted=True,
            return_inverse=True,
        )
        parent_union_indices = inverse[: parent_ordinals.shape[0]]
        child_union_indices = inverse[parent_ordinals.shape[0] :]
        union_to_parent = torch.full(
            (addresses.shape[0],),
            -1,
            dtype=torch.int64,
            device=inverse.device,
        ).index_copy(
            0,
            parent_union_indices,
            torch.arange(
                parent_ordinals.shape[0],
                dtype=torch.int64,
                device=inverse.device,
            ),
        )
        parent_positions = union_to_parent.index_select(
            0, child_union_indices
        )
        matched = parent_positions.ge(0)
        mask = decoded_masks[parent_scale].to(torch.int64).index_add(
            0,
            parent_positions[matched],
            bits[matched],
        )
        decoded_masks[parent_scale] = mask.to(torch.uint8)
        decoded_live[parent_scale] = (
            direct_significance[parent_scale] | mask.ne(0)
        )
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
        successor_mask_accuracy=correct / max(comparison_rows, 1),
        target_successor_mask_counts=target_mask_counts,
        reconstructed_successor_mask_counts=predicted_mask_counts,
        successor_mask_correct_count=correct,
        successor_mask_row_count=comparison_rows,
        executed_law=sparse_tree_law_from_packed_rows(
            scale_document_offsets=decoding.scale_document_offsets,
            scale_live_rows=executed_live,
            scale_successor_masks=decoding.scale_successor_masks,
        ),
        decoded_coefficient_law=sparse_tree_law_from_packed_rows(
            scale_document_offsets=decoding.scale_document_offsets,
            scale_live_rows=decoded_live,
            scale_successor_masks=decoded_masks,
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
        executed_law=combine_sparse_tree_laws(tuple(
            value.executed_law for value in statistics
        )),
        decoded_coefficient_law=combine_sparse_tree_laws(tuple(
            value.decoded_coefficient_law for value in statistics
        )),
    )


def _row_document_ids(
    offsets: torch.Tensor,
    row_count: int,
) -> torch.Tensor:
    counts = offsets.diff().to(torch.int64)
    return torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=offsets.device,
        ),
        counts,
        output_size=row_count,
    )


def _sparse_address_union(
    predicted_ordinals: torch.Tensor,
    predicted_offsets: torch.Tensor,
    target_ordinals: torch.Tensor,
    target_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Join two packed sparse scales in O(stored rows), never capacity."""

    if predicted_offsets.shape[0] != target_offsets.shape[0]:
        raise ValueError("predicted and target packs have different documents")
    predicted_documents = _row_document_ids(
        predicted_offsets,
        predicted_ordinals.shape[0],
    )
    target_documents = _row_document_ids(
        target_offsets,
        target_ordinals.shape[0],
    )
    addresses = torch.cat((
        torch.stack((predicted_documents, predicted_ordinals), dim=-1),
        torch.stack((target_documents, target_ordinals), dim=-1),
    ))
    unique, inverse = torch.unique(
        addresses,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    predicted_union_indices = inverse[: predicted_ordinals.shape[0]]
    target_union_indices = inverse[predicted_ordinals.shape[0] :]
    return (
        predicted_union_indices,
        target_union_indices,
        unique[:, 0],
    )


def _route_bit_losses(
    logits: torch.Tensor,
    targets: torch.Tensor,
    accumulation_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably charge false-negative and false-positive child bits."""

    probabilities = logits.to(accumulation_dtype).softmax(dim=-1)
    masks = torch.arange(16, dtype=torch.int64, device=logits.device)
    slots = torch.arange(4, dtype=torch.int64, device=logits.device)
    category_bits = masks[:, None].bitwise_right_shift(
        slots[None, :]
    ).bitwise_and(1).to(accumulation_dtype)
    predicted_bits = probabilities @ category_bits
    target_bits = targets.to(torch.int64)[:, None].bitwise_right_shift(
        slots[None, :]
    ).bitwise_and(1).to(accumulation_dtype)
    tiny = torch.finfo(accumulation_dtype).tiny
    missed = -predicted_bits.clamp_min(tiny).log() * target_bits
    excess = -(1.0 - predicted_bits).clamp_min(tiny).log() * (
        1.0 - target_bits
    )
    return (
        missed.sum() / target_bits.sum().clamp_min(1.0),
        excess.sum() / (1.0 - target_bits).sum().clamp_min(1.0),
    )


def sparse_multilod_losses(
    encoder_forward,
    decoding,
    prepared,
    *,
    route_weight: float,
    metadata_rvq_weight: float,
    accumulation_dtype: torch.dtype = torch.float32,
) -> SparseMultiLODLosses:
    """Score the learned B execution, including its topology mistakes.

    The encoder supplies coefficient targets gathered at exactly the B-policy
    addresses.  A missed target address is scored as an implicit-zero decode;
    an excess executed address has an explicit zero target.  The categorical
    route objective and its child-bit miss/excess terms provide gradients for
    the discrete policy mistakes.  No exact route repair or dense support mask
    participates.
    """

    scale_losses = []
    coefficients = prepared.coefficients
    target_row_total = 0
    predicted_row_total = 0
    reference = coefficients.scales[0].values
    missed_row_total = torch.zeros(
        (), dtype=torch.int64, device=reference.device
    )
    excess_row_total = torch.zeros_like(missed_row_total)
    document_loss_sums = torch.zeros(
        prepared.coefficients.document_count,
        dtype=accumulation_dtype,
        device=reference.device,
    )
    document_loss_counts = torch.zeros(
        prepared.coefficients.document_count,
        dtype=torch.int64,
        device=reference.device,
    )
    policy_targets = encoder_forward.on_policy_targets
    scale_count = max(
        len(decoding.scale_values),
        len(prepared.coefficients.scales),
    )
    for scale in range(scale_count):
        scale_document_sums = document_loss_sums.new_zeros(
            prepared.coefficients.document_count
        )
        scale_document_counts = torch.zeros(
            prepared.coefficients.document_count,
            dtype=torch.int64,
            device=reference.device,
        )
        if scale < len(decoding.scale_values):
            predicted = decoding.scale_values[scale]
            predicted_offsets = decoding.scale_document_offsets[scale]
            executed_target = policy_targets.scale_values[scale]
            executed_valid_counts = policy_targets.scale_valid_counts[scale]
            executed_present = policy_targets.scale_present[scale]
            executed_document_ids = _row_document_ids(
                predicted_offsets,
                predicted.shape[0],
            )
            target_document_scales = (
                prepared.coefficient_tokens.document_scale_input_scales
            )
            if scale < target_document_scales.shape[1]:
                loss_document_scales = target_document_scales[:, scale]
            else:
                loss_document_scales = coefficients.document_rms.float().clamp_min(
                    torch.finfo(torch.float32).tiny
                ).reciprocal()
            loss_input_scale = loss_document_scales.index_select(
                0, executed_document_ids
            ).to(accumulation_dtype)[:, None]
            difference = (
                predicted.to(accumulation_dtype)
                - executed_target.to(accumulation_dtype)
            ) * loss_input_scale
            coordinate_ids = torch.arange(
                difference.shape[-1],
                dtype=torch.int64,
                device=difference.device,
            )
            executed_valid = coordinate_ids[None, :].lt(
                executed_valid_counts[:, None]
            )
            executed_row_loss = (
                difference.square() * executed_valid.to(difference.dtype)
            ).sum(dim=-1) / executed_valid_counts.clamp_min(1).to(
                difference.dtype
            )
            scale_document_sums = scale_document_sums.index_add(
                0, executed_document_ids, executed_row_loss
            )
            scale_document_counts.index_add_(
                0,
                executed_document_ids,
                torch.ones_like(executed_document_ids),
            )
            predicted_row_total += predicted.shape[0]
            excess_row_total.add_((~executed_present).sum())

        if scale < len(prepared.coefficients.scales):
            rows = prepared.coefficients.scales[scale]
            ground_truth_selected = policy_targets.ground_truth_selected[scale]
            document_input_scales = (
                prepared.coefficient_tokens.document_scale_input_scales[
                    :, scale
                ].to(accumulation_dtype)
            )
            ground_truth_document_ids = _row_document_ids(
                rows.document_offsets,
                rows.values.shape[0],
            )
            missed = ~ground_truth_selected
            missed_values = rows.values[missed].to(accumulation_dtype)
            missed_valid_counts = rows.valid_counts[missed]
            missed_document_ids = ground_truth_document_ids[missed]
            missed_input_scale = document_input_scales.index_select(
                0, missed_document_ids
            )
            missed_difference = missed_values * missed_input_scale[:, None]
            missed_coordinate_ids = torch.arange(
                missed_difference.shape[-1],
                dtype=torch.int64,
                device=missed_difference.device,
            )
            missed_valid = missed_coordinate_ids[None, :].lt(
                missed_valid_counts[:, None]
            )
            missed_row_loss = (
                missed_difference.square()
                * missed_valid.to(missed_difference.dtype)
            ).sum(dim=-1) / missed_valid_counts.clamp_min(1).to(
                missed_difference.dtype
            )
            scale_document_sums = scale_document_sums.index_add(
                0, missed_document_ids, missed_row_loss
            )
            scale_document_counts.index_add_(
                0,
                missed_document_ids,
                torch.ones_like(missed_document_ids),
            )
            target_row_total += rows.values.shape[0]
            missed_row_total.add_(missed.sum())

        active_documents = scale_document_counts.gt(0)
        scale_document_means = (
            scale_document_sums
            / scale_document_counts.clamp_min(1).to(
                scale_document_sums.dtype
            )
        )
        scale_losses.append(
            scale_document_means.sum()
            / active_documents.sum().clamp_min(1).to(
                scale_document_sums.dtype
            )
        )
        document_loss_sums = document_loss_sums + scale_document_sums
        document_loss_counts.add_(scale_document_counts)

    coefficient = (
        document_loss_sums
        / document_loss_counts.to(document_loss_sums.dtype)
    ).mean()
    route_nll = functional.cross_entropy(
        encoder_forward.successor_logits.to(accumulation_dtype),
        encoder_forward.successor_targets,
    )
    missed_support_nll, excess_support_nll = _route_bit_losses(
        encoder_forward.successor_logits,
        encoder_forward.successor_targets,
        accumulation_dtype,
    )
    policy_route_nll = functional.cross_entropy(
        encoder_forward.policy_successor_logits.to(accumulation_dtype),
        encoder_forward.policy_successor_targets,
    )
    (
        policy_missed_support_nll,
        policy_excess_support_nll,
    ) = _route_bit_losses(
        encoder_forward.policy_successor_logits,
        encoder_forward.policy_successor_targets,
        accumulation_dtype,
    )
    metadata_fit = encoder_forward.encoding.metadata_rvq_fit_loss.to(
        accumulation_dtype
    )
    return SparseMultiLODLosses(
        total=(
            coefficient
            + float(route_weight) * (
                0.5 * (route_nll + policy_route_nll)
                + 0.25 * (
                    missed_support_nll
                    + excess_support_nll
                    + policy_missed_support_nll
                    + policy_excess_support_nll
                )
            )
            + float(metadata_rvq_weight) * metadata_fit
        ),
        coefficient=coefficient,
        coefficient_by_scale=torch.stack(tuple(scale_losses)),
        route_nll=route_nll,
        route_accuracy=encoder_forward.encoding.route_accuracy,
        route_perplexity=route_nll.exp(),
        policy_route_nll=policy_route_nll,
        policy_route_accuracy=(
            encoder_forward.policy_successor_logits.argmax(dim=-1)
            .eq(encoder_forward.policy_successor_targets)
            .to(torch.float32)
            .mean()
        ),
        route_missed_support_nll=missed_support_nll,
        route_excess_support_nll=excess_support_nll,
        policy_route_missed_support_nll=policy_missed_support_nll,
        policy_route_excess_support_nll=policy_excess_support_nll,
        support_false_negative_fraction=(
            missed_row_total.to(accumulation_dtype)
            / target_row_total
        ),
        support_excess_to_target_fraction=(
            excess_row_total.to(accumulation_dtype)
            / target_row_total
        ),
        executed_to_target_row_ratio=coefficient.new_tensor(
            predicted_row_total / target_row_total
        ),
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
