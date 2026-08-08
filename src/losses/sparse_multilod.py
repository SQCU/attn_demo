"""Coefficient-native objectives for exact row-sparse multi-LOD SIT."""

from collections.abc import Mapping
from typing import NamedTuple

import torch
import torch.nn.functional as functional

from src.data.sparse_frontier_sampling import SparseFrontierSamplingTraceBatch
from src.data.sparse_ordered_lookup import sparse_ordered_lookup
from src.data.sparse_tree_statistics import (
    SparseTreeLaw,
    combine_sparse_tree_laws,
    sparse_tree_law_from_packed_rows,
)
from .spectral_support_preserving import support_preserving_prefix_losses


class SparseMultiLODLosses(NamedTuple):
    """Losses reduced over retained rows, never over dense geometry."""

    total: torch.Tensor
    coefficient: torch.Tensor
    coefficient_by_scale: torch.Tensor
    visited_public_policy_route_nll: torch.Tensor
    visited_public_policy_route_accuracy: torch.Tensor
    ground_truth_false_negative_fraction: torch.Tensor
    executed_excess_to_ground_truth_fraction: torch.Tensor
    executed_to_ground_truth_row_ratio: torch.Tensor
    metadata_rvq_fit: torch.Tensor
    route_rvq_fit: torch.Tensor
    support_prefix: torch.Tensor
    support_band_relative: torch.Tensor
    support_inactive_leakage: torch.Tensor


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
    successor_mask_row_count: torch.Tensor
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
    trace: SparseFrontierSamplingTraceBatch,
    *,
    accumulation_dtype: torch.dtype = torch.float32,
) -> SparseFrontierLosses:
    logits = torch.cat(trace.scale_logits).to(accumulation_dtype)
    targets = torch.cat(trace.scale_target_masks).to(torch.int64)
    selections = torch.cat(trace.scale_estimator_selections)
    nll = functional.cross_entropy(logits, targets)
    perplexity_by_scale = torch.stack(tuple(
        functional.cross_entropy(
            logits_by_scale.to(accumulation_dtype),
            targets_by_scale.to(torch.int64),
        ).exp()
        for logits_by_scale, targets_by_scale in zip(
            trace.scale_logits,
            trace.scale_target_masks,
            strict=True,
        )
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
    """Measure the learned B execution against the corpus tree."""

    coefficients = prepared.ground_truth_coefficients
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
    reconstructed_scale_counts[: len(decoding.scale_values)] = torch.stack(
        tuple(
            target_scale_counts.new_tensor(values.shape[0])
            for values in decoding.scale_values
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
    comparison_rows = torch.zeros(
        (), dtype=torch.int64, device=target_scale_counts.device
    )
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
        predicted_documents = _row_document_ids(
            predicted_offsets, predicted_ordinals.shape[0]
        )
        target_documents = _row_document_ids(
            target_offsets, target_ordinals.shape[0]
        )
        if target_ordinals.shape[0] == 0:
            matched = torch.zeros_like(
                predicted_ordinals, dtype=torch.bool
            )
        else:
            target_positions, matched = sparse_ordered_lookup(
                predicted_documents,
                predicted_ordinals,
                target_documents,
                target_ordinals,
            )
            correct.add_(
                (
                    predicted_scale_masks.eq(
                        target_scale_masks.index_select(
                            0, target_positions.clamp_min(0)
                        )
                    )
                    & matched
                ).to(torch.float32).sum()
            )
        comparison_rows.add_(
            predicted_ordinals.shape[0]
            + target_ordinals.shape[0]
            - matched.sum()
        )
    executed_live = tuple(
        torch.ones(values.shape[0], dtype=torch.bool, device=values.device)
        for values in decoding.scale_values
    )
    direct_significance = []
    capacity_document_offsets = []
    for values, offsets, valid_counts in zip(
        decoding.scale_values,
        decoding.scale_document_offsets,
        on_policy_targets.scale_valid_counts[: len(decoding.scale_values)],
        strict=True,
    ):
        capacity_document_offsets.append(offsets)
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
        parent_offsets = capacity_document_offsets[parent_scale]
        child_ordinals = decoding.scale_ordinals[parent_scale + 1]
        child_offsets = capacity_document_offsets[parent_scale + 1]
        parent_documents = _row_document_ids(
            parent_offsets, parent_ordinals.shape[0]
        )
        child_documents = _row_document_ids(
            child_offsets, child_ordinals.shape[0]
        )
        child_is_live = decoded_live[parent_scale + 1]
        if parent_scale == 0:
            destinations = child_ordinals
            bits = child_is_live.to(torch.int64)
        else:
            destinations = child_ordinals.bitwise_right_shift(2)
            bits = child_is_live.to(torch.int64) << (
                child_ordinals.bitwise_and(3)
            )
        if parent_ordinals.shape[0] == 0:
            mask = decoded_masks[parent_scale].to(torch.int64)
        else:
            parent_positions, matched = sparse_ordered_lookup(
                child_documents,
                destinations,
                parent_documents,
                parent_ordinals,
            )
            mask = decoded_masks[parent_scale].to(torch.int64).index_add(
                0,
                parent_positions.clamp_min(0),
                bits * matched.to(bits.dtype),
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
        successor_mask_accuracy=(
            correct / comparison_rows.clamp_min(1).to(correct.dtype)
        ),
        target_successor_mask_counts=target_mask_counts,
        reconstructed_successor_mask_counts=predicted_mask_counts,
        successor_mask_correct_count=correct,
        successor_mask_row_count=comparison_rows,
        executed_law=sparse_tree_law_from_packed_rows(
            scale_document_offsets=capacity_document_offsets,
            scale_live_rows=executed_live,
            scale_successor_masks=decoding.scale_successor_masks,
        ),
        decoded_coefficient_law=sparse_tree_law_from_packed_rows(
            scale_document_offsets=capacity_document_offsets,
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
    row_count = torch.stack(tuple(
        value.successor_mask_row_count for value in statistics
    )).sum()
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
        successor_mask_accuracy=(
            correct / row_count.clamp_min(1).to(correct.dtype)
        ),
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


def sparse_multilod_losses(
    encoder_forward,
    decoding,
    prepared,
    *,
    configuration: Mapping[str, object],
    route_weight: float,
    metadata_rvq_weight: float,
    accumulation_dtype: torch.dtype = torch.float32,
) -> SparseMultiLODLosses:
    """Score the learned B execution, including its topology mistakes.

    The corpus rows define coefficient and categorical ZTC targets.
    A missed target address is scored as an implicit-zero decode; an excess
    executed address has an explicit zero target.  B receives one categorical
    route likelihood, while A is trained by its separate frontier likelihood.
    No sampled route becomes a label and no repair mask participates.
    """

    if str(configuration["name"]) != (
        "epsilon_energy_balanced_support_preserving_prefix"
    ):
        raise ValueError(
            "sparse multi-LOD training requires the configured "
            "support-preserving objective"
        )
    aligned_predictions = []
    target_validity = []
    target_valid_coefficients = []
    coefficients = prepared.ground_truth_coefficients
    target_row_total = 0
    reference = coefficients.scales[0].values
    predicted_row_total = torch.zeros(
        (), dtype=torch.int64, device=reference.device
    )
    missed_row_total = torch.zeros(
        (), dtype=torch.int64, device=reference.device
    )
    excess_row_total = torch.zeros_like(missed_row_total)
    policy_targets = encoder_forward.on_policy_targets
    scale_count = len(prepared.ground_truth_coefficients.scales)
    for scale in range(scale_count):
        if scale < len(decoding.scale_values):
            predicted = decoding.scale_values[scale]
            executed_present = policy_targets.scale_present[scale]
            predicted_row_total.add_(executed_present.numel())
            excess_row_total.add_((~executed_present).sum())

        if scale < len(prepared.ground_truth_coefficients.scales):
            rows = prepared.ground_truth_coefficients.scales[scale]
            ground_truth_selected = policy_targets.ground_truth_selected[scale]
            ground_truth_document_ids = _row_document_ids(
                rows.document_offsets,
                rows.values.shape[0],
            )
            coordinate_ids = torch.arange(
                rows.values.shape[-1],
                dtype=torch.int64,
                device=rows.values.device,
            )
            validity = coordinate_ids[None, :].lt(
                rows.valid_counts.to(torch.int64)[:, None]
            )
            target_validity.append(validity)
            target_valid_coefficients.append(rows.valid_counts)
            if scale < len(decoding.scale_values):
                predicted_documents = _row_document_ids(
                    torch.cat((
                        decoding.scale_document_offsets[scale][:-1],
                        decoding.scale_document_offsets[scale].new_full(
                            (1,), decoding.scale_values[scale].shape[0]
                        ),
                    )),
                    decoding.scale_values[scale].shape[0],
                )
                if decoding.scale_values[scale].shape[0] == 0:
                    aligned = torch.zeros_like(rows.values)
                else:
                    prediction_indices, prediction_present = (
                        sparse_ordered_lookup(
                            ground_truth_document_ids,
                            rows.ordinals,
                            predicted_documents,
                            decoding.scale_ordinals[scale],
                        )
                    )
                    gathered_prediction = decoding.scale_values[
                        scale
                    ].index_select(0, prediction_indices)
                    aligned = torch.where(
                        prediction_present[:, None],
                        gathered_prediction,
                        torch.zeros_like(gathered_prediction),
                    )
            else:
                aligned = torch.zeros_like(rows.values)
            aligned_predictions.append(aligned)
            missed = ~ground_truth_selected
            target_row_total += rows.values.shape[0]
            missed_row_total.add_(missed.sum())

    stable_scale_losses = []
    for prediction, rows, validity in zip(
        aligned_predictions,
        prepared.ground_truth_coefficients.scales,
        target_validity,
        strict=True,
    ):
        document_ids = _row_document_ids(
            rows.document_offsets,
            rows.values.shape[0],
        )
        row_square_error = (
            (prediction.to(accumulation_dtype) - rows.values.to(
                accumulation_dtype
            )).square()
            * validity.to(accumulation_dtype)
        ).sum(dim=-1)
        document_square_error = row_square_error.new_zeros(
            prepared.ground_truth_coefficients.document_count
        ).index_add(0, document_ids, row_square_error)
        document_scalar_count = row_square_error.new_zeros(
            prepared.ground_truth_coefficients.document_count
        ).index_add(
            0,
            document_ids,
            rows.valid_counts.to(accumulation_dtype),
        )
        active = document_scalar_count.gt(0)
        stable_scale_losses.append(
            ((
                document_square_error
                / document_scalar_count.clamp_min(1.0)
            ) * active.to(document_square_error.dtype)).sum()
            / active.sum().clamp_min(1).to(document_square_error.dtype)
        )
    scale_losses = stable_scale_losses
    support_configuration = dict(configuration)
    configured_scale_weights = tuple(
        float(value) for value in configuration.get("scale_weights", (1.0,))
    )
    configured_leakage_weights = tuple(
        float(value)
        for value in configuration.get(
            "inactive_leakage_scale_weights", (1.0,)
        )
    )
    support_configuration["scale_weights"] = [
        configured_scale_weights[
            min(scale, len(configured_scale_weights) - 1)
        ]
        for scale in range(scale_count)
    ]
    support_configuration["inactive_leakage_scale_weights"] = [
        configured_leakage_weights[
            min(scale, len(configured_leakage_weights) - 1)
        ]
        for scale in range(scale_count)
    ]
    support = support_preserving_prefix_losses(
        tuple(aligned_predictions),
        {
            "target_scale_values": tuple(
                rows.values
                for rows in prepared.ground_truth_coefficients.scales
            ),
            "scale_document_offsets": tuple(
                rows.document_offsets
                for rows in prepared.ground_truth_coefficients.scales
            ),
            "scale_validity": tuple(target_validity),
            "scale_valid_coefficients": tuple(
                target_valid_coefficients
            ),
            "document_rms_square": (
                prepared.ground_truth_coefficients.document_rms.float().square()
            ),
        },
        configuration=support_configuration,
        accumulation_dtype=accumulation_dtype,
    )
    # The support objective is reduced over the corpus GT row set. False
    # positives are scored separately against zero and normalized by the same
    # GT scalar count; they can never enlarge their own denominator.
    excess_energy = reference.new_zeros((), dtype=accumulation_dtype)
    target_scalar_count = sum(
        rows.valid_counts.to(accumulation_dtype).sum()
        for rows in prepared.ground_truth_coefficients.scales
    ).clamp_min(1.0)
    for scale, predicted in enumerate(decoding.scale_values):
        present = policy_targets.scale_present[scale]
        valid_counts = policy_targets.scale_valid_counts[scale]
        coordinates = torch.arange(
            predicted.shape[-1],
            dtype=torch.int64,
            device=predicted.device,
        )
        valid = coordinates[None, :].lt(valid_counts[:, None])
        excess_energy = excess_energy + (
            predicted.to(accumulation_dtype).square()
            * valid.to(accumulation_dtype)
            * (~present)[:, None].to(accumulation_dtype)
        ).sum()
    coefficient = support.total.mean() + excess_energy / target_scalar_count
    visited_policy_route_nll = functional.cross_entropy(
        encoder_forward.policy_successor_logits.to(accumulation_dtype),
        encoder_forward.policy_successor_targets,
    )
    metadata_fit = encoder_forward.encoding.metadata_rvq_fit_loss.to(
        accumulation_dtype
    )
    route_fit = encoder_forward.encoding.route_fit_loss.to(
        accumulation_dtype
    )
    return SparseMultiLODLosses(
        total=(
            coefficient
            + float(route_weight) * visited_policy_route_nll
            + float(metadata_rvq_weight) * metadata_fit
            + float(route_weight) * route_fit
        ),
        coefficient=coefficient,
        coefficient_by_scale=torch.stack(tuple(scale_losses)),
        visited_public_policy_route_nll=visited_policy_route_nll,
        visited_public_policy_route_accuracy=(
            encoder_forward.policy_successor_logits.argmax(dim=-1)
            .eq(encoder_forward.policy_successor_targets)
            .to(torch.float32)
            .mean()
        ),
        ground_truth_false_negative_fraction=(
            missed_row_total.to(accumulation_dtype)
            / target_row_total
        ),
        executed_excess_to_ground_truth_fraction=(
            excess_row_total.to(accumulation_dtype)
            / target_row_total
        ),
        executed_to_ground_truth_row_ratio=(
            predicted_row_total.to(accumulation_dtype) / target_row_total
        ),
        metadata_rvq_fit=metadata_fit,
        route_rvq_fit=route_fit,
        support_prefix=support.prefix.mean(),
        support_band_relative=support.band_relative.mean(),
        support_inactive_leakage=support.inactive_leakage.mean(),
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
