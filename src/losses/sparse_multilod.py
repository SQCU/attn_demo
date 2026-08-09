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
from .sparse_coefficient_triton import counted_coefficient_statistics
from .sparse_frontier_triton import counted_frontier_statistics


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
    row_count: torch.Tensor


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
    counted = counted_frontier_statistics(
        trace.logits.to(accumulation_dtype),
        trace.target_masks.to(torch.int64),
        trace.estimator_selections,
        trace.scale_offsets,
        trace.logical_row_count,
    )
    return SparseFrontierLosses(
        nll=counted.nll,
        perplexity=counted.nll.exp(),
        perplexity_by_scale=counted.nll_by_scale.exp(),
        accuracy=counted.accuracy,
        predicted_live_fraction=counted.predicted_live_fraction,
        target_live_fraction=counted.target_live_fraction,
        estimator_selection_fraction=counted.estimator_selection_fraction,
        mask_distribution_js=_categorical_js(
            counted.predicted_mask_counts, counted.target_mask_counts
        ),
        row_count=trace.logical_row_count,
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
    coefficients = prepared.ground_truth_coefficients
    policy_targets = encoder_forward.on_policy_targets
    scale_count = coefficients.scale_offsets.shape[0] - 1
    document_count = coefficients.document_scale_counts.shape[0]
    target_keys = (
        coefficients.scale_ids * document_count + coefficients.document_ids
    )
    prediction_keys = (
        decoding.scale_ids * document_count + decoding.document_ids
    )
    prediction_positions, prediction_present = sparse_ordered_lookup(
        target_keys,
        coefficients.ordinals,
        prediction_keys,
        decoding.ordinals,
        logical_query_count=coefficients.logical_row_count,
        logical_source_count=decoding.logical_row_count,
    )
    relative_epsilons = torch.as_tensor(
        configuration["relative_epsilons"],
        dtype=torch.float32,
        device=decoding.values.device,
    )
    statistics = counted_coefficient_statistics(
        prediction=decoding.values,
        prediction_scale_ids=decoding.scale_ids,
        prediction_valid_counts=policy_targets.valid_counts,
        prediction_target_present=policy_targets.present,
        logical_prediction_rows=decoding.logical_row_count,
        target=coefficients.values,
        target_scale_ids=coefficients.scale_ids,
        target_document_ids=coefficients.document_ids,
        target_valid_counts=coefficients.valid_counts,
        prediction_positions=prediction_positions,
        prediction_present=prediction_present,
        logical_target_rows=coefficients.logical_row_count,
        document_rms_square=coefficients.document_rms.float().square(),
        relative_epsilons=relative_epsilons,
        scale_count=scale_count,
        charbonnier_epsilon=float(configuration["charbonnier_epsilon"]),
        gate_temperature=float(configuration["gate_temperature"]),
        denominator_epsilon=float(configuration["denominator_epsilon"]),
    )
    scale_statistics = statistics.scale_document.to(accumulation_dtype)
    scalar_counts = statistics.scalar_counts.to(accumulation_dtype)
    active_documents = scalar_counts.gt(0).to(accumulation_dtype)
    active_document_counts = active_documents.sum(1).clamp_min(1.0)
    scale_losses = (
        scale_statistics[:, :, 5]
        / scalar_counts.clamp_min(1.0)
        * active_documents
    ).sum(1) / active_document_counts

    full_scalar_counts = scalar_counts.sum(0).clamp_min(1.0)
    cumulative = scale_statistics.cumsum(0)
    prefix_statistics = scale_statistics + (
        cumulative - scale_statistics
    ).detach()
    (
        charbonnier_sum,
        predicted_sum,
        predicted_square_sum,
        expected_sum,
        expected_square_sum,
        _square_error_sum,
    ) = prefix_statistics.unbind(-1)
    predicted_mean = predicted_sum / full_scalar_counts
    expected_mean = expected_sum / full_scalar_counts
    predicted_square_mean = predicted_square_sum / full_scalar_counts
    expected_square_mean = expected_square_sum / full_scalar_counts
    denominator_epsilon = float(configuration["denominator_epsilon"])
    charbonnier_epsilon = float(configuration["charbonnier_epsilon"])
    expected_rms_square = expected_square_mean + charbonnier_epsilon**2
    expected_rms = expected_rms_square.sqrt()
    predicted_rms = (
        predicted_square_mean + charbonnier_epsilon**2
    ).sqrt()
    predicted_covariance = (
        predicted_square_mean - predicted_mean.square()
    ).clamp_min(0)
    expected_covariance = (
        expected_square_mean - expected_mean.square()
    ).clamp_min(0)

    def active_mean(values: torch.Tensor) -> torch.Tensor:
        return (values * active_documents).sum(1) / active_document_counts

    prefix = active_mean(
        charbonnier_sum / full_scalar_counts / expected_rms
    )
    prefix_mean = active_mean(
        (predicted_mean - expected_mean).square() / expected_rms_square
    )
    prefix_rms = active_mean(
        (predicted_rms - expected_rms).square() / expected_rms_square
    )
    prefix_covariance = active_mean(
        (predicted_covariance - expected_covariance).square()
        / (expected_covariance.square() + charbonnier_epsilon**2)
    )
    prefix_total = (
        float(configuration["charbonnier_weight"]) * prefix
        + float(configuration["document_mean_weight"]) * prefix_mean
        + float(configuration["document_rms_weight"]) * prefix_rms
        + float(configuration["document_covariance_weight"])
        * prefix_covariance
    )

    target_energy, error_energy, inactive_mass, leakage_energy = (
        statistics.epsilon_support.to(accumulation_dtype).unbind(-1)
    )
    relative = error_energy / (target_energy.detach() + denominator_epsilon)
    gradient_balanced = error_energy / (
        target_energy.detach() + denominator_epsilon
    ).sqrt()
    distortion = gradient_balanced + (relative - gradient_balanced).detach()
    rms_square = coefficients.document_rms.float().square()[None, :, None]
    null_energy = (
        rms_square * inactive_mass + denominator_epsilon
    ).detach()
    leakage_relative = leakage_energy / null_energy
    bounded_leakage_gradient = (2.0**0.5) * leakage_energy / (
        null_energy + leakage_energy.detach()
    ).sqrt()
    leakage = bounded_leakage_gradient + (
        leakage_relative - bounded_leakage_gradient
    ).detach()
    band_relative = active_mean(distortion.mean(2))
    inactive_leakage = active_mean(leakage.mean(2))
    gain_temperature = float(configuration["marginal_gain_temperature"])
    marginal_gain = gain_temperature * functional.softplus(
        (
            band_relative
            - (1.0 - float(configuration["minimum_marginal_recovery"]))
        )
        / gain_temperature
    )
    configured_scale_weights = tuple(
        float(value) for value in configuration["scale_weights"]
    )
    configured_leakage_weights = tuple(
        float(value)
        for value in configuration["inactive_leakage_scale_weights"]
    )
    scale_weights = torch.as_tensor([
        configured_scale_weights[
            min(scale, len(configured_scale_weights) - 1)
        ]
        for scale in range(scale_count)
    ], device=decoding.values.device, dtype=accumulation_dtype)
    leakage_scale_weights = torch.as_tensor([
        configured_leakage_weights[
            min(scale, len(configured_leakage_weights) - 1)
        ]
        for scale in range(scale_count)
    ], device=decoding.values.device, dtype=accumulation_dtype)
    active_scales = scalar_counts.sum(1).gt(0).to(accumulation_dtype)
    unweighted = (
        float(configuration["prefix_weight"]) * prefix_total
        + float(configuration["band_relative_weight"]) * band_relative
        + float(configuration["marginal_gain_weight"]) * marginal_gain
        + float(configuration["inactive_leakage_weight"])
        * inactive_leakage
        * leakage_scale_weights
    )
    support_total = (
        unweighted
        * scale_weights
        * active_scales
        * scale_count
        / (scale_weights * active_scales).sum().clamp_min(1.0)
    )
    target_scalar_count = scalar_counts.sum().clamp_min(1.0)
    coefficient = (
        support_total.mean()
        + statistics.excess_square_by_scale.sum() / target_scalar_count
    )
    policy_route = counted_frontier_statistics(
        encoder_forward.policy_successor_logits.to(accumulation_dtype),
        encoder_forward.policy_successor_targets,
        torch.zeros_like(
            encoder_forward.policy_successor_targets, dtype=torch.bool
        ),
        policy_targets.route.scale_offsets,
        policy_targets.execution.logical_row_count,
    )
    visited_policy_route_nll = policy_route.nll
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
        coefficient_by_scale=scale_losses,
        visited_public_policy_route_nll=visited_policy_route_nll,
        visited_public_policy_route_accuracy=policy_route.accuracy,
        ground_truth_false_negative_fraction=(
            (
                coefficients.logical_row_count
                - policy_targets.selected_ground_truth_row_count
            ).to(accumulation_dtype)
            / coefficients.logical_row_count.to(accumulation_dtype).clamp_min(1.0)
        ),
        executed_excess_to_ground_truth_fraction=(
            (
                decoding.logical_row_count
                - policy_targets.selected_ground_truth_row_count
            ).to(accumulation_dtype)
            / coefficients.logical_row_count.to(accumulation_dtype).clamp_min(1.0)
        ),
        executed_to_ground_truth_row_ratio=(
            decoding.logical_row_count.to(accumulation_dtype)
            / coefficients.logical_row_count.to(accumulation_dtype).clamp_min(1.0)
        ),
        metadata_rvq_fit=metadata_fit,
        route_rvq_fit=route_fit,
        support_prefix=prefix.mean(),
        support_band_relative=band_relative.mean(),
        support_inactive_leakage=inactive_leakage.mean(),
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
