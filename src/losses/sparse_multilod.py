"""Coefficient-native objectives for exact row-sparse multi-LOD SIT."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import torch

from src.data.sparse_ordered_lookup import sparse_scale_ordered_lookup
from src.data.sparse_tree_statistics import (
    SparseTreeLaw,
    SparseTreeLawComparison,
    compare_sparse_tree_laws,
    sparse_successor_match_counts,
    sparse_tree_law_from_decoded_coefficients,
    sparse_tree_law_from_flat_rows,
    sparse_tree_law_from_packed,
)
from .sparse_coefficient_triton import (
    CountedCoefficientStatisticsWorkspace,
    allocate_counted_coefficient_statistics_workspace,
    counted_coefficient_statistics,
)
from .spectral_support_preserving import (
    reduce_support_preserving_prefix_terms,
)
from .counted_epsilon_ztc_field_triton import (
    CountedEpsilonZTCFieldLossWorkspace,
    allocate_counted_epsilon_ztc_field_loss_workspace,
    counted_epsilon_ztc_field_statistics,
)
from .epsilon_ztc_field import epsilon_ztc_field_objective
from src.dnn.modules.sparse_route_join_triton import (
    SparseRouteLatentJoinWorkspace,
    allocate_sparse_route_latent_join_workspace,
)


@dataclass(slots=True)
class SparseMultiLODLossWorkspace:
    """Caller-owned counted reconstruction and report carriers."""

    coefficient: CountedCoefficientStatisticsWorkspace
    epsilon_ztc_field: CountedEpsilonZTCFieldLossWorkspace
    relative_epsilons: torch.Tensor
    detail_scale_mask: torch.Tensor
    scale_weights: torch.Tensor
    inactive_leakage_scale_weights: torch.Tensor
    decoded_states: torch.Tensor
    successor_correct: torch.Tensor
    successor_matched: torch.Tensor
    a_document_route_fit: torch.Tensor
    b_document_route_fit: torch.Tensor
    teacher_to_decoder_successor: SparseRouteLatentJoinWorkspace


def allocate_sparse_multilod_loss_workspace(
    reference: torch.Tensor,
    *,
    row_capacity: int,
    row_width: int,
    document_capacity: int,
    scale_capacity: int,
    relative_epsilons: tuple[float, ...],
    scale_weights: tuple[float, ...],
    inactive_leakage_scale_weights: tuple[float, ...],
    prediction_dtype: torch.dtype,
) -> SparseMultiLODLossWorkspace:
    """Allocate all Kcap loss storage at the outer capacity boundary."""

    return SparseMultiLODLossWorkspace(
        coefficient=allocate_counted_coefficient_statistics_workspace(
            reference,
            row_capacity=row_capacity,
            row_width=row_width,
            document_capacity=document_capacity,
            scale_capacity=scale_capacity,
            epsilon_count=len(relative_epsilons),
            prediction_dtype=prediction_dtype,
        ),
        epsilon_ztc_field=(
            allocate_counted_epsilon_ztc_field_loss_workspace(
                reference,
                row_capacity=row_capacity,
            )
        ),
        relative_epsilons=torch.tensor(
            relative_epsilons,
            dtype=torch.float32,
            device=reference.device,
        ),
        detail_scale_mask=torch.arange(
            scale_capacity,
            dtype=torch.int64,
            device=reference.device,
        ).gt(0),
        scale_weights=torch.tensor(
            tuple(
                scale_weights[min(scale, len(scale_weights) - 1)]
                for scale in range(scale_capacity)
            ),
            dtype=torch.float32,
            device=reference.device,
        ),
        inactive_leakage_scale_weights=torch.tensor(
            tuple(
                inactive_leakage_scale_weights[
                    min(scale, len(inactive_leakage_scale_weights) - 1)
                ]
                for scale in range(scale_capacity)
            ),
            dtype=torch.float32,
            device=reference.device,
        ),
        decoded_states=torch.empty(
            row_capacity, dtype=torch.int32, device=reference.device
        ),
        successor_correct=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        successor_matched=torch.empty(
            (), dtype=torch.int64, device=reference.device
        ),
        a_document_route_fit=torch.empty(
            document_capacity, dtype=torch.float32, device=reference.device
        ),
        b_document_route_fit=torch.empty(
            document_capacity, dtype=torch.float32, device=reference.device
        ),
        teacher_to_decoder_successor=allocate_sparse_route_latent_join_workspace(
            reference,
            query_capacity=row_capacity,
            source_capacity=row_capacity,
            width=len(relative_epsilons) * 16,
            dtype=prediction_dtype,
        ),
    )


class SparseMultiLODLosses(NamedTuple):
    """Losses reduced over retained rows, never over dense geometry."""

    total: torch.Tensor
    coefficient: torch.Tensor
    epsilon_ztc_field: torch.Tensor
    coefficient_by_scale: torch.Tensor
    a_route_nll: torch.Tensor
    b_route_nll: torch.Tensor
    a_route_accuracy: torch.Tensor
    b_route_accuracy: torch.Tensor
    a_route_perplexity: torch.Tensor
    b_route_perplexity: torch.Tensor
    a_target_nll: torch.Tensor
    a_unquantized_accuracy: torch.Tensor
    b_unquantized_accuracy: torch.Tensor
    b_location_mae: torch.Tensor
    a_b_location_mae: torch.Tensor
    ground_truth_false_negative_fraction: torch.Tensor
    executed_excess_to_ground_truth_fraction: torch.Tensor
    executed_to_ground_truth_row_ratio: torch.Tensor
    metadata_rvq_fit: torch.Tensor
    route_rvq_fit: torch.Tensor
    support_total_by_scale: torch.Tensor
    support_prefix_by_scale: torch.Tensor
    support_band_relative_by_scale: torch.Tensor
    support_marginal_gain_by_scale: torch.Tensor
    support_inactive_leakage_by_scale: torch.Tensor
    support_document_mean_by_scale: torch.Tensor
    support_document_rms_by_scale: torch.Tensor
    support_document_covariance_by_scale: torch.Tensor
    support_prefix: torch.Tensor
    support_band_relative: torch.Tensor
    support_inactive_leakage: torch.Tensor
    normalized_target_mean_by_scale: torch.Tensor
    normalized_target_rms_by_scale: torch.Tensor
    normalized_target_std_by_scale: torch.Tensor
    normalization_log2_scale_rmse_by_scale: torch.Tensor
    normalization_scale_finite_fraction_by_scale: torch.Tensor
    normalized_detail_moment_dispersion: torch.Tensor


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
    executed_distribution: SparseTreeLawComparison
    decoded_coefficient_distribution: SparseTreeLawComparison
    executed_law: SparseTreeLaw
    decoded_coefficient_law: SparseTreeLaw
    target_law: SparseTreeLaw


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


def sparse_reconstruction_tree_statistics(
    decoding,
    prepared,
    on_policy_targets,
    workspace: SparseMultiLODLossWorkspace,
) -> SparseReconstructionTreeStatistics:
    """Measure the learned B execution against the corpus tree."""

    coefficients = prepared.ground_truth_coefficients
    scale_count = coefficients.scale_capacities.shape[1]
    document_count = coefficients.document_scale_counts.shape[0]
    target_law = sparse_tree_law_from_packed(coefficients)
    executed_law = sparse_tree_law_from_flat_rows(
        scale_ids=decoding.scale_ids,
        document_ids=decoding.document_ids,
        successor_masks=decoding.successor_masks,
        logical_row_count=decoding.logical_row_count,
        scale_count=scale_count,
        document_count=document_count,
    )
    decoded_law = sparse_tree_law_from_decoded_coefficients(
        values=decoding.values,
        document_ids=decoding.document_ids,
        scale_ids=decoding.scale_ids,
        ordinals=decoding.ordinals,
        valid_counts=on_policy_targets.valid_counts,
        logical_row_count=decoding.logical_row_count,
        document_rms=coefficients.document_rms,
        log_relative_epsilon=coefficients.log_relative_epsilon,
        scale_count=scale_count,
        decoded_states=workspace.decoded_states[:decoding.values.shape[0]],
    )
    target_positions = workspace.coefficient.prediction_positions[
        :decoding.scale_ids.shape[0]
    ]
    target_present = workspace.coefficient.prediction_present[
        :decoding.scale_ids.shape[0]
    ]
    sparse_scale_ordered_lookup(
        decoding.scale_ids,
        decoding.document_ids,
        decoding.ordinals,
        coefficients.scale_ids,
        coefficients.document_ids,
        coefficients.ordinals,
        logical_query_count=decoding.logical_row_count,
        logical_source_count=coefficients.logical_row_count,
        source_positions=target_positions,
        matched=target_present,
    )
    correct, matched = sparse_successor_match_counts(
        predicted_masks=decoding.successor_masks,
        target_masks=coefficients.successor_masks,
        target_positions=target_positions,
        target_present=target_present,
        logical_prediction_rows=decoding.logical_row_count,
        correct=workspace.successor_correct,
        matched=workspace.successor_matched,
    )
    comparison_rows = (
        decoding.logical_row_count + coefficients.logical_row_count - matched
    )
    executed_distribution = compare_sparse_tree_laws(target_law, executed_law)
    decoded_distribution = compare_sparse_tree_laws(target_law, decoded_law)
    return SparseReconstructionTreeStatistics(
        target_scale_row_counts=target_law.scale_row_counts,
        reconstructed_scale_row_counts=executed_law.scale_row_counts,
        scale_row_distribution_js=_categorical_js(
            executed_law.scale_row_counts,
            target_law.scale_row_counts,
        ),
        reconstructed_to_target_row_ratio=(
            executed_law.scale_row_counts.sum()
            / target_law.scale_row_counts.sum().clamp_min(1.0)
        ),
        successor_mask_distribution_js=_categorical_js(
            executed_law.successor_mask_counts,
            target_law.successor_mask_counts,
        ),
        successor_mask_accuracy=(
            correct.to(torch.float32)
            / comparison_rows.clamp_min(1).to(torch.float32)
        ),
        target_successor_mask_counts=target_law.successor_mask_counts,
        reconstructed_successor_mask_counts=(
            executed_law.successor_mask_counts
        ),
        successor_mask_correct_count=correct.to(torch.float32),
        successor_mask_row_count=comparison_rows,
        executed_distribution=executed_distribution,
        decoded_coefficient_distribution=decoded_distribution,
        executed_law=executed_law,
        decoded_coefficient_law=decoded_law,
        target_law=target_law,
    )


def sparse_multilod_losses(
    model_forward,
    prepared,
    *,
    configuration: Mapping[str, object],
    workspace: SparseMultiLODLossWorkspace,
    metadata_rvq_weight: float,
    field_log_epsilon: torch.Tensor,
    accumulation_dtype: torch.dtype = torch.float32,
) -> SparseMultiLODLosses:
    """Score one A-to-encoder-to-B-to-decoder operation.

    The sampled counted route defines the coefficient-value presentation; the
    existing field objectives decide whether that route was correct.  This
    prevents coefficient regression from asking the decoder to hallucinate
    values which the sampled ZTC declared absent.  No second support mask is
    constructed here: execution and target rows share the model-authored
    counted address join.
    """
    decoding = model_forward.decoding
    coefficients = prepared.ground_truth_coefficients
    policy_targets = model_forward.on_policy_targets
    scale_count = coefficients.scale_offsets.shape[0] - 1
    target_execution = policy_targets.execution
    prediction_positions = workspace.coefficient.prediction_positions[
        :target_execution.scale_ids.shape[0]
    ]
    prediction_present = workspace.coefficient.prediction_present[
        :target_execution.scale_ids.shape[0]
    ]
    sparse_scale_ordered_lookup(
        target_execution.scale_ids,
        target_execution.document_ids,
        target_execution.ordinals,
        decoding.scale_ids,
        decoding.document_ids,
        decoding.ordinals,
        logical_query_count=target_execution.logical_row_count,
        logical_source_count=decoding.logical_row_count,
        source_positions=prediction_positions,
        matched=prediction_present,
    )
    relative_epsilons = workspace.relative_epsilons
    statistics = counted_coefficient_statistics(
        prediction=decoding.values,
        prediction_scale_ids=decoding.scale_ids,
        prediction_valid_counts=policy_targets.valid_counts,
        prediction_target_present=policy_targets.present,
        logical_prediction_rows=decoding.logical_row_count,
        target=policy_targets.values,
        target_scale_ids=target_execution.scale_ids,
        target_document_ids=target_execution.document_ids,
        target_valid_counts=policy_targets.valid_counts,
        prediction_positions=prediction_positions,
        prediction_present=prediction_present,
        logical_target_rows=target_execution.logical_row_count,
        document_rms_square=coefficients.document_rms.float().square(),
        relative_epsilons=relative_epsilons,
        workspace=workspace.coefficient,
        scale_count=scale_count,
        charbonnier_epsilon=float(configuration["charbonnier_epsilon"]),
        gate_temperature=float(configuration["gate_temperature"]),
        denominator_epsilon=float(configuration["denominator_epsilon"]),
    )
    scale_statistics = statistics.scale_document.to(accumulation_dtype)
    scalar_counts = statistics.scalar_counts.to(accumulation_dtype)
    raw_scale_scalar_counts = scalar_counts.sum(1)
    exact_nonzero = scalar_counts.detach()
    normalization_scalar_counts = exact_nonzero.sum(1).clamp_min(1.0)
    exact_input_scales = (
        prepared.coefficient_tokens.document_scale_input_scales.transpose(0, 1)
        .to(accumulation_dtype)
    )
    decoded_input_scales = (
        model_forward.auxiliary_states
        .decoded_document_scale_input_scales.transpose(0, 1)
        .to(accumulation_dtype)
    )
    normalized_target_mean_by_scale = (
        scale_statistics[:, :, 3] * exact_input_scales
    ).sum(1) / normalization_scalar_counts
    normalized_target_rms_by_scale = (
        (
            scale_statistics[:, :, 4]
            * exact_input_scales.square()
        ).sum(1)
        / normalization_scalar_counts
    ).sqrt()
    normalized_target_std_by_scale = (
        normalized_target_rms_by_scale.square()
        - normalized_target_mean_by_scale.square()
    ).clamp_min(0.0).sqrt()
    scale_is_observed = exact_nonzero.gt(0).to(accumulation_dtype)
    normalization_scale_finite_fraction_by_scale = (
        (
            torch.isfinite(decoded_input_scales)
            & decoded_input_scales.gt(0)
        ).to(accumulation_dtype)
        * scale_is_observed
    ).sum(1) / scale_is_observed.sum(1).clamp_min(1.0)
    numeric = torch.finfo(accumulation_dtype)
    decoded_log2 = torch.nan_to_num(
        decoded_input_scales,
        nan=1.0,
        posinf=numeric.max,
        neginf=numeric.tiny,
    ).clamp(min=numeric.tiny, max=numeric.max).log2()
    exact_log2 = exact_input_scales.clamp(
        min=numeric.tiny, max=numeric.max
    ).log2()
    normalization_log2_scale_rmse_by_scale = (
        (
            (decoded_log2 - exact_log2).square()
            * scale_is_observed
        ).sum(1)
        / scale_is_observed.sum(1).clamp_min(1.0)
    ).sqrt()
    active_detail_scales = (
        raw_scale_scalar_counts.gt(0)
        & workspace.detail_scale_mask[:scale_count]
    ).to(accumulation_dtype)
    detail_scale_count = active_detail_scales.sum().clamp_min(1.0)
    detail_mean_center = (
        normalized_target_mean_by_scale * active_detail_scales
    ).sum() / detail_scale_count
    detail_log_rms = normalized_target_rms_by_scale.clamp_min(
        torch.finfo(accumulation_dtype).tiny
    ).log2()
    detail_log_rms_center = (
        detail_log_rms * active_detail_scales
    ).sum() / detail_scale_count
    normalized_detail_moment_dispersion = (
        (
            (normalized_target_mean_by_scale - detail_mean_center).square()
            + (detail_log_rms - detail_log_rms_center).square()
        )
        * active_detail_scales
    ).sum().div(detail_scale_count).sqrt()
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
    scale_weights = workspace.scale_weights[:scale_count].to(
        accumulation_dtype
    )
    active_scales = scalar_counts.sum(1).gt(0).to(accumulation_dtype)
    strict_reconstruction = reduce_support_preserving_prefix_terms(
        prefix_charbonnier=prefix,
        prefix_document_mean=prefix_mean,
        prefix_document_rms=prefix_rms,
        prefix_document_covariance=prefix_covariance,
        band_relative=band_relative,
        inactive_leakage=inactive_leakage,
        scale_weights=scale_weights * active_scales,
        inactive_leakage_scale_weights=(
            workspace.inactive_leakage_scale_weights[:scale_count].to(
                accumulation_dtype
            )
        ),
        configuration=configuration,
    )
    coefficient = strict_reconstruction.total.mean()
    field_states = model_forward.auxiliary_states
    field_statistics = counted_epsilon_ztc_field_statistics(
        a_estimate=field_states.a_estimate,
        b_estimate=field_states.b_estimate,
        a_field_on_b_execution=field_states.a_field_on_b_execution,
        a_target=field_states.a_log_critical_epsilon_target,
        a_logical_row_count=field_states.a_field_logical_row_count,
        b_target=field_states.b_log_critical_epsilon_target,
        b_logical_row_count=field_states.b_field_logical_row_count,
        log_epsilon=field_log_epsilon,
        workspace=workspace.epsilon_ztc_field,
    ).to(accumulation_dtype)
    epsilon_events = float(field_log_epsilon.numel() * 4)
    a_event_count = (
        field_states.a_field_logical_row_count.to(accumulation_dtype)
        * epsilon_events
    ).clamp_min(1.0)
    b_event_count = (
        field_states.b_field_logical_row_count.to(accumulation_dtype)
        * epsilon_events
    ).clamp_min(1.0)
    b_route_nll = field_statistics[0] / b_event_count
    a_route_nll = field_statistics[1] / b_event_count
    a_target_nll = field_statistics[2] / a_event_count
    b_route_accuracy = field_statistics[3] / b_event_count
    a_route_accuracy = field_statistics[4] / a_event_count
    b_unquantized_accuracy = field_statistics[5] / b_event_count
    a_unquantized_accuracy = field_statistics[6] / a_event_count
    b_location_mae = field_statistics[7] / (
        field_states.b_field_logical_row_count.to(accumulation_dtype)
        * 4.0
    ).clamp_min(1.0)
    a_b_location_mae = field_statistics[8] / (
        field_states.b_field_logical_row_count.to(accumulation_dtype)
        * 4.0
    ).clamp_min(1.0)
    metadata_fit = model_forward.encoding.metadata_rvq_fit_loss.to(
        accumulation_dtype
    )
    route_fit = model_forward.encoding.route_fit_loss.to(
        accumulation_dtype
    )
    field_configuration = configuration["epsilon_ztc_field"]
    epsilon_ztc_field = epsilon_ztc_field_objective(
        b_route_nll,
        a_route_nll,
        route_fit,
        b_target_weight=float(field_configuration["b_target_weight"]),
        a_distillation_weight=float(
            field_configuration["a_distillation_weight"]
        ),
        rvq_fit_weight=float(field_configuration["rvq_fit_weight"]),
    )
    return SparseMultiLODLosses(
        total=(
            coefficient
            + epsilon_ztc_field
            + float(metadata_rvq_weight) * metadata_fit
        ),
        coefficient=coefficient,
        epsilon_ztc_field=epsilon_ztc_field,
        coefficient_by_scale=scale_losses,
        a_route_nll=a_route_nll,
        b_route_nll=b_route_nll,
        a_route_accuracy=a_route_accuracy,
        b_route_accuracy=b_route_accuracy,
        a_route_perplexity=a_route_nll.exp(),
        b_route_perplexity=b_route_nll.exp(),
        a_target_nll=a_target_nll,
        a_unquantized_accuracy=a_unquantized_accuracy,
        b_unquantized_accuracy=b_unquantized_accuracy,
        b_location_mae=b_location_mae,
        a_b_location_mae=a_b_location_mae,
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
        support_total_by_scale=strict_reconstruction.total,
        support_prefix_by_scale=strict_reconstruction.prefix,
        support_band_relative_by_scale=(
            strict_reconstruction.band_relative
        ),
        support_marginal_gain_by_scale=strict_reconstruction.marginal_gain,
        support_inactive_leakage_by_scale=(
            strict_reconstruction.inactive_leakage
        ),
        support_document_mean_by_scale=(
            strict_reconstruction.document_mean
        ),
        support_document_rms_by_scale=strict_reconstruction.document_rms,
        support_document_covariance_by_scale=(
            strict_reconstruction.document_covariance
        ),
        support_prefix=strict_reconstruction.prefix.mean(),
        support_band_relative=strict_reconstruction.band_relative.mean(),
        support_inactive_leakage=(
            strict_reconstruction.inactive_leakage.mean()
        ),
        normalized_target_mean_by_scale=normalized_target_mean_by_scale,
        normalized_target_rms_by_scale=normalized_target_rms_by_scale,
        normalized_target_std_by_scale=normalized_target_std_by_scale,
        normalization_log2_scale_rmse_by_scale=(
            normalization_log2_scale_rmse_by_scale
        ),
        normalization_scale_finite_fraction_by_scale=(
            normalization_scale_finite_fraction_by_scale
        ),
        normalized_detail_moment_dispersion=(
            normalized_detail_moment_dispersion
        ),
    )


__all__ = [
    "SparseMultiLODLossWorkspace",
    "SparseReconstructionTreeStatistics",
    "SparseMultiLODLosses",
    "allocate_sparse_multilod_loss_workspace",
    "sparse_reconstruction_tree_statistics",
    "sparse_multilod_losses",
]
