"""Device observation tensor programs shared by sparse SIT trainers."""

from __future__ import annotations

from typing import NamedTuple

import torch

from src.dnn.modules.counted_epsilon_ztc_document_fit import (
    counted_epsilon_ztc_document_field_fit,
)
from src.losses import sparse_reconstruction_tree_statistics


class SparseTrainingObservations(NamedTuple):
    """Compact device results retained across one training transaction."""

    report_values: tuple
    curriculum_values: tuple
    target_document_row_counts: torch.Tensor
    transaction_complete: torch.Tensor


class CudaPhaseTrace:
    """Accumulate CUDA phase spans and transfer their ownership at reporting."""

    def __init__(self) -> None:
        self._started = None
        self._spans = []

    def begin(self) -> None:
        self._started = torch.cuda.Event(enable_timing=True)
        self._started.record()

    def end(self, name: str) -> None:
        finished = torch.cuda.Event(enable_timing=True)
        finished.record()
        self._spans.append((name, self._started, finished))
        self._started = finished

    def snapshot(self):
        spans = tuple(self._spans)
        self._started = None
        self._spans.clear()
        return spans

    @staticmethod
    def elapsed_seconds(spans) -> dict[str, float]:
        seconds = {}
        for name, started, finished in spans:
            seconds[name] = seconds.get(name, 0.0) + (
                started.elapsed_time(finished) / 1000.0
            )
        return seconds


def counted_finite_statistics(
    values: torch.Tensor,
    logical_row_count: torch.Tensor,
    *,
    valid_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure only device-counted operands, excluding stale arena suffixes."""

    rows = torch.arange(
        values.shape[0], dtype=torch.int64, device=values.device
    )
    live_rows = rows < logical_row_count
    coordinate_live = live_rows[:, None]
    if valid_counts is not None:
        coordinates = torch.arange(
            values.shape[1], dtype=torch.int64, device=values.device
        )
        coordinate_live = coordinate_live & (
            coordinates[None, :] < valid_counts[:, None]
        )
    finite_coordinates = torch.logical_not(coordinate_live) | torch.isfinite(
        values
    )
    finite_rows = finite_coordinates.all(dim=1)
    live_count = live_rows.sum().clamp_min(1)
    finite_fraction = (
        finite_rows & live_rows
    ).to(torch.float32).sum() / live_count
    nonfinite_rows = live_rows & torch.logical_not(finite_rows)
    absolute_maximum = torch.where(
        coordinate_live,
        torch.nan_to_num(
            values.float(), nan=0.0, posinf=0.0, neginf=0.0
        ).abs(),
        torch.zeros((), dtype=torch.float32, device=values.device),
    ).amax()
    return finite_fraction, nonfinite_rows, absolute_maximum


def counted_nonfinite_rows_by_scale(
    nonfinite_rows: torch.Tensor,
    scale_ids: torch.Tensor,
    logical_row_count: torch.Tensor,
    scale_count: int,
) -> torch.Tensor:
    rows = torch.arange(
        scale_ids.shape[0], dtype=torch.int64, device=scale_ids.device
    )
    live = rows < logical_row_count
    indices = torch.where(live, scale_ids, torch.zeros_like(scale_ids)).clamp(
        0, scale_count - 1
    )
    result = torch.zeros(
        scale_count, dtype=torch.int64, device=scale_ids.device
    )
    return result.scatter_add_(
        0,
        indices,
        (nonfinite_rows & live).to(torch.int64),
    )


def document_scale_counts(scale_document_offsets: torch.Tensor) -> torch.Tensor:
    return scale_document_offsets.diff(dim=1).transpose(0, 1)


def sparse_training_observations(
    *,
    coefficients,
    prepared,
    model_forward,
    policy_operands,
    losses,
    successor_losses,
    loss_workspace,
    model_workspace,
    documents: int,
    scales: int,
) -> SparseTrainingObservations:
    """Reduce live model state to the tensors consumed after the NFE."""

    transaction_complete = torch.bitwise_or(
        model_forward.a_route.status,
        model_forward.b_route.status,
    ).eq(0).to(torch.int32)
    tree_statistics = sparse_reconstruction_tree_statistics(
        model_forward.decoding,
        prepared,
        model_forward.on_policy_targets,
        loss_workspace,
    )
    source_finite, source_nonfinite_rows, source_absolute_maximum = (
        counted_finite_statistics(
            coefficients.values,
            coefficients.logical_row_count,
            valid_counts=coefficients.valid_counts,
        )
    )
    a_content_finite, _, a_content_absolute_maximum = counted_finite_statistics(
        model_forward.auxiliary_states.a_content_latents,
        model_forward.a_route.logical_row_count,
    )
    public_content_finite, _, public_content_absolute_maximum = (
        counted_finite_statistics(
            model_forward.encoding.content_latents,
            model_forward.b_route.logical_row_count,
        )
    )
    (
        decoded_coefficient_finite,
        decoded_coefficient_nonfinite_rows,
        decoded_coefficient_absolute_maximum,
    ) = counted_finite_statistics(
        model_forward.decoding.values,
        model_forward.decoding.logical_row_count,
        valid_counts=model_forward.on_policy_targets.valid_counts,
    )
    a_document_route_fit = counted_epsilon_ztc_document_field_fit(
        model_forward.auxiliary_states.a_estimate.field.log_critical_epsilon,
        model_forward.auxiliary_states.a_estimate.field.precision,
        model_forward.auxiliary_states.a_estimate.program.field.log_critical_epsilon,
        model_forward.auxiliary_states.a_estimate.program.field.precision,
        model_workspace.a_rvq.document_offsets,
        model_forward.auxiliary_states.a_field_logical_row_count,
        loss_workspace.a_document_route_fit,
    )
    b_document_route_fit = counted_epsilon_ztc_document_field_fit(
        model_forward.auxiliary_states.b_estimate.field.log_critical_epsilon,
        model_forward.auxiliary_states.b_estimate.field.precision,
        model_forward.auxiliary_states.b_estimate.program.field.log_critical_epsilon,
        model_forward.auxiliary_states.b_estimate.program.field.precision,
        model_workspace.b_rvq.document_offsets,
        model_forward.auxiliary_states.b_field_logical_row_count,
        loss_workspace.b_document_route_fit,
    )
    successor_values = (
        ()
        if successor_losses is None
        else (
            ("successor_teacher_nll", successor_losses.teacher_nll),
            ("successor_student_nll", successor_losses.student_nll),
            ("successor_decoder_nll", successor_losses.decoder_nll),
            ("successor_information_gap", successor_losses.information_gap),
            ("successor_teacher_accuracy", successor_losses.teacher_accuracy),
            ("successor_decoder_accuracy", successor_losses.decoder_accuracy),
        )
    )
    report_values = (
        ("reconstruction_loss", losses.coefficient),
        ("epsilon_ztc_field_objective", losses.epsilon_ztc_field),
        ("support_total_by_scale", losses.support_total_by_scale),
        ("support_prefix_by_scale", losses.support_prefix_by_scale),
        ("support_band_relative_by_scale", losses.support_band_relative_by_scale),
        ("support_marginal_gain_by_scale", losses.support_marginal_gain_by_scale),
        (
            "support_inactive_leakage_by_scale",
            losses.support_inactive_leakage_by_scale,
        ),
        ("support_document_mean_by_scale", losses.support_document_mean_by_scale),
        ("support_document_rms_by_scale", losses.support_document_rms_by_scale),
        (
            "support_document_covariance_by_scale",
            losses.support_document_covariance_by_scale,
        ),
        ("coefficient_mse_by_scale", losses.coefficient_by_scale),
        (
            "reconstruction_scale_present",
            losses.reconstruction_scale_present,
        ),
        (
            "reconstruction_scalar_count_by_scale",
            losses.reconstruction_scalar_count_by_scale,
        ),
        ("normalized_target_mean_by_scale", losses.normalized_target_mean_by_scale),
        ("normalized_target_rms_by_scale", losses.normalized_target_rms_by_scale),
        ("normalized_target_std_by_scale", losses.normalized_target_std_by_scale),
        (
            "normalization_log2_scale_rmse_by_scale",
            losses.normalization_log2_scale_rmse_by_scale,
        ),
        (
            "normalization_scale_finite_fraction_by_scale",
            losses.normalization_scale_finite_fraction_by_scale,
        ),
        (
            "normalized_detail_moment_dispersion",
            losses.normalized_detail_moment_dispersion,
        ),
        ("a_epsilon_ztc_distillation_nll", losses.a_distillation_nll),
        ("b_epsilon_ztc_target_nll", losses.b_target_nll),
        *successor_values,
        ("a_epsilon_ztc_target_nll", losses.a_target_nll),
        ("a_epsilon_ztc_supervised_edges", losses.a_supervised_edge_count),
        ("b_epsilon_ztc_supervised_edges", losses.b_supervised_edge_count),
        ("a_epsilon_ztc_supervised_events", losses.a_supervised_event_count),
        ("b_epsilon_ztc_supervised_events", losses.b_supervised_event_count),
        ("b_epsilon_ztc_location_mae", losses.b_location_mae),
        ("a_b_epsilon_ztc_location_mae", losses.a_b_location_mae),
        ("metadata_rvq_fit", losses.metadata_rvq_fit),
        ("route_rvq_fit", losses.route_rvq_fit),
        ("a_route_field_fit", model_forward.encoding.a_route_field_fit_loss),
        ("a_route_latent_fit", model_forward.encoding.a_route_latent_fit_loss),
        ("b_route_field_fit", model_forward.encoding.b_route_field_fit_loss),
        ("b_route_latent_fit", model_forward.encoding.b_route_latent_fit_loss),
        (
            "a_route_code_entropy_bits",
            model_forward.encoding.a_route_entropy_bits_per_document,
        ),
        (
            "b_route_code_entropy_bits",
            model_forward.encoding.b_route_entropy_bits_per_document,
        ),
        (
            "a_route_code_token_ids",
            model_forward.auxiliary_states.a_estimate.program.token_ids,
        ),
        (
            "b_route_code_token_ids",
            model_forward.auxiliary_states.b_estimate.program.token_ids,
        ),
        (
            "a_route_code_document_offsets",
            model_forward.auxiliary_states.a_estimate.program.token_document_offsets,
        ),
        (
            "b_route_code_document_offsets",
            model_forward.auxiliary_states.b_estimate.program.token_document_offsets,
        ),
        (
            "a_route_code_active_stage_counts",
            model_forward.auxiliary_states.a_estimate.program.active_stage_counts,
        ),
        (
            "b_route_code_active_stage_counts",
            model_forward.auxiliary_states.b_estimate.program.active_stage_counts,
        ),
        ("a_route_document_field_fit", a_document_route_fit),
        ("b_route_document_field_fit", b_document_route_fit),
        (
            "a_pre_rvq_context_finite",
            model_forward.auxiliary_states.a_estimate.pre_rvq_context_finite_fraction,
        ),
        (
            "b_pre_rvq_context_finite",
            model_forward.auxiliary_states.b_estimate.pre_rvq_context_finite_fraction,
        ),
        (
            "a_pre_rvq_field_finite",
            model_forward.auxiliary_states.a_estimate.pre_rvq_field_finite_fraction,
        ),
        (
            "b_pre_rvq_field_finite",
            model_forward.auxiliary_states.b_estimate.pre_rvq_field_finite_fraction,
        ),
        ("source_coefficient_finite", source_finite),
        ("source_coefficient_absolute_maximum", source_absolute_maximum),
        (
            "source_coefficient_nonfinite_rows_by_scale",
            counted_nonfinite_rows_by_scale(
                source_nonfinite_rows,
                coefficients.scale_ids,
                coefficients.logical_row_count,
                scales,
            ),
        ),
        ("a_content_latent_finite", a_content_finite),
        ("a_content_latent_absolute_maximum", a_content_absolute_maximum),
        ("public_content_latent_finite", public_content_finite),
        (
            "public_content_latent_absolute_maximum",
            public_content_absolute_maximum,
        ),
        ("decoded_coefficient_finite", decoded_coefficient_finite),
        (
            "decoded_coefficient_absolute_maximum",
            decoded_coefficient_absolute_maximum,
        ),
        (
            "decoded_coefficient_nonfinite_rows_by_scale",
            counted_nonfinite_rows_by_scale(
                decoded_coefficient_nonfinite_rows,
                model_forward.decoding.scale_ids,
                model_forward.decoding.logical_row_count,
                scales,
            ),
        ),
        (
            "decoded_metadata_descriptor_finite",
            torch.isfinite(
                model_forward.auxiliary_states.decoded_document_scale_input_scales
            ).to(torch.float32).mean(),
        ),
        (
            "decoded_metadata_descriptor_absolute_maximum",
            torch.nan_to_num(
                model_forward.auxiliary_states.decoded_document_scale_input_scales,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).abs().amax(),
        ),
        (
            "a_selected_fraction",
            policy_operands.a_estimator_selections[:documents].float().mean(),
        ),
        (
            "b_selected_fraction",
            policy_operands.b_estimator_selections[:documents].float().mean(),
        ),
        (
            "dense_control_selected_fraction",
            (
                (policy_operands.a_estimator_selections[:documents] == 0)
                & (policy_operands.b_estimator_selections[:documents] == 0)
            ).float().mean(),
        ),
        (
            "a_rvq_active_stage_count",
            policy_operands.a_rvq_active_stage_counts[:documents].float().mean(),
        ),
        (
            "b_rvq_active_stage_count",
            policy_operands.b_rvq_active_stage_counts[:documents].float().mean(),
        ),
        ("ground_truth_rows", coefficients.logical_row_count),
        ("a_rows", model_forward.a_route.logical_row_count),
        ("b_rows", model_forward.b_route.logical_row_count),
        ("a_route_status", model_forward.a_route.status),
        ("b_route_status", model_forward.b_route.status),
        ("a_route_required_row_capacity", model_forward.a_route.required_row_capacity),
        ("b_route_required_row_capacity", model_forward.b_route.required_row_capacity),
        ("executed_scale_js", tree_statistics.scale_row_distribution_js),
        (
            "executed_row_ratio",
            tree_statistics.reconstructed_to_target_row_ratio,
        ),
        ("successor_mask_js", tree_statistics.successor_mask_distribution_js),
        ("successor_mask_accuracy", tree_statistics.successor_mask_accuracy),
        (
            "executed_document_row_wasserstein",
            tree_statistics.executed_distribution.document_log2_row_count_wasserstein,
        ),
        (
            "executed_document_row_error",
            tree_statistics.executed_distribution.document_log2_row_ratio_absolute_mean,
        ),
        (
            "executed_branching_js",
            tree_statistics.executed_distribution.branching_arity_distribution_js,
        ),
        (
            "executed_depth_error",
            tree_statistics.executed_distribution.normalized_deepest_scale_absolute_error,
        ),
        (
            "decoded_document_row_wasserstein",
            tree_statistics.decoded_coefficient_distribution.document_log2_row_count_wasserstein,
        ),
        (
            "decoded_branching_js",
            tree_statistics.decoded_coefficient_distribution.branching_arity_distribution_js,
        ),
        (
            "decoded_depth_error",
            tree_statistics.decoded_coefficient_distribution.normalized_deepest_scale_absolute_error,
        ),
    )

    ground_truth_counts = document_scale_counts(
        coefficients.scale_document_offsets
    )
    a_counts = document_scale_counts(model_forward.a_route.scale_document_offsets)
    b_counts = document_scale_counts(model_forward.b_route.scale_document_offsets)
    report_values += (
        ("ground_truth_document_rows", ground_truth_counts.sum(dim=1)),
        ("a_document_rows", a_counts.sum(dim=1)),
        ("b_document_rows", b_counts.sum(dim=1)),
    )
    a_authored = policy_operands.a_estimator_selections[:documents].to(torch.int64)
    b_authored = policy_operands.b_estimator_selections[:documents].to(torch.int64)
    a_authored_scales = a_authored[:, None]
    b_authored_scales = b_authored[:, None]
    curriculum_values = (
        ("a_ground_truth_nll", losses.a_target_nll),
        ("b_ground_truth_nll", losses.b_target_nll),
        ("a_estimator_documents", a_authored.sum().reshape(1)),
        ("b_estimator_documents", b_authored.sum().reshape(1)),
        ("a_ground_truth_rows", ground_truth_counts * a_authored_scales),
        (
            "a_ground_truth_capacities",
            coefficients.scale_capacities * a_authored_scales,
        ),
        ("b_ground_truth_rows", a_counts * b_authored_scales),
        (
            "b_ground_truth_capacities",
            coefficients.scale_capacities * b_authored_scales,
        ),
        ("a_sampled_rows", a_counts * a_authored_scales),
        ("b_sampled_rows", b_counts * b_authored_scales),
        (
            "public_route_tokens",
            model_forward.sparsity_operand.token_document_offsets.diff()
            * b_authored,
        ),
        (
            "metadata_tokens",
            model_forward.encoding.metadata_document_offsets.diff()
            * b_authored,
        ),
        (
            "geometry_words",
            b_authored
            * model_forward.encoding.geometry_word_count
            // max(documents, 1),
        ),
        ("transaction_complete", transaction_complete.reshape(1)),
    )
    return SparseTrainingObservations(
        report_values,
        curriculum_values,
        tree_statistics.target_law.document_row_counts,
        transaction_complete,
    )


def parameter_finite_statistics(parameters):
    values = tuple(parameter for parameter in parameters if parameter.requires_grad)
    return (
        torch.stack(tuple(
            torch.isfinite(parameter).to(torch.float32).mean()
            for parameter in values
        )),
        torch.stack(tuple(
            torch.logical_not(torch.isfinite(parameter)).sum()
            for parameter in values
        )),
        torch.stack(tuple(
            torch.nan_to_num(
                parameter.float(), nan=0.0, posinf=0.0, neginf=0.0
            ).abs().amax()
            for parameter in values
        )),
    )


def gradient_finite_statistics(gradients):
    values = tuple(gradients)
    return (
        torch.stack(tuple(
            torch.isfinite(gradient).to(torch.float32).mean()
            for gradient in values
        )),
        torch.stack(tuple(
            torch.logical_not(torch.isfinite(gradient)).sum()
            for gradient in values
        )),
        torch.stack(tuple(
            torch.nan_to_num(
                gradient.float(), nan=0.0, posinf=0.0, neginf=0.0
            ).abs().amax()
            for gradient in values
        )),
    )


__all__ = [
    "CudaPhaseTrace",
    "SparseTrainingObservations",
    "counted_finite_statistics",
    "counted_nonfinite_rows_by_scale",
    "document_scale_counts",
    "gradient_finite_statistics",
    "parameter_finite_statistics",
    "sparse_training_observations",
]
