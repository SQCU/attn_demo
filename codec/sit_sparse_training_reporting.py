"""Device report publication and host telemetry consumption for sparse SIT."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math

import torch

from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from codec.sit_sparse_training_observations import (
    CudaPhaseTrace,
    counted_finite_statistics,
    counted_nonfinite_rows_by_scale,
)
from src.dnn.modules.counted_epsilon_ztc_document_fit import (
    counted_epsilon_ztc_document_field_fit,
)
from src.losses import sparse_reconstruction_tree_statistics


class SparseTrainingReporter:
    """Publish device observations and consume them on one host writer lane."""

    __slots__ = (
        "_data_module",
        "_current_model_call_memory_baseline_bytes",
        "_device",
        "_executor",
        "_futures",
        "_gradient_parameter_names",
        "_model",
        "_model_call_memory_baseline_bytes",
        "_model_forward_live_memory_bytes",
        "_model_forward_live_memory_delta_bytes",
        "_model_forward_peak_memory_bytes",
        "_model_forward_peak_memory_delta_bytes",
        "_model_call_peak_memory_bytes",
        "_model_call_peak_memory_delta_bytes",
        "_phase_trace",
        "_publisher",
        "_report_images",
        "_report_started",
        "_telemetry",
    )

    def __init__(
        self,
        *,
        telemetry_path,
        append: bool,
        device,
        dtype,
        model,
        data_module,
        gradient_parameter_names,
    ) -> None:
        telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        self._telemetry = telemetry_path.open(
            "a" if append else "w", encoding="utf-8"
        )
        self._publisher = CudaNamedTensorArrivalPublisher(device, dtype)
        self._device = device
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="sit-training-reporter",
        )
        self._futures = []
        self._model = model
        self._data_module = data_module
        self._gradient_parameter_names = gradient_parameter_names
        self._phase_trace = CudaPhaseTrace()
        self._report_started = torch.cuda.Event(enable_timing=True)
        self._report_started.record()
        self._report_images = 0
        self._model_call_memory_baseline_bytes = 0
        self._model_forward_live_memory_bytes = 0
        self._model_forward_live_memory_delta_bytes = 0
        self._model_forward_peak_memory_bytes = 0
        self._model_forward_peak_memory_delta_bytes = 0
        self._model_call_peak_memory_bytes = 0
        self._model_call_peak_memory_delta_bytes = 0
        self._current_model_call_memory_baseline_bytes = 0

    def begin_step(self) -> None:
        self._phase_trace.begin()

    def end_phase(self, name: str) -> None:
        self._phase_trace.end(name)

    def add_images(self, count: int) -> None:
        self._report_images += count

    def begin_model_call(self) -> None:
        """Begin allocator accounting for one complete training transaction."""

        baseline = torch.cuda.memory_allocated(self._device)
        self._current_model_call_memory_baseline_bytes = baseline
        torch.cuda.reset_peak_memory_stats(self._device)

    def end_model_forward(self) -> None:
        """Record forward-live and forward-peak allocator bytes."""

        baseline = self._current_model_call_memory_baseline_bytes
        live = torch.cuda.memory_allocated(self._device)
        peak = torch.cuda.max_memory_allocated(self._device)
        self._model_forward_live_memory_bytes = max(
            self._model_forward_live_memory_bytes,
            live,
        )
        self._model_forward_live_memory_delta_bytes = max(
            self._model_forward_live_memory_delta_bytes,
            max(0, live - baseline),
        )
        self._model_forward_peak_memory_bytes = max(
            self._model_forward_peak_memory_bytes,
            peak,
        )
        self._model_forward_peak_memory_delta_bytes = max(
            self._model_forward_peak_memory_delta_bytes,
            max(0, peak - baseline),
        )

    def end_model_call(self) -> None:
        """Accumulate peak live bytes without synchronizing the device."""

        baseline = self._current_model_call_memory_baseline_bytes
        peak = torch.cuda.max_memory_allocated(self._device)
        self._model_call_memory_baseline_bytes = max(
            self._model_call_memory_baseline_bytes,
            baseline,
        )
        self._model_call_peak_memory_bytes = max(
            self._model_call_peak_memory_bytes,
            peak,
        )
        self._model_call_peak_memory_delta_bytes = max(
            self._model_call_peak_memory_delta_bytes,
            max(0, peak - baseline),
        )

    def enqueue(
        self,
        *,
        coefficients,
        prepared,
        model_forward,
        losses,
        successor_losses,
        loss_workspace,
        model_workspace,
        policy_operands,
        optimization_objective,
        gradient_norm,
        finite_value,
        finite_since_report,
        gradient_statistics,
        parameter_statistics,
        documents: int,
        scales: int,
        state,
        physical: int,
        active_scale_count: int,
        model_row_capacities: tuple[int, int, int],
        streaming_expected_rows_per_document: int,
        learning_rate: float,
        a_probability: float,
        b_probability: float,
        training_fraction: float,
        sampled_distribution,
        curriculum,
        diloco_telemetry,
        adoption_telemetry,
    ) -> bool:
        report_finished = torch.cuda.Event(enable_timing=True)
        report_finished.record()
        tree_statistics = sparse_reconstruction_tree_statistics(
            model_forward.decoding,
            prepared,
            model_forward.on_policy_targets,
            loss_workspace,
        )
        self._phase_trace.end("training_statistics")
        source_statistics = self._data_module.source_statistics(
            coefficients,
            tree_statistics.target_law.document_row_counts,
        )
        source_finite, source_nonfinite_rows, source_absolute_maximum = (
            counted_finite_statistics(
                coefficients.values,
                coefficients.logical_row_count,
                valid_counts=coefficients.valid_counts,
            )
        )
        a_content_finite, _, a_content_absolute_maximum = (
            counted_finite_statistics(
                model_forward.auxiliary_states.a_content_latents,
                model_forward.a_route.logical_row_count,
            )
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
        gradient_fractions, gradient_nonfinite, gradient_maxima = (
            gradient_statistics
        )
        parameter_fractions, parameter_nonfinite, parameter_maxima = (
            parameter_statistics
        )
        successor_values = (
            ()
            if successor_losses is None
            else (
                ("successor_teacher_nll", successor_losses.teacher_nll),
                ("successor_student_nll", successor_losses.student_nll),
                ("successor_decoder_nll", successor_losses.decoder_nll),
                (
                    "successor_information_gap",
                    successor_losses.information_gap,
                ),
                (
                    "successor_teacher_accuracy",
                    successor_losses.teacher_accuracy,
                ),
                (
                    "successor_decoder_accuracy",
                    successor_losses.decoder_accuracy,
                ),
            )
        )
        values = (
            ("optimization_objective", optimization_objective),
            ("reconstruction_loss", losses.coefficient),
            ("epsilon_ztc_field_objective", losses.epsilon_ztc_field),
            ("support_total_by_scale", losses.support_total_by_scale),
            ("support_prefix_by_scale", losses.support_prefix_by_scale),
            (
                "support_band_relative_by_scale",
                losses.support_band_relative_by_scale,
            ),
            (
                "support_marginal_gain_by_scale",
                losses.support_marginal_gain_by_scale,
            ),
            (
                "support_inactive_leakage_by_scale",
                losses.support_inactive_leakage_by_scale,
            ),
            (
                "support_document_mean_by_scale",
                losses.support_document_mean_by_scale,
            ),
            (
                "support_document_rms_by_scale",
                losses.support_document_rms_by_scale,
            ),
            (
                "support_document_covariance_by_scale",
                losses.support_document_covariance_by_scale,
            ),
            ("coefficient_mse_by_scale", losses.coefficient_by_scale),
            (
                "normalized_target_mean_by_scale",
                losses.normalized_target_mean_by_scale,
            ),
            (
                "normalized_target_rms_by_scale",
                losses.normalized_target_rms_by_scale,
            ),
            (
                "normalized_target_std_by_scale",
                losses.normalized_target_std_by_scale,
            ),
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
            ("a_route_nll", losses.a_route_nll),
            ("b_route_nll", losses.b_route_nll),
            ("a_route_accuracy", losses.a_route_accuracy),
            ("b_route_accuracy", losses.b_route_accuracy),
            ("a_route_perplexity", losses.a_route_perplexity),
            ("b_route_perplexity", losses.b_route_perplexity),
            *successor_values,
            ("a_epsilon_ztc_target_nll", losses.a_target_nll),
            (
                "a_epsilon_ztc_unquantized_accuracy",
                losses.a_unquantized_accuracy,
            ),
            (
                "b_epsilon_ztc_unquantized_accuracy",
                losses.b_unquantized_accuracy,
            ),
            ("b_epsilon_ztc_location_mae", losses.b_location_mae),
            ("a_b_epsilon_ztc_location_mae", losses.a_b_location_mae),
            ("metadata_rvq_fit", losses.metadata_rvq_fit),
            ("route_rvq_fit", losses.route_rvq_fit),
            (
                "a_route_field_fit",
                model_forward.encoding.a_route_field_fit_loss,
            ),
            (
                "a_route_latent_fit",
                model_forward.encoding.a_route_latent_fit_loss,
            ),
            (
                "b_route_field_fit",
                model_forward.encoding.b_route_field_fit_loss,
            ),
            (
                "b_route_latent_fit",
                model_forward.encoding.b_route_latent_fit_loss,
            ),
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
                model_forward.auxiliary_states.a_estimate.program
                .token_document_offsets,
            ),
            (
                "b_route_code_document_offsets",
                model_forward.auxiliary_states.b_estimate.program
                .token_document_offsets,
            ),
            (
                "a_route_code_active_stage_counts",
                model_forward.auxiliary_states.a_estimate.program
                .active_stage_counts,
            ),
            (
                "b_route_code_active_stage_counts",
                model_forward.auxiliary_states.b_estimate.program
                .active_stage_counts,
            ),
            ("a_route_document_field_fit", a_document_route_fit),
            ("b_route_document_field_fit", b_document_route_fit),
            (
                "a_pre_rvq_context_finite",
                model_forward.auxiliary_states.a_estimate
                .pre_rvq_context_finite_fraction,
            ),
            (
                "b_pre_rvq_context_finite",
                model_forward.auxiliary_states.b_estimate
                .pre_rvq_context_finite_fraction,
            ),
            (
                "a_pre_rvq_field_finite",
                model_forward.auxiliary_states.a_estimate
                .pre_rvq_field_finite_fraction,
            ),
            (
                "b_pre_rvq_field_finite",
                model_forward.auxiliary_states.b_estimate
                .pre_rvq_field_finite_fraction,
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
                    model_forward.auxiliary_states
                    .decoded_document_scale_input_scales
                ).to(torch.float32).mean(),
            ),
            (
                "decoded_metadata_descriptor_absolute_maximum",
                torch.nan_to_num(
                    model_forward.auxiliary_states
                    .decoded_document_scale_input_scales,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).abs().amax(),
            ),
            (
                "a_selected_fraction",
                policy_operands.a_estimator_selections[:documents]
                .float().mean(),
            ),
            (
                "b_selected_fraction",
                policy_operands.b_estimator_selections[:documents]
                .float().mean(),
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
                policy_operands.a_rvq_active_stage_counts[:documents]
                .float().mean(),
            ),
            (
                "b_rvq_active_stage_count",
                policy_operands.b_rvq_active_stage_counts[:documents]
                .float().mean(),
            ),
            ("ground_truth_rows", coefficients.logical_row_count),
            ("a_rows", model_forward.a_route.logical_row_count),
            ("b_rows", model_forward.b_route.logical_row_count),
            ("a_route_status", model_forward.a_route.status),
            ("b_route_status", model_forward.b_route.status),
            (
                "a_route_required_row_capacity",
                model_forward.a_route.required_row_capacity,
            ),
            (
                "b_route_required_row_capacity",
                model_forward.b_route.required_row_capacity,
            ),
            ("gradient_norm", gradient_norm),
            ("finite_update", finite_value),
            ("finite_since_report", finite_since_report),
            ("gradient_finite_fractions", gradient_fractions),
            ("gradient_nonfinite_counts", gradient_nonfinite),
            ("gradient_finite_absolute_maxima", gradient_maxima),
            ("parameter_finite_fractions", parameter_fractions),
            ("parameter_nonfinite_counts", parameter_nonfinite),
            ("parameter_finite_absolute_maxima", parameter_maxima),
            ("executed_scale_js", tree_statistics.scale_row_distribution_js),
            (
                "executed_row_ratio",
                tree_statistics.reconstructed_to_target_row_ratio,
            ),
            (
                "successor_mask_js",
                tree_statistics.successor_mask_distribution_js,
            ),
            (
                "successor_mask_accuracy",
                tree_statistics.successor_mask_accuracy,
            ),
            (
                "executed_document_row_wasserstein",
                tree_statistics.executed_distribution
                .document_log2_row_count_wasserstein,
            ),
            (
                "executed_document_row_error",
                tree_statistics.executed_distribution
                .document_log2_row_ratio_absolute_mean,
            ),
            (
                "executed_branching_js",
                tree_statistics.executed_distribution
                .branching_arity_distribution_js,
            ),
            (
                "executed_depth_error",
                tree_statistics.executed_distribution
                .normalized_deepest_scale_absolute_error,
            ),
            (
                "decoded_document_row_wasserstein",
                tree_statistics.decoded_coefficient_distribution
                .document_log2_row_count_wasserstein,
            ),
            (
                "decoded_branching_js",
                tree_statistics.decoded_coefficient_distribution
                .branching_arity_distribution_js,
            ),
            (
                "decoded_depth_error",
                tree_statistics.decoded_coefficient_distribution
                .normalized_deepest_scale_absolute_error,
            ),
            *tuple(
                (name, source_statistics[name]) for name in source_statistics
            ),
        )
        arrival = self._publisher.publish(values)
        if arrival is None:
            return False

        context = {
            "report_started": self._report_started,
            "report_finished": report_finished,
            "phase_spans": self._phase_trace.snapshot(),
            "report_images": self._report_images,
            "state": dict(state),
            "physical": physical,
            "active_scale_count": active_scale_count,
            "model_row_capacities": model_row_capacities,
            "streaming_expected_rows_per_document": (
                streaming_expected_rows_per_document
            ),
            "model_call_memory_baseline_bytes": (
                self._model_call_memory_baseline_bytes
            ),
            "model_forward_live_memory_bytes": (
                self._model_forward_live_memory_bytes
            ),
            "model_forward_live_memory_delta_bytes": (
                self._model_forward_live_memory_delta_bytes
            ),
            "model_forward_peak_memory_bytes": (
                self._model_forward_peak_memory_bytes
            ),
            "model_forward_peak_memory_delta_bytes": (
                self._model_forward_peak_memory_delta_bytes
            ),
            "model_call_peak_memory_bytes": (
                self._model_call_peak_memory_bytes
            ),
            "model_call_peak_memory_delta_bytes": (
                self._model_call_peak_memory_delta_bytes
            ),
            "learning_rate": learning_rate,
            "documents": documents,
            "a_probability": a_probability,
            "b_probability": b_probability,
            "training_fraction": training_fraction,
            "sampled_distribution": dict(sampled_distribution),
            "source_statistic_names": tuple(source_statistics),
            "successor_enabled": successor_losses is not None,
            "curriculum": curriculum,
            "diloco": diloco_telemetry,
            "outer_update": adoption_telemetry,
            "rvq_stage_count": (
                self._model.config.epsilon_ztc_field.rvq_stage_count
            ),
            "rvq_codebook_size": (
                self._model.config.epsilon_ztc_field.rvq_codebook_size
            ),
        }
        self._futures.append(
            self._executor.submit(self._consume, arrival, context)
        )
        self._report_started = torch.cuda.Event(enable_timing=True)
        self._report_started.record()
        self._report_images = 0
        self._model_call_memory_baseline_bytes = 0
        self._model_forward_live_memory_bytes = 0
        self._model_forward_live_memory_delta_bytes = 0
        self._model_forward_peak_memory_bytes = 0
        self._model_forward_peak_memory_delta_bytes = 0
        self._model_call_peak_memory_bytes = 0
        self._model_call_peak_memory_delta_bytes = 0
        finite_since_report.fill_(1)
        return True

    def _consume(self, arrival, context) -> None:
        values = arrival.wait_consume(lambda arrived: arrived)

        def scalar(name):
            return values[name][0]

        def rvq_code_statistics(prefix):
            stage_count = context["rvq_stage_count"]
            codebook_size = context["rvq_codebook_size"]
            documents = context["documents"]
            active = tuple(
                int(value)
                for value in values[
                    f"{prefix}_route_code_active_stage_counts"
                ][:documents]
            )
            offsets = tuple(
                int(value)
                for value in values[
                    f"{prefix}_route_code_document_offsets"
                ][: documents + 1]
            )
            tokens = values[f"{prefix}_route_code_token_ids"]
            document_fit = values[f"{prefix}_route_document_field_fit"]
            prefix_histogram = [0] * (stage_count + 1)
            usage = [[0] * codebook_size for _ in range(stage_count)]
            fit_total = [0.0] * (stage_count + 1)
            fit_count = [0] * (stage_count + 1)
            for document, count in enumerate(active):
                prefix_histogram[count] += 1
                fit_total[count] += float(document_fit[document])
                fit_count[count] += 1
                begin = offsets[document]
                for stage in range(count):
                    usage[stage][int(tokens[begin + stage])] += 1
            return {
                "entropy_bits": scalar(f"{prefix}_route_code_entropy_bits"),
                "prefix_length_histogram": prefix_histogram,
                "code_usage_by_stage": usage,
                "field_fit_by_prefix_length": [
                    {
                        "prefix_tokens": count,
                        "documents": fit_count[count],
                        "mean": (
                            fit_total[count] / fit_count[count]
                            if fit_count[count]
                            else None
                        ),
                    }
                    for count in range(stage_count + 1)
                ],
            }

        nonfinite_gradient_parameters = {
            name: {
                "nonfinite_coordinates": int(nonfinite_count),
                "finite_fraction": finite_fraction,
                "finite_absolute_maximum": finite_absolute_maximum,
            }
            for (
                name,
                finite_fraction,
                nonfinite_count,
                finite_absolute_maximum,
            ) in zip(
                self._gradient_parameter_names,
                values["gradient_finite_fractions"],
                values["gradient_nonfinite_counts"],
                values["gradient_finite_absolute_maxima"],
                strict=True,
            )
            if nonfinite_count
        }
        nonfinite_model_parameters = {
            name: {
                "nonfinite_coordinates": int(nonfinite_count),
                "finite_fraction": finite_fraction,
                "finite_absolute_maximum": finite_absolute_maximum,
            }
            for (
                name,
                finite_fraction,
                nonfinite_count,
                finite_absolute_maximum,
            ) in zip(
                self._gradient_parameter_names,
                values["parameter_finite_fractions"],
                values["parameter_nonfinite_counts"],
                values["parameter_finite_absolute_maxima"],
                strict=True,
            )
            if nonfinite_count
        }
        report_seconds = context["report_started"].elapsed_time(
            context["report_finished"]
        ) / 1000.0
        phase_seconds = CudaPhaseTrace.elapsed_seconds(context["phase_spans"])
        state = context["state"]
        successor = (
            None
            if not context["successor_enabled"]
            else {
                "teacher_nll": scalar("successor_teacher_nll"),
                "student_nll": scalar("successor_student_nll"),
                "decoder_nll": scalar("successor_decoder_nll"),
                "information_gap": scalar("successor_information_gap"),
                "teacher_accuracy": scalar("successor_teacher_accuracy"),
                "decoder_accuracy": scalar("successor_decoder_accuracy"),
            }
        )
        source_distribution = {
            name: values[name]
            for name in context["source_statistic_names"]
        }
        sampled_distribution = context["sampled_distribution"]
        record = {
            "phase": "training",
            "step": state["steps"],
            "optimizer_updates": state["optimizer_updates"],
            "images_seen": state["images_seen"],
            "local_images_seen": state["local_images_seen"],
            "training_seconds": state["training_seconds"],
            "images_per_second": context["report_images"] / report_seconds,
            "phase_seconds": phase_seconds,
            "model_calls_this_update": 1,
            "optimizer_update_applied": bool(scalar("finite_update")),
            "model_call_documents": context["physical"],
            "active_scale_count": context["active_scale_count"],
            "workspace_row_capacity": context["model_row_capacities"][0],
            "source_workspace_row_capacity": context[
                "model_row_capacities"
            ][0],
            "a_workspace_row_capacity": context[
                "model_row_capacities"
            ][1],
            "b_workspace_row_capacity": context[
                "model_row_capacities"
            ][2],
            "streaming_preembed_expected_rows_per_document": context[
                "streaming_expected_rows_per_document"
            ],
            "model_call_memory_baseline_bytes": context[
                "model_call_memory_baseline_bytes"
            ],
            "model_forward_live_memory_bytes": context[
                "model_forward_live_memory_bytes"
            ],
            "model_forward_live_memory_delta_bytes": context[
                "model_forward_live_memory_delta_bytes"
            ],
            "model_forward_peak_memory_bytes": context[
                "model_forward_peak_memory_bytes"
            ],
            "model_forward_peak_memory_delta_bytes": context[
                "model_forward_peak_memory_delta_bytes"
            ],
            "model_call_peak_memory_bytes": context[
                "model_call_peak_memory_bytes"
            ],
            "model_call_peak_memory_delta_bytes": context[
                "model_call_peak_memory_delta_bytes"
            ],
            "learning_rate": context["learning_rate"],
            "loss": scalar("reconstruction_loss"),
            "epsilon_ztc_field_objective": scalar(
                "epsilon_ztc_field_objective"
            ),
            "optimization_objective": scalar("optimization_objective"),
            "loss_components": {
                "total": values["support_total_by_scale"],
                "prefix": values["support_prefix_by_scale"],
                "band_relative": values["support_band_relative_by_scale"],
                "marginal_gain": values["support_marginal_gain_by_scale"],
                "inactive_leakage": values[
                    "support_inactive_leakage_by_scale"
                ],
                "document_mean": values["support_document_mean_by_scale"],
                "document_rms": values["support_document_rms_by_scale"],
                "document_covariance": values[
                    "support_document_covariance_by_scale"
                ],
            },
            "coefficient_mse_by_scale": values["coefficient_mse_by_scale"],
            "normalized_target_mean_by_scale": values[
                "normalized_target_mean_by_scale"
            ],
            "normalized_target_rms_by_scale": values[
                "normalized_target_rms_by_scale"
            ],
            "normalized_target_std_by_scale": values[
                "normalized_target_std_by_scale"
            ],
            "normalization_log2_scale_rmse_by_scale": values[
                "normalization_log2_scale_rmse_by_scale"
            ],
            "normalization_scale_finite_fraction_by_scale": values[
                "normalization_scale_finite_fraction_by_scale"
            ],
            "normalized_detail_moment_dispersion": scalar(
                "normalized_detail_moment_dispersion"
            ),
            "a_route_nll": scalar("a_route_nll"),
            "b_route_nll": scalar("b_route_nll"),
            "a_route_accuracy": scalar("a_route_accuracy"),
            "b_route_accuracy": scalar("b_route_accuracy"),
            "a_route_perplexity": scalar("a_route_perplexity"),
            "b_route_perplexity": scalar("b_route_perplexity"),
            "epsilon_successor": successor,
            "a_epsilon_ztc_target_nll": scalar("a_epsilon_ztc_target_nll"),
            "a_epsilon_ztc_unquantized_accuracy": scalar(
                "a_epsilon_ztc_unquantized_accuracy"
            ),
            "b_epsilon_ztc_unquantized_accuracy": scalar(
                "b_epsilon_ztc_unquantized_accuracy"
            ),
            "b_epsilon_ztc_location_mae": scalar(
                "b_epsilon_ztc_location_mae"
            ),
            "a_b_epsilon_ztc_location_mae": scalar(
                "a_b_epsilon_ztc_location_mae"
            ),
            "a_ground_truth_route_perplexity_ema": math.exp(
                min(float(state["a_ground_truth_nll_ema"]), 80.0)
            ),
            "b_ground_truth_route_perplexity_ema": math.exp(
                min(float(state["b_ground_truth_nll_ema"]), 80.0)
            ),
            "a_estimator_probability": context["a_probability"],
            "b_estimator_probability": context["b_probability"],
            "a_estimator_selection_fraction": scalar("a_selected_fraction"),
            "b_estimator_selection_fraction": scalar("b_selected_fraction"),
            "dense_control_selection_fraction": scalar(
                "dense_control_selected_fraction"
            ),
            "a_rvq_active_stage_count": scalar("a_rvq_active_stage_count"),
            "b_rvq_active_stage_count": scalar("b_rvq_active_stage_count"),
            "task_data_distribution_fraction": context["training_fraction"],
            "rvq_sampling_temperature": sampled_distribution[
                "rvq_temperature"
            ],
            "rvq_prefix_dropout_probability": sampled_distribution[
                "rvq_prefix_dropout_probability"
            ],
            "metadata_rvq_fit_loss": scalar("metadata_rvq_fit"),
            "epsilon_ztc_field_rvq_fit_loss": scalar("route_rvq_fit"),
            "a_epsilon_ztc_field_fit_loss": scalar("a_route_field_fit"),
            "a_epsilon_ztc_latent_fit_loss": scalar("a_route_latent_fit"),
            "b_epsilon_ztc_field_fit_loss": scalar("b_route_field_fit"),
            "b_epsilon_ztc_latent_fit_loss": scalar("b_route_latent_fit"),
            "rvq_route_codes": {
                "a": rvq_code_statistics("a"),
                "b": rvq_code_statistics("b"),
            },
            "a_pre_rvq_context_finite_fraction": scalar(
                "a_pre_rvq_context_finite"
            ),
            "b_pre_rvq_context_finite_fraction": scalar(
                "b_pre_rvq_context_finite"
            ),
            "a_pre_rvq_field_finite_fraction": scalar(
                "a_pre_rvq_field_finite"
            ),
            "b_pre_rvq_field_finite_fraction": scalar(
                "b_pre_rvq_field_finite"
            ),
            "source_coefficient_finite_fraction": scalar(
                "source_coefficient_finite"
            ),
            "source_coefficient_absolute_maximum": scalar(
                "source_coefficient_absolute_maximum"
            ),
            "source_coefficient_nonfinite_rows_by_scale": list(
                values["source_coefficient_nonfinite_rows_by_scale"]
            ),
            "a_content_latent_finite_fraction": scalar(
                "a_content_latent_finite"
            ),
            "a_content_latent_absolute_maximum": scalar(
                "a_content_latent_absolute_maximum"
            ),
            "public_content_latent_finite_fraction": scalar(
                "public_content_latent_finite"
            ),
            "public_content_latent_absolute_maximum": scalar(
                "public_content_latent_absolute_maximum"
            ),
            "decoded_coefficient_finite_fraction": scalar(
                "decoded_coefficient_finite"
            ),
            "decoded_coefficient_absolute_maximum": scalar(
                "decoded_coefficient_absolute_maximum"
            ),
            "decoded_coefficient_nonfinite_rows_by_scale": list(
                values["decoded_coefficient_nonfinite_rows_by_scale"]
            ),
            "decoded_metadata_scale_finite_fraction": scalar(
                "decoded_metadata_descriptor_finite"
            ),
            "decoded_metadata_scale_absolute_maximum": scalar(
                "decoded_metadata_descriptor_absolute_maximum"
            ),
            "ground_truth_sparse_rows": int(scalar("ground_truth_rows")),
            "source_distribution": source_distribution,
            "a_sparse_rows": int(scalar("a_rows")),
            "b_sparse_rows": int(scalar("b_rows")),
            "a_route_status": int(scalar("a_route_status")),
            "b_route_status": int(scalar("b_route_status")),
            "a_route_required_row_capacity": int(
                scalar("a_route_required_row_capacity")
            ),
            "b_route_required_row_capacity": int(
                scalar("b_route_required_row_capacity")
            ),
            "executed_vs_ground_truth_scale_js": scalar("executed_scale_js"),
            "executed_to_ground_truth_row_ratio": scalar(
                "executed_row_ratio"
            ),
            "successor_mask_distribution_js": scalar("successor_mask_js"),
            "successor_mask_accuracy": scalar("successor_mask_accuracy"),
            "executed_document_log2_row_count_wasserstein": scalar(
                "executed_document_row_wasserstein"
            ),
            "executed_document_log2_row_ratio_absolute_mean": scalar(
                "executed_document_row_error"
            ),
            "executed_branching_arity_distribution_js": scalar(
                "executed_branching_js"
            ),
            "executed_normalized_deepest_scale_absolute_error": scalar(
                "executed_depth_error"
            ),
            "decoded_document_log2_row_count_wasserstein": scalar(
                "decoded_document_row_wasserstein"
            ),
            "decoded_branching_arity_distribution_js": scalar(
                "decoded_branching_js"
            ),
            "decoded_normalized_deepest_scale_absolute_error": scalar(
                "decoded_depth_error"
            ),
            "gradient_norm": scalar("gradient_norm"),
            "nonfinite_gradient_parameters": nonfinite_gradient_parameters,
            "nonfinite_model_parameters": nonfinite_model_parameters,
            "finite_since_report": bool(scalar("finite_since_report")),
            "curriculum": context["curriculum"],
            "diloco": context["diloco"],
            "outer_update": context["outer_update"],
        }
        self._telemetry.write(json.dumps(record, sort_keys=True) + "\n")
        self._telemetry.flush()

    def finish(self) -> None:
        for future in self._futures:
            future.result()
        self._executor.shutdown(wait=True)
        self._telemetry.close()


__all__ = ["SparseTrainingReporter"]
