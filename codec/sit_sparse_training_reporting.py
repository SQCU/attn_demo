"""Device report publication and host telemetry consumption for sparse SIT."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json

import torch

from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from codec.sit_sparse_training_observations import CudaPhaseTrace
from src.data import sparse_coefficient_source_statistics


class SparseTrainingReporter:
    """Publish device observations and consume them on one host writer lane."""

    __slots__ = (
        "_data_module",
        "_current_model_call_memory_baseline_bytes",
        "_device",
        "_executor",
        "_field_descent_origin",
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
        "_previous_applied_optimizer_updates",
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
        initial_applied_optimizer_updates: int,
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
        self._field_descent_origin = None
        self._previous_applied_optimizer_updates = (
            initial_applied_optimizer_updates
        )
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
        model_values,
        target_document_row_counts,
        successor_enabled: bool,
        optimization_objective,
        gradient_norm,
        numerically_finite,
        transaction_complete,
        update_accepted,
        accepted_since_report,
        applied_optimizer_updates,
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
        self._phase_trace.end("training_statistics")
        source_statistics = sparse_coefficient_source_statistics(
            self._data_module,
            coefficients,
            target_document_row_counts,
        )
        gradient_fractions, gradient_nonfinite, gradient_maxima = (
            gradient_statistics
        )
        parameter_fractions, parameter_nonfinite, parameter_maxima = (
            parameter_statistics
        )
        values = (
            ("optimization_objective", optimization_objective),
            *model_values,
            ("gradient_norm", gradient_norm),
            ("numerically_finite", numerically_finite),
            ("transaction_complete", transaction_complete),
            ("update_accepted", update_accepted),
            ("accepted_since_report", accepted_since_report),
            ("applied_optimizer_updates", applied_optimizer_updates),
            ("gradient_finite_fractions", gradient_fractions),
            ("gradient_nonfinite_counts", gradient_nonfinite),
            ("gradient_finite_absolute_maxima", gradient_maxima),
            ("parameter_finite_fractions", parameter_fractions),
            ("parameter_nonfinite_counts", parameter_nonfinite),
            ("parameter_finite_absolute_maxima", parameter_maxima),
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
            "successor_enabled": successor_enabled,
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
        accepted_since_report.fill_(1)
        return True

    def _consume(self, arrival, context) -> None:
        values = arrival.wait_consume(lambda arrived: arrived)

        def scalar(name):
            return values[name][0]

        def integer_distribution(name):
            observed = tuple(
                int(value) for value in values[name][: context["documents"]]
            )
            finite = tuple(value for value in observed if value >= 0)
            octaves = {}
            for value in finite:
                lower = 1 << max(value, 1).bit_length() - 1
                label = f"[{lower},{lower * 2})"
                octaves[label] = octaves.get(label, 0) + 1
            return {
                "count": len(observed),
                "uncapped": len(observed) - len(finite),
                "minimum": min(finite) if finite else None,
                "maximum": max(finite) if finite else None,
                "mean": (
                    sum(finite) / len(finite) if finite else None
                ),
                "octave_histogram": octaves,
            }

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
                    # Wide finite-scalar ids are binned per byte vocabulary,
                    # matching the device-side usage histograms.
                    usage[stage][
                        int(tokens[begin + stage]) % codebook_size
                    ] += 1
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

        def gradient_group_statistics(parameter_prefix):
            selected = tuple(
                (
                    finite_fraction,
                    nonfinite_count,
                    absolute_maximum,
                )
                for (
                    name,
                    finite_fraction,
                    nonfinite_count,
                    absolute_maximum,
                ) in zip(
                    self._gradient_parameter_names,
                    values["gradient_finite_fractions"],
                    values["gradient_nonfinite_counts"],
                    values["gradient_finite_absolute_maxima"],
                    strict=True,
                )
                if name.startswith(parameter_prefix)
            )
            return {
                "parameter_tensors": len(selected),
                "nonzero_parameter_tensors": sum(
                    absolute_maximum > 0.0
                    for _finite, _nonfinite, absolute_maximum in selected
                ),
                "minimum_finite_fraction": min(
                    (finite for finite, _nonfinite, _maximum in selected),
                    default=1.0,
                ),
                "nonfinite_coordinates": sum(
                    int(nonfinite)
                    for _finite, nonfinite, _maximum in selected
                ),
                "absolute_maximum": max(
                    (
                        maximum
                        for _finite, _nonfinite, maximum in selected
                    ),
                    default=0.0,
                ),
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
        source_distribution = {
            name: values[name]
            for name in context["source_statistic_names"]
        }
        sampled_distribution = context["sampled_distribution"]
        applied_optimizer_updates = int(scalar("applied_optimizer_updates"))
        applied_optimizer_updates_since_report = (
            applied_optimizer_updates
            - self._previous_applied_optimizer_updates
        )
        self._previous_applied_optimizer_updates = applied_optimizer_updates
        numerically_finite = bool(scalar("numerically_finite"))
        transaction_complete = bool(scalar("transaction_complete"))
        update_accepted = bool(scalar("update_accepted"))
        accepted_images_seen = applied_optimizer_updates * context["physical"]

        def task_scalar(name):
            return scalar(name) if update_accepted else None

        def task_value(name):
            return values[name] if update_accepted else None

        successor = (
            None
            if not context["successor_enabled"] or not update_accepted
            else {
                "teacher_nll": scalar("successor_teacher_nll"),
                "student_nll": scalar("successor_student_nll"),
                "decoder_nll": scalar("successor_decoder_nll"),
                "information_gap": scalar("successor_information_gap"),
                "teacher_accuracy": scalar("successor_teacher_accuracy"),
                "decoder_accuracy": scalar("successor_decoder_accuracy"),
            }
        )

        field_values = None
        if update_accepted:
            field_values = {
                "b_target_nll": scalar("b_epsilon_ztc_target_nll"),
                "a_target_nll": scalar("a_epsilon_ztc_target_nll"),
                "a_distillation_nll": scalar(
                    "a_epsilon_ztc_distillation_nll"
                ),
                "rvq_fit_loss": scalar("route_rvq_fit"),
            }
        if self._field_descent_origin is None and field_values is not None:
            self._field_descent_origin = (
                accepted_images_seen,
                applied_optimizer_updates,
                field_values,
            )
        field_optimization_window = None
        if self._field_descent_origin is not None and field_values is not None:
            origin_images, origin_updates, origin_values = (
                self._field_descent_origin
            )
            field_optimization_window = {
                "accepted_images_since_origin": (
                    accepted_images_seen - origin_images
                ),
                "applied_updates_since_origin": (
                    applied_optimizer_updates - origin_updates
                ),
                "metrics": {
                    name: {
                        "origin": origin_values[name],
                        "current": current,
                        "change": current - origin_values[name],
                        "fractional_change": (
                            (current - origin_values[name])
                            / max(abs(origin_values[name]), 1.0e-12)
                        ),
                    }
                    for name, current in field_values.items()
                },
            }
        record = {
            "phase": "training",
            "step": state["steps"],
            "optimizer_update_attempts": state["steps"],
            "applied_optimizer_updates": applied_optimizer_updates,
            "applied_optimizer_updates_since_report": (
                applied_optimizer_updates_since_report
            ),
            "skipped_optimizer_update_attempts": (
                int(state["steps"]) - applied_optimizer_updates
            ),
            "accepted_images_seen_per_accelerator": accepted_images_seen,
            "presented_images_seen": state["images_seen"],
            "presented_local_images_seen": state["local_images_seen"],
            "training_seconds": state["training_seconds"],
            "images_per_second": (
                applied_optimizer_updates_since_report
                * context["physical"]
                / report_seconds
            ),
            "presented_images_per_second": (
                context["report_images"] / report_seconds
            ),
            "phase_seconds": phase_seconds,
            "model_calls_this_update": 1,
            "numerically_finite": numerically_finite,
            "transaction_complete": transaction_complete,
            "optimizer_update_applied": update_accepted,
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
            "reconstruction_objective": task_scalar("reconstruction_loss"),
            "epsilon_ztc_field_objective": task_scalar(
                "epsilon_ztc_field_objective"
            ),
            "optimization_objective": task_scalar("optimization_objective"),
            "loss_components": {
                "total": task_value("support_total_by_scale"),
                "prefix": task_value("support_prefix_by_scale"),
                "band_relative": task_value("support_band_relative_by_scale"),
                "marginal_gain": task_value("support_marginal_gain_by_scale"),
                "inactive_leakage": task_value(
                    "support_inactive_leakage_by_scale"
                ),
                "document_mean": task_value(
                    "support_document_mean_by_scale"
                ),
                "document_rms": task_value("support_document_rms_by_scale"),
                "document_covariance": task_value(
                    "support_document_covariance_by_scale"
                ),
            },
            "coefficient_mse_by_scale": task_value(
                "coefficient_mse_by_scale"
            ),
            "reconstruction_scale_present": task_value(
                "reconstruction_scale_present"
            ),
            "reconstruction_scalar_count_by_scale": task_value(
                "reconstruction_scalar_count_by_scale"
            ),
            "normalized_target_mean_by_scale": task_value(
                "normalized_target_mean_by_scale"
            ),
            "normalized_target_rms_by_scale": task_value(
                "normalized_target_rms_by_scale"
            ),
            "normalized_target_std_by_scale": task_value(
                "normalized_target_std_by_scale"
            ),
            "normalization_log2_scale_rmse_by_scale": task_value(
                "normalization_log2_scale_rmse_by_scale"
            ),
            "normalization_scale_finite_fraction_by_scale": task_value(
                "normalization_scale_finite_fraction_by_scale"
            ),
            "normalized_detail_moment_dispersion": task_scalar(
                "normalized_detail_moment_dispersion"
            ),
            "a_epsilon_ztc_distillation_nll": task_scalar(
                "a_epsilon_ztc_distillation_nll"
            ),
            "b_epsilon_ztc_target_nll": task_scalar(
                "b_epsilon_ztc_target_nll"
            ),
            "epsilon_successor": successor,
            "a_epsilon_ztc_target_nll": task_scalar(
                "a_epsilon_ztc_target_nll"
            ),
            "a_epsilon_ztc_supervised_edges": task_scalar(
                "a_epsilon_ztc_supervised_edges"
            ),
            "b_epsilon_ztc_supervised_edges": task_scalar(
                "b_epsilon_ztc_supervised_edges"
            ),
            "a_epsilon_ztc_supervised_events": task_scalar(
                "a_epsilon_ztc_supervised_events"
            ),
            "b_epsilon_ztc_supervised_events": task_scalar(
                "b_epsilon_ztc_supervised_events"
            ),
            "epsilon_ztc_optimization_window": field_optimization_window,
            "b_epsilon_ztc_location_mae": task_scalar(
                "b_epsilon_ztc_location_mae"
            ),
            "a_b_epsilon_ztc_location_mae": task_scalar(
                "a_b_epsilon_ztc_location_mae"
            ),
            "a_epsilon_ztc_target_nll_ema": state["a_ground_truth_nll_ema"],
            "b_epsilon_ztc_target_nll_ema": state["b_ground_truth_nll_ema"],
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
            "metadata_rvq_fit_loss": task_scalar("metadata_rvq_fit"),
            "epsilon_ztc_field_rvq_fit_loss": task_scalar("route_rvq_fit"),
            "a_epsilon_ztc_field_fit_loss": task_scalar("a_route_field_fit"),
            "a_epsilon_ztc_latent_fit_loss": task_scalar("a_route_latent_fit"),
            "b_epsilon_ztc_field_fit_loss": task_scalar("b_route_field_fit"),
            "b_epsilon_ztc_latent_fit_loss": task_scalar("b_route_latent_fit"),
            "rvq_route_codes": (
                {
                    "a": rvq_code_statistics("a"),
                    "b": rvq_code_statistics("b"),
                }
                if update_accepted
                else None
            ),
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
            "published_a_rows": int(scalar("a_rows")),
            "published_b_rows": int(scalar("b_rows")),
            "route_publication_document_rows": {
                "ground_truth": integer_distribution(
                    "ground_truth_document_rows"
                ),
                "a_executed": integer_distribution("a_document_rows"),
                "b_executed": integer_distribution("b_document_rows"),
            },
            "a_route_status": int(scalar("a_route_status")),
            "b_route_status": int(scalar("b_route_status")),
            "a_route_required_row_capacity": int(
                scalar("a_route_required_row_capacity")
            ),
            "b_route_required_row_capacity": int(
                scalar("b_route_required_row_capacity")
            ),
            "executed_vs_ground_truth_scale_js": task_scalar(
                "executed_scale_js"
            ),
            "executed_to_ground_truth_row_ratio": task_scalar(
                "executed_row_ratio"
            ),
            "successor_mask_distribution_js": task_scalar(
                "successor_mask_js"
            ),
            "successor_mask_accuracy": task_scalar("successor_mask_accuracy"),
            "executed_document_log2_row_count_wasserstein": task_scalar(
                "executed_document_row_wasserstein"
            ),
            "executed_document_log2_row_ratio_absolute_mean": task_scalar(
                "executed_document_row_error"
            ),
            "executed_branching_arity_distribution_js": task_scalar(
                "executed_branching_js"
            ),
            "executed_normalized_deepest_scale_absolute_error": task_scalar(
                "executed_depth_error"
            ),
            "decoded_document_log2_row_count_wasserstein": task_scalar(
                "decoded_document_row_wasserstein"
            ),
            "decoded_branching_arity_distribution_js": task_scalar(
                "decoded_branching_js"
            ),
            "decoded_normalized_deepest_scale_absolute_error": task_scalar(
                "decoded_depth_error"
            ),
            "gradient_norm": scalar("gradient_norm"),
            "epsilon_ztc_gradient_statistics": {
                "a": gradient_group_statistics(
                    "a_epsilon_ztc_estimator."
                ),
                "b": gradient_group_statistics(
                    "b_epsilon_ztc_estimator."
                ),
            },
            "nonfinite_gradient_parameters": nonfinite_gradient_parameters,
            "nonfinite_model_parameters": nonfinite_model_parameters,
            "all_updates_accepted_since_report": bool(
                scalar("accepted_since_report")
            ),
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
