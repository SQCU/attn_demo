"""Strict held-out evaluation for counted sparse multi-LOD SIT checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import statistics
import time
from pathlib import Path
from typing import cast

import torch

from codec.device_evaluation_arrival import (
    CudaDeviceEvaluationPublisher,
    DeviceEvaluationArrivals,
)
from codec.device_evaluation_report import consume_device_evaluation
from codec.device_statistical_program import evaluate_device_statistical_relation
from codec.eval_figures import write_route_comparison_strip
from codec.sit_continuous_experiment import (
    DTYPES,
    build_codec,
    complete_checkpoint_model_configuration,
    literal_metadata_transport,
)
from codec.sit_capacity_execution import (
    decode_sit_with_capacity_growth,
    execute_sit_with_capacity_growth,
)
from codec.sit_evaluation_configuration import (
    resolve_evaluation_configuration,
)
from codec.sparse_coefficient_evaluation import (
    sparse_coefficient_reconstruction_relation,
)
from codec.text_ocr_metrics import (
    paired_evidence_ocr_distribution,
)
from src.data.configuration import (
    load_data_source_configuration,
)
from src.data import (
    LinearSchedule,
    acquire_sparse_coefficient_program,
    allocate_sparse_coefficient_token_workspace,
    allocate_sparse_policy_operand_arena,
    open_sparse_multilod_autoencoding_data_module,
    prepare_sparse_multilod_ground_truth_batch,
    release_sparse_coefficient_program,
    retire_sparse_coefficient_program,
    sparse_metadata_token_capacity_per_document,
    stage_sparse_coefficient_program,
    stage_sparse_policy_operand_arena,
)
from src.data.sparse_haar_device_view import (
    sparse_haar_prefix_device_view,
    sparse_haar_prefix_device_view_from_rows,
)
from src.data.spectral_morton_device_rows import counted_scalar_metric_space
from src.dnn.modules import ContinuousSpectralImageTokenizer
from src.terminal_host import terminal_host_scalar, terminal_host_values


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_FORMAT = "sit_sparse_multilod_training_v8_channel_lanes"
REPORT_FORMAT = "sit_sparse_multilod_device_statistical_evaluation_v2"


def _terminal_counted_scalar_metric_space(
    metric_space: Mapping[str, torch.Tensor],
) -> dict[str, object]:
    """Move compact counted-prefix coordinates through the receipt boundary."""

    return {
        name: (
            terminal_host_scalar(value)
            if value.ndim == 0
            else terminal_host_values(value)
        )
        for name, value in metric_space.items()
    }


def _checkpoint_rvq_temperature(
    configuration: Mapping[str, object],
    envelope: Mapping[str, object],
    evaluation: Mapping[str, object],
) -> float:
    explicit = evaluation.get("rvq_sampling_temperature")
    if explicit is not None:
        return max(2.0**-24, float(explicit))
    training = cast(Mapping[str, object], configuration["training"])
    state = cast(Mapping[str, object], envelope["training_state"])
    fraction = min(
        1.0,
        float(state["training_seconds"])
        / max(float(training["maximum_training_seconds"]), 1.0e-12),
    )
    distribution = cast(
        Mapping[str, object], training["task_data_distribution"]
    )
    return max(
        2.0**-24,
        LinearSchedule.from_configuration(
            cast(Mapping[str, object], distribution["rvq_temperature"])
        ).at(fraction),
    )


def _row_counts(offsets: torch.Tensor) -> list[list[int]]:
    return terminal_host_values(offsets.diff(dim=1).transpose(0, 1))


def _sparse_join_coverage(
    decoding,
    references,
    document_count: int,
) -> dict[str, object]:
    """Matched-row denominators joining the decoded route to the GT tree.

    The present-gated ``matched_count`` pattern of
    ``src.data.sparse_tree_statistics._successor_comparison_kernel`` consumes a
    precomputed flat join (``target_positions``/``target_present``) that the
    public forward result does not expose, so the same matched counts are
    computed here with torch ops over the row identity tensors
    ``(document, scale, Morton brick ordinal)``.
    """

    predicted_rows = int(terminal_host_scalar(decoding.logical_row_count))
    target_rows = int(terminal_host_scalar(references.logical_row_count))
    predicted_documents = decoding.document_ids[:predicted_rows].to(torch.int64)
    predicted_scales = decoding.scale_ids[:predicted_rows].to(torch.int64)
    predicted_ordinals = decoding.ordinals[:predicted_rows].to(torch.int64)
    target_documents = references.document_ids[:target_rows].to(torch.int64)
    target_scales = references.scale_ids[:target_rows].to(torch.int64)
    target_row_ordinals = references.ordinals[:target_rows].to(torch.int64)

    def _span(left: torch.Tensor, right: torch.Tensor) -> int:
        populated = tuple(tensor for tensor in (left, right) if tensor.numel())
        if not populated:
            return 1
        maximum = torch.stack(tuple(tensor.max() for tensor in populated)).max()
        return int(terminal_host_scalar(maximum)) + 1

    scale_span = _span(predicted_scales, target_scales)
    ordinal_span = _span(predicted_ordinals, target_row_ordinals)
    predicted_keys = (
        predicted_documents * scale_span + predicted_scales
    ) * ordinal_span + predicted_ordinals
    target_keys = (
        target_documents * scale_span + target_scales
    ) * ordinal_span + target_row_ordinals
    matched_flags = torch.isin(predicted_keys, target_keys)
    matched_by_document = torch.bincount(
        predicted_documents[matched_flags],
        minlength=document_count,
    )
    predicted_by_document = torch.bincount(
        predicted_documents,
        minlength=document_count,
    )
    target_by_document = torch.bincount(
        target_documents,
        minlength=document_count,
    )
    unmatched_predicted = predicted_by_document - matched_by_document
    unmatched_target = target_by_document - matched_by_document
    return {
        "join_key": "document/scale/morton_brick_ordinal",
        "matched_rows": int(terminal_host_scalar(matched_by_document.sum())),
        "unmatched_predicted_rows": int(
            terminal_host_scalar(unmatched_predicted.sum())
        ),
        "unmatched_target_rows": int(
            terminal_host_scalar(unmatched_target.sum())
        ),
        "matched_rows_by_document": terminal_host_values(
            matched_by_document
        ),
        "unmatched_predicted_rows_by_document": terminal_host_values(
            unmatched_predicted
        ),
        "unmatched_target_rows_by_document": terminal_host_values(
            unmatched_target
        ),
    }


def _deepest_prefix_measures(
    report_value: Mapping[str, object],
) -> tuple[int, dict[str, float]]:
    """Deepest-prefix image-statistic measures plus coefficient MSE."""

    image_groups = cast(
        Mapping[str, Mapping[str, object]],
        report_value["image_statistics_by_complete_content_scales"],
    )
    deepest = max(int(key) for key in image_groups)
    measures = {
        name: float(value)
        for name, value in image_groups[str(deepest)].items()
        if isinstance(value, (int, float))
    }
    coefficient_groups = cast(
        Mapping[str, Mapping[str, object]],
        report_value["coefficient_reconstruction_by_complete_content_scales"],
    )
    coefficient_deepest = max(int(key) for key in coefficient_groups)
    measures["coefficient_mse"] = float(
        coefficient_groups[str(coefficient_deepest)]["coefficient_mse"]
    )
    histogram_groups = cast(
        Mapping[str, Mapping[str, object]],
        report_value.get(
            "color_histogram_conditioning_controls_by_complete_content_scales",
            {},
        ),
    )
    if histogram_groups:
        histogram_deepest = max(int(key) for key in histogram_groups)
        histogram_value = histogram_groups[str(histogram_deepest)].get(
            "color_histogram_binned_w1"
        )
        if isinstance(histogram_value, (int, float)):
            # Input-invariant color histograms are a named failure mode;
            # this measure is its detector, aggregated with mean and
            # variance across draws by the route matrix.
            measures["color_histogram_w1"] = float(histogram_value)
    terminal_ocr = report_value.get("terminal_ocr")
    if isinstance(terminal_ocr, Mapping):
        for name in (
            "character_recovery",
            "mismatched_character_recovery",
            "word_support",
            "mismatched_word_support",
        ):
            value = terminal_ocr.get(name)
            if isinstance(value, (int, float)):
                measures[f"ocr_{name}"] = float(value)
    return deepest, measures


def _execute_public_codec(
    model: ContinuousSpectralImageTokenizer,
    prepared,
    *,
    row_capacity: int,
    document_count: int,
    scale_count: int,
    metadata_token_capacity_per_document: int,
    route_mode: str,
    sampling_temperature: float,
    rng_counter: int,
    rng_seed: int,
):
    reference = prepared.execution_coefficients.values
    modes = {
        "ground_truth": (False, False),
        "a_only": (True, False),
        "b_only": (False, True),
        "public": (True, True),
    }
    try:
        use_a, use_b = modes[route_mode]
    except KeyError as error:
        raise ValueError(f"unknown evaluation route mode {route_mode!r}") from error
    if sampling_temperature <= 0.0:
        raise ValueError("evaluation RVQ sampling temperature must be positive")
    policy_arena = allocate_sparse_policy_operand_arena(
        reference.device, document_capacity=document_count
    )
    stage_sparse_policy_operand_arena(
        policy_arena,
        document_count=document_count,
        a_estimator_probability=float(use_a),
        b_estimator_probability=float(use_b),
        rvq_sampling_temperature=sampling_temperature,
        rvq_prefix_dropout_probability=0.0,
        minimum_rvq_prefix_tokens=(
            model.config.epsilon_ztc_field.rvq_stage_count
        ),
        maximum_rvq_prefix_tokens=(
            model.config.epsilon_ztc_field.rvq_stage_count
        ),
        active_scale_count=scale_count,
        minimum_threshold_scale=(
            prepared.rejection_minimum_threshold_scale
        ),
        budget_minimum_scale=prepared.rejection_budget_minimum_scale,
        rng_counter=rng_counter,
        seed=rng_seed,
    )
    forward, _, row_capacity = execute_sit_with_capacity_growth(
        model,
        prepared,
        policy_arena.operands,
        initial_row_capacity=row_capacity,
        document_capacity=document_count,
        scale_capacity=scale_count,
        metadata_token_capacity_per_document=(
            metadata_token_capacity_per_document
        ),
    )
    if not use_b:
        return forward, forward.decoding

    decoding, _ = decode_sit_with_capacity_growth(
        model,
        forward.sparsity_operand,
        forward.encoding,
        reference=reference,
        initial_row_capacity=row_capacity,
        document_capacity=document_count,
        scale_capacity=scale_count,
    )
    return forward, decoding


def _evaluation_source_configuration(reference: str) -> dict:
    """Load a source configuration with training-only rate keys removed.

    The rejection budget is a training-curriculum operand.  The evaluator
    is not entitled to read or interpret that training key: evaluation
    references and routes are unbudgeted unless an evaluation-owned rate
    operand is explicitly declared in the evaluation section.  Removal is
    recursive so mixture members cannot carry one in either.  Provenance:
    docs/eval-metric-regression-archaeology-20260821.md.
    """

    configuration = load_data_source_configuration(reference)

    def strip(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if (
                    key == "rejection"
                    and isinstance(value, dict)
                    and "budget" in value
                ):
                    value["budget"] = None
                strip(value)
        elif isinstance(node, list):
            for item in node:
                strip(item)

    strip(configuration)
    return configuration


def evaluate_checkpoint_envelope(
    path: Path,
    envelope: Mapping[str, object],
    *,
    device_name: str,
    evaluation_profile: str | None = None,
    evaluation_overrides: Mapping[str, object] | None = None,
    output_suffix: str | None = None,
    last_complete_scales: int | None = None,
    route_mode: str = "ground_truth",
    rng_counter: int = 0,
    rng_seed: int = 0,
    _shared_runtime: dict[str, object] | None = None,
) -> Path:
    """Evaluate one sparse checkpoint through its public encode/decode ABI."""

    evaluation_wallclock_started = time.perf_counter()
    configuration = cast(Mapping[str, object], envelope["configuration"])
    evaluation = resolve_evaluation_configuration(
        cast(Mapping[str, object], configuration["evaluation"]),
        profile=evaluation_profile,
        overrides=evaluation_overrides,
    )
    model_values = complete_checkpoint_model_configuration(configuration)
    serialization = cast(
        Mapping[str, object], model_values["coefficient_serialization"]
    )
    if _shared_runtime:
        device = cast(torch.device, _shared_runtime["device"])
        sample_keys = cast(tuple[int, ...], _shared_runtime["sample_keys"])
        data_module = _shared_runtime["data_module"]
        staged = _shared_runtime["staged"]
        references = _shared_runtime["references"]
        document_count = int(_shared_runtime["document_count"])
        row_count = int(_shared_runtime["row_count"])
        scale_count = int(_shared_runtime["scale_count"])
        prepared = _shared_runtime["prepared"]
        model = cast(
            ContinuousSpectralImageTokenizer,
            _shared_runtime["model"],
        )
        rates = cast(tuple[int, ...], _shared_runtime["rates"])
    else:
        device = torch.device(device_name)
        torch.cuda.set_device(device)
        dtype = DTYPES[str(model_values["dtype"])]
        sample_keys = tuple(int(value) for value in evaluation["sample_keys"])
        data_configuration = dict(
            cast(Mapping[str, object], configuration["data"])
        )
        if "data_configuration" in evaluation:
            data_configuration["configuration"] = str(
                evaluation["data_configuration"]
            )
        data_configuration["configuration"] = (
            _evaluation_source_configuration(
                str(data_configuration["configuration"])
            )
        )
        data_module = open_sparse_multilod_autoencoding_data_module(
            model_configuration=model_values,
            data_configuration=data_configuration,
            device=device,
            policy_document_capacity=len(sample_keys),
        )
        configured_maximum = evaluation.get("maximum_scale_count")
        if configured_maximum is None:
            training_state = cast(Mapping[str, object], envelope["training_state"])
            curriculum_state = cast(
                Mapping[str, object], training_state.get("resolution_curriculum", {})
            )
            curriculum_configuration = cast(
                Mapping[str, object],
                cast(Mapping[str, object], configuration["training"])[
                    "resolution_curriculum"
                ],
            )
            maximum_scale_count = int(
                curriculum_state.get(
                    "active_scale_count",
                    curriculum_configuration["initial_completed_scale_count"],
                )
            )
        else:
            maximum_scale_count = int(configured_maximum)
        data_module, staged = acquire_sparse_coefficient_program(
            data_module, len(sample_keys)
        )
        staged.sample_ids.copy_(torch.tensor(sample_keys, dtype=torch.int64))
        data_module, staged = stage_sparse_coefficient_program(
            data_module, staged, maximum_scale_count
        )
        data_module, references = retire_sparse_coefficient_program(
            data_module, staged
        )
        if _shared_runtime is not None:
            _shared_runtime["data_module"] = data_module
            _shared_runtime["staged"] = staged
        document_count = references.document_scale_counts.shape[0]
        row_count = references.values.shape[0]
        scale_count = references.scale_count
        metadata_width = int(
            cast(Mapping[str, object], model_values["metadata_rvq"])[
                "descriptor_width"
            ]
        )
        token_workspace = allocate_sparse_coefficient_token_workspace(
            references.values,
            row_capacity=references.values.shape[0],
            document_capacity=document_count,
            scale_capacity=scale_count,
            metadata_descriptor_width=metadata_width,
        )
        prepared = prepare_sparse_multilod_ground_truth_batch(
            data_module, references, token_workspace
        )
        model = cast(
            ContinuousSpectralImageTokenizer,
            build_codec(model_values, device=device, dtype=dtype),
        ).to(device)
        model.load_state_dict(
            cast(Mapping[str, torch.Tensor], envelope["model_state"]),
            strict=True,
        )
        model.eval()
        all_rates = tuple(range(1, scale_count + 1))
        rates = (
            all_rates
            if last_complete_scales is None
            else all_rates[-int(last_complete_scales) :]
        )
        if _shared_runtime is not None:
            _shared_runtime.update({
                "device": device,
                "sample_keys": sample_keys,
                "data_module": data_module,
                "staged": staged,
                "references": references,
                "document_count": document_count,
                "row_count": row_count,
                "scale_count": scale_count,
                "prepared": prepared,
                "model": model,
                "rates": rates,
            })
    evaluation["evaluated_complete_scales"] = list(rates)
    pinned_budget = evaluation.get("pinned_count_budget")
    if pinned_budget is not None:
        # Evaluation-owned rate operand (the reservation documented in
        # _evaluation_source_configuration): pin every document's count
        # budget so quality can be reported per rate point.
        prepared.rejection_budget.fill_(int(pinned_budget))
    evaluation_memory_baseline_bytes = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = torch.cuda.Event(enable_timing=True)
    finished = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        started.record()
        forward, decoding = _execute_public_codec(
            model,
            prepared,
            row_capacity=row_count,
            document_count=document_count,
            scale_count=scale_count,
            metadata_token_capacity_per_document=(
                sparse_metadata_token_capacity_per_document(
                    data_module,
                    model.encoder.maximum_single_row_metadata_token_count
                )
            ),
            route_mode=route_mode,
            sampling_temperature=_checkpoint_rvq_temperature(
                configuration,
                envelope,
                evaluation,
            ),
            rng_counter=rng_counter,
            rng_seed=rng_seed,
        )
        finished.record()
    finished.synchronize()
    model_seconds = started.elapsed_time(finished) / 1000.0

    output_name = (
        path.stem if output_suffix is None else f"{path.stem}_{output_suffix}"
    )
    output_directory = ROOT / str(evaluation["output_directory"]) / output_name
    output_directory.mkdir(parents=True, exist_ok=True)
    training_state = cast(Mapping[str, object], envelope["training_state"])
    metric_side = int(evaluation["device_metric_side"])
    rate_tensor = torch.tensor(rates, dtype=torch.int64, device=device)
    metric_started = torch.cuda.Event(enable_timing=True)
    metric_finished = torch.cuda.Event(enable_timing=True)
    metric_started.record()
    target_view = sparse_haar_prefix_device_view(
        references,
        torch.tensor((scale_count,), dtype=torch.int64, device=device),
        maximum_edge=metric_side,
    )
    reconstruction_view = sparse_haar_prefix_device_view_from_rows(
        values=decoding.values,
        valid_counts=decoding.valid_counts,
        ordinals=decoding.ordinals,
        logical_row_count=decoding.logical_row_count,
        scale_document_offsets=decoding.scale_document_offsets,
        document_scale_counts=references.document_scale_counts,
        coefficient_layout_geometry=(
            references.coefficient_layout_geometry
        ),
        requested_scale_counts=rate_tensor,
        channel_capacity=references.channel_capacity,
        cells_per_brick=references.cells_per_brick,
        maximum_edge=metric_side,
    )
    decoded_scale_counts = (
        decoding.scale_document_offsets.diff(dim=1)
        .transpose(0, 1)
        .cumsum(dim=1)
    )
    retained_embeddings = decoded_scale_counts.index_select(
        1,
        (rate_tensor - 1).clamp_max(decoded_scale_counts.shape[1] - 1),
    ).transpose(0, 1)
    device_evaluation = evaluate_device_statistical_relation(
        target_view,
        reconstruction_view,
        sample_keys=torch.tensor(
            sample_keys, dtype=torch.int64, device=device
        ),
        retained_embeddings=retained_embeddings,
        continuous_payload_values=(
            retained_embeddings * int(model_values["latent_dim"])
        ),
        configuration=evaluation,
    )
    metric_finished.record()
    evidence_rate_indices = (
        tuple(range(len(rates)))
        if str(evaluation["evidence_rate_policy"]) == "all"
        else (len(rates) - 1,)
    )
    evidence_documents = min(
        int(evaluation["evidence_views"]), document_count
    )
    publisher = CudaDeviceEvaluationPublisher(
        device=device,
        image_shape=(
            1 + 2 * len(evidence_rate_indices),
            evidence_documents,
            references.channel_capacity,
            metric_side,
            metric_side,
        ),
    )
    arrivals = cast(
        DeviceEvaluationArrivals,
        publisher.publish(
            device_evaluation,
            target_view,
            reconstruction_view,
            evidence_documents=evidence_documents,
            evidence_rate_indices=torch.tensor(
                evidence_rate_indices, dtype=torch.int64, device=device
            ),
        ),
    )
    device_report = consume_device_evaluation(
        arrivals,
        device_evaluation,
        sample_keys=sample_keys,
        rates=rates,
        rate_name="complete_content_scales",
        evidence_rate_indices=evidence_rate_indices,
        evidence_documents=evidence_documents,
        metric_side=metric_side,
        histogram_bins=int(evaluation["histogram_bins"]),
        covariance_lag_radius=int(evaluation["covariance_lag_radius"]),
        evidence_descriptor_index=int(
            evaluation["geometry_evidence_descriptor_index"]
        ),
        evidence_level_index=int(
            evaluation["geometry_evidence_level_index"]
        ),
        evidence_side=int(evaluation["evidence_side"]),
        output=output_directory,
        checkpoint_step=int(training_state["steps"]),
    )
    metric_finished.synchronize()
    device_evaluation_seconds = metric_started.elapsed_time(metric_finished) / 1000.0
    terminal = {
        "statistics_by_rate": {
            str(rate): device_report.report["statistics_by_rate"][index]
            for index, rate in enumerate(rates)
        },
        "histogram_conditioning_controls_by_rate": {
            str(rate): {
                "color_histogram_binned_w1": device_report.report[
                    "statistics_by_rate"
                ][index]["color_histogram_w1"]
            }
            for index, rate in enumerate(rates)
        },
        "image_statistic_nulls": device_report.report[
            "image_statistic_nulls"
        ],
        "covariance_reference": {},
        "strict_image_evaluation": {
            "measurement_relation": device_report.report[
                "measurement_relation"
            ],
            "control_relations": device_report.report[
                "control_relations"
            ],
            "evidence": device_report.evidence,
            "metric_backend": "cuda_device_relation",
        },
        "native_shapes": device_report.report["display_shapes"],
        "evaluation_shape": (
            device_report.report["display_shapes"][0]
            if all(
                shape == device_report.report["display_shapes"][0]
                for shape in device_report.report["display_shapes"]
            )
            else None
        ),
    }
    ocr_configuration = cast(
        Mapping[str, object] | None,
        evaluation.get("ocr"),
    )
    terminal_ocr = (
        None
        if ocr_configuration is None
        else paired_evidence_ocr_distribution(
            tuple(
                output_directory / str(row["evidence_png"])
                for row in device_report.evidence
                if int(row["rate"]) == max(rates)
            ),
            panel_side=int(evaluation["evidence_side"]),
            executable=str(ocr_configuration["executable"]),
            page_segmentation_mode=int(
                ocr_configuration["page_segmentation_mode"]
            ),
            timeout_seconds=float(ocr_configuration["timeout_seconds"]),
        )
    )

    metadata_transport = literal_metadata_transport(
        model,
        forward.encoding.metadata_document_offsets,
    )
    route_counts = terminal_host_values(
        forward.sparsity_operand.token_document_offsets.diff()
    )
    route_token_offsets = terminal_host_values(
        forward.sparsity_operand.token_document_offsets
    )
    route_token_values = terminal_host_values(
        forward.sparsity_operand.token_ids
    )
    route_tokens_by_document = [
        [
            int(route_token_values[position])
            for position in range(
                int(route_token_offsets[document]),
                int(route_token_offsets[document + 1]),
            )
        ]
        for document in range(len(route_counts))
    ]
    target_counts = _row_counts(references.scale_document_offsets)
    decoded_counts = _row_counts(decoding.scale_document_offsets)
    target_total = int(terminal_host_scalar(references.logical_row_count))
    decoded_total = int(terminal_host_scalar(decoding.logical_row_count))
    counted_scalar_metrics = {
        "target": _terminal_counted_scalar_metric_space(
            counted_scalar_metric_space(
                values=references.values[:target_total],
                document_ids=references.document_ids[:target_total],
                scale_ids=references.scale_ids[:target_total],
                ordinals=references.ordinals[:target_total],
                valid_counts=references.valid_counts[:target_total],
                coefficient_layout_geometry=(
                    references.coefficient_layout_geometry
                ),
                channel_capacity=references.channel_capacity,
                cells_per_brick=references.cells_per_brick,
            )
        ),
        "reconstruction": _terminal_counted_scalar_metric_space(
            counted_scalar_metric_space(
                values=decoding.values[:decoded_total],
                document_ids=decoding.document_ids[:decoded_total],
                scale_ids=decoding.scale_ids[:decoded_total],
                ordinals=decoding.ordinals[:decoded_total],
                valid_counts=decoding.valid_counts[:decoded_total],
                coefficient_layout_geometry=(
                    references.coefficient_layout_geometry
                ),
                channel_capacity=references.channel_capacity,
                cells_per_brick=references.cells_per_brick,
            )
        ),
    }
    decoded_row_addresses = None
    if evaluation.get("dump_route_rows"):
        dump_documents = terminal_host_values(
            decoding.document_ids[:decoded_total]
        )
        dump_scales = terminal_host_values(
            decoding.scale_ids[:decoded_total]
        )
        dump_ordinals = terminal_host_values(
            decoding.ordinals[:decoded_total]
        )
        decoded_row_addresses = {}
        for row in range(decoded_total):
            decoded_row_addresses.setdefault(
                int(dump_documents[row]), []
            ).append((int(dump_scales[row]), int(dump_ordinals[row])))
        decoded_row_addresses = {
            str(document): sorted(rows)
            for document, rows in sorted(decoded_row_addresses.items())
        }
    coefficient_relation = sparse_coefficient_reconstruction_relation(
        prediction_values=decoding.values,
        prediction_document_ids=decoding.document_ids,
        prediction_scale_ids=decoding.scale_ids,
        prediction_ordinals=decoding.ordinals,
        logical_prediction_rows=decoding.logical_row_count,
        prediction_row_count=decoded_total,
        target_values=references.values,
        target_document_ids=references.document_ids,
        target_scale_ids=references.scale_ids,
        target_ordinals=references.ordinals,
        target_valid_counts=references.valid_counts,
        logical_target_rows=references.logical_row_count,
        target_row_count=target_total,
        coefficient_layout_geometry=(
            references.coefficient_layout_geometry
        ),
        scale_count=max(rates),
    )
    coefficient_columns = terminal_host_values(
        torch.stack(
            (
                coefficient_relation.squared_error,
                coefficient_relation.scalar_count.to(torch.float32),
                coefficient_relation.mean_squared_error,
            ),
            dim=1,
        )
    )
    coefficient_reports = {
        str(rate): {
            "total": float(coefficient_columns[rate - 1][2]),
            "coefficient_mse": float(coefficient_columns[rate - 1][2]),
            "squared_error": float(coefficient_columns[rate - 1][0]),
            "compared_scalar_count": int(coefficient_columns[rate - 1][1]),
        }
        for rate in rates
    }
    native_geometry = terminal_host_values(
        references.coefficient_layout_geometry
    )
    sampled_log_relative_epsilon = terminal_host_values(
        forward.encoding.log_relative_epsilon.flatten().float()
    )
    join_coverage = _sparse_join_coverage(
        decoding,
        references,
        document_count,
    )
    reported_configuration = dict(configuration)
    reported_configuration["evaluation"] = evaluation
    reported_training_state = dict(training_state)
    reported_training_state["presented_images_seen"] = (
        reported_training_state.pop("images_seen")
    )
    evaluation_peak_memory_bytes = torch.cuda.max_memory_allocated(device)
    evaluation_wallclock_seconds = (
        time.perf_counter() - evaluation_wallclock_started
    )
    admission_receipt = {
        "campaign_identity": {
            "configuration_name": str(configuration["name"]),
            "registration": configuration.get(
                "channel_agnostic_admission_campaign"
            ),
            "evaluation_profile": evaluation_profile,
        },
        "charged_token_rates": {
            "unit": "tokens_per_document",
            "metadata_tokens_by_document": metadata_transport[
                "token_counts_by_document"
            ],
            "route_tokens_by_document": route_counts,
            "target_route_rows_by_document_and_scale": target_counts,
            "decoded_route_rows_by_document_and_scale": decoded_counts,
            "coefficient_tokens_by_complete_content_scales": [
                {
                    "complete_scales": rate,
                    "tokens_by_document": [
                        sum(row[:rate]) for row in decoded_counts
                    ],
                }
                for rate in rates
            ],
        },
        "quality_measure_paths": {
            "reconstruction_correlation": (
                "image_statistics_by_complete_content_scales/"
                "*/spatial_correlation"
            ),
            "reconstruction_histogram_w1": (
                "image_statistics_by_complete_content_scales/"
                "*/color_histogram_w1"
            ),
        },
        "execution_resources": {
            "wallclock_measurement_span": (
                "checkpoint_envelope_evaluation_before_eval_json_write"
            ),
            "wallclock_seconds": evaluation_wallclock_seconds,
            "documents_per_wallclock_second": (
                document_count / evaluation_wallclock_seconds
            ),
            "memory_measurement_span": (
                "public_model_execution_through_terminal_receipt_relations"
            ),
            "device_memory_baseline_bytes": (
                evaluation_memory_baseline_bytes
            ),
            "peak_device_memory_bytes": evaluation_peak_memory_bytes,
            "peak_device_memory_delta_bytes": max(
                0,
                evaluation_peak_memory_bytes
                - evaluation_memory_baseline_bytes,
            ),
        },
    }
    report = {
        "format": REPORT_FORMAT,
        "checkpoint": str(path),
        "checkpoint_format": envelope["format"],
        "configuration": reported_configuration,
        "codec_name": configuration["name"],
        "route_mode": route_mode,
        "route_draw": rng_counter,
        "steps": int(training_state["steps"]),
        "presented_images_seen": int(training_state["images_seen"]),
        "training_seconds": float(training_state["training_seconds"]),
        "training_state": reported_training_state,
        "sample_keys": list(sample_keys),
        "sampled_log_relative_epsilon_by_document": (
            sampled_log_relative_epsilon
        ),
        "evaluation_throughput": {
            "packed_documents": document_count,
            "model_seconds": model_seconds,
            "model_documents_per_second": document_count / model_seconds,
            "device_statistical_relation_seconds": (
                device_evaluation_seconds
            ),
            "device_statistical_documents_per_second": (
                document_count / device_evaluation_seconds
            ),
        },
        "channel_agnostic_admission_receipt": admission_receipt,
        "evaluation_shape": terminal["evaluation_shape"],
        "evaluation_shapes": terminal["native_shapes"],
        "source_native_shapes": [
            geometry[:2] for geometry in native_geometry
        ],
        "counted_scalar_metric_space": counted_scalar_metrics,
        "literal_metadata_transport": metadata_transport,
        "compact_route_transport": {
            "rvq_tokens_by_document": route_counts,
            "rvq_token_ids_by_document": route_tokens_by_document,
            "rvq_stage_count": int(
                cast(Mapping[str, object], model_values["epsilon_ztc_field"])[
                    "rvq_stage_count"
                ]
            ),
            "rvq_codebook_size": int(
                cast(Mapping[str, object], model_values["epsilon_ztc_field"])[
                    "rvq_codebook_size"
                ]
            ),
        },
        "routing": {
            "target_rows": target_total,
            "decoded_rows": decoded_total,
            "decoded_to_target_row_ratio": decoded_total / max(target_total, 1),
            "target_rows_by_document_and_scale": target_counts,
            "decoded_rows_by_document_and_scale": decoded_counts,
            "join_coverage": join_coverage,
            **(
                {"decoded_row_addresses_by_document": decoded_row_addresses}
                if decoded_row_addresses is not None
                else {}
            ),
        },
        "continuous_rates": [
            {
                "complete_scales": rate,
                "content_positions_by_document": [
                    sum(row[:rate]) for row in decoded_counts
                ],
                "continuous_values_by_document": [
                    sum(row[:rate]) * int(model_values["latent_dim"])
                    for row in decoded_counts
                ],
            }
            for rate in rates
        ],
        "coefficient_reconstruction_by_complete_content_scales": (
            coefficient_reports
        ),
        "image_statistics_by_complete_content_scales": terminal[
            "statistics_by_rate"
        ],
        "color_histogram_conditioning_controls_by_complete_content_scales": (
            terminal["histogram_conditioning_controls_by_rate"]
        ),
        "image_statistic_nulls": terminal["image_statistic_nulls"],
        "covariance_reference": terminal["covariance_reference"],
        "strict_image_evaluation": terminal["strict_image_evaluation"],
        "terminal_ocr": terminal_ocr,
        "documents": [
            {
                "view": document,
                "sample_key": sample_keys[document],
                "native_shape": native_geometry[document][:2],
                "display_shape": terminal["native_shapes"][document],
                "target_coefficient_rows": sum(target_counts[document]),
                "decoded_coefficient_rows": sum(decoded_counts[document]),
                "literal_metadata_tokens": metadata_transport[
                    "token_counts_by_document"
                ][document],
                "compact_route_tokens": route_counts[document],
                "content_positions_per_scale": decoded_counts[document],
            }
            for document in range(document_count)
        ],
        "decoder_boundary": [
            "literal_metadata_token_ids",
            "compact_epsilon_ztc_field_rvq_code",
            "counted_route_aligned_content_latents",
            "exact_geometry_header",
        ],
        "bitrate_qualification": (
            "Metadata and route token counts are exact. Continuous latent "
            "scalar counts are reported without a discrete payload-byte claim."
        ),
    }
    report_path = output_directory / "eval.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if _shared_runtime is None:
        data_module = release_sparse_coefficient_program(
            data_module,
            staged,
            torch.cuda.current_stream(device),
        )
    return report_path


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device_name: str,
    evaluation_profile: str | None = None,
    evaluation_overrides: Mapping[str, object] | None = None,
    output_suffix: str | None = None,
    last_complete_scales: int | None = None,
    route_mode: str | None = None,
) -> Path:
    """Load one checkpoint and evaluate every configured route semantics."""

    path = Path(checkpoint_path).expanduser().resolve()
    envelope = torch.load(path, map_location="cpu", weights_only=False)
    configuration = cast(Mapping[str, object], envelope["configuration"])
    evaluation = resolve_evaluation_configuration(
        cast(Mapping[str, object], configuration["evaluation"]),
        profile=evaluation_profile,
        overrides=evaluation_overrides,
    )
    modes = (
        (route_mode,)
        if route_mode is not None
        else tuple(str(value) for value in evaluation["route_modes"])
    )
    reports = []
    shared_runtime: dict[str, object] = {}
    sampled_draws = int(evaluation["sampled_route_draws"])
    try:
        for mode in modes:
            draws = 1 if mode == "ground_truth" else sampled_draws
            for draw in range(draws):
                suffix_parts = [
                    value
                    for value in (
                        output_suffix,
                        mode,
                        f"draw_{draw:02d}" if draws > 1 else None,
                    )
                    if value
                ]
                reports.append(
                    evaluate_checkpoint_envelope(
                        path,
                        envelope,
                        device_name=device_name,
                        evaluation_profile=evaluation_profile,
                        evaluation_overrides=evaluation_overrides,
                        output_suffix="_".join(suffix_parts),
                        last_complete_scales=last_complete_scales,
                        route_mode=mode,
                        rng_counter=draw,
                        rng_seed=0x51A7E,
                        _shared_runtime=shared_runtime,
                    )
                )
    finally:
        if shared_runtime:
            data_module = shared_runtime["data_module"]
            data_module = release_sparse_coefficient_program(
                data_module,
                shared_runtime["staged"],
                torch.cuda.current_stream(
                    cast(torch.device, shared_runtime["device"])
                ),
            )
            shared_runtime["data_module"] = data_module
    manifest = reports[0].parent.parent / (
        f"{path.stem}_{output_suffix or 'evaluation'}_route_matrix.json"
    )
    report_values = [json.loads(report.read_text()) for report in reports]
    route_distribution = {}
    for mode in modes:
        mode_reports = [
            value for value in report_values if value["route_mode"] == mode
        ]
        metrics = {}
        for name in (
            "decoded_to_target_row_ratio",
        ):
            observations = [
                float(value["routing"][name]) for value in mode_reports
            ]
            finite_observations = [
                value for value in observations if math.isfinite(value)
            ]
            metrics[name] = {
                "count": len(observations),
                "nonfinite_count": (
                    len(observations) - len(finite_observations)
                ),
                "mean": (
                    statistics.fmean(finite_observations)
                    if finite_observations
                    else None
                ),
                "standard_deviation": (
                    statistics.stdev(finite_observations)
                    if len(finite_observations) > 1
                    else (0.0 if finite_observations else None)
                ),
            }
        route_distribution[mode] = metrics

    null_source = next(
        (
            value
            for value in report_values
            if value["route_mode"] == "ground_truth"
        ),
        report_values[0],
    )
    image_statistic_nulls = cast(
        Mapping[str, Mapping[str, object]],
        null_source.get("image_statistic_nulls", {}),
    ).get("per_image_channel_mean", {})
    geometry_nulls = cast(
        Mapping[str, Mapping[str, Mapping[str, object]]],
        null_source.get("strict_image_evaluation", {}),
    ).get("geometry_nulls", {}).get("wrong_image", {})
    measures_by_mode: dict[str, list[dict[str, float]]] = {}
    rate_information_loss: dict[str, list[dict[str, object]]] = {}
    deepest_prefix = None
    for value in report_values:
        prefix, measures = _deepest_prefix_measures(value)
        deepest_prefix = (
            prefix if deepest_prefix is None else max(deepest_prefix, prefix)
        )
        measures_by_mode.setdefault(str(value["route_mode"]), []).append(
            measures
        )
        routing = cast(Mapping[str, object], value.get("routing", {}))
        rate_information_loss.setdefault(
            str(value["route_mode"]), []
        ).append(
            {
                "route_draw": int(cast(int, value["route_draw"])),
                "target_rows": routing.get("target_rows"),
                "decoded_rows": routing.get("decoded_rows"),
                "decoded_to_target_row_ratio": routing.get(
                    "decoded_to_target_row_ratio"
                ),
                "spatial_correlation": measures.get("spatial_correlation"),
                "coefficient_mse": measures.get("coefficient_mse"),
                "color_histogram_w1": measures.get("color_histogram_w1"),
            }
        )
    ground_truth_rows = measures_by_mode.get("ground_truth", [])
    ground_truth_reference: dict[str, float] = {}
    if ground_truth_rows:
        for name in set().union(*ground_truth_rows):
            observations = [
                float(row[name])
                for row in ground_truth_rows
                if name in row and math.isfinite(float(row[name]))
            ]
            if observations:
                ground_truth_reference[name] = statistics.fmean(observations)
    measure_distribution: dict[str, dict[str, object]] = {}
    for mode in modes:
        rows = measures_by_mode.get(mode, [])
        names = sorted(set().union(*rows)) if rows else []
        mode_summary: dict[str, object] = {}
        for name in names:
            observations = [float(row[name]) for row in rows if name in row]
            finite = [
                value for value in observations if math.isfinite(value)
            ]
            entry: dict[str, object] = {
                "count": len(observations),
                "nonfinite_count": len(observations) - len(finite),
                "mean": statistics.fmean(finite) if finite else None,
                "standard_deviation": (
                    statistics.stdev(finite)
                    if len(finite) > 1
                    else (0.0 if finite else None)
                ),
                "minimum": min(finite) if finite else None,
                "maximum": max(finite) if finite else None,
            }
            reference = ground_truth_reference.get(name)
            delta = (
                cast(float, entry["mean"]) - reference
                if entry["mean"] is not None and reference is not None
                else None
            )
            if name in image_statistic_nulls:
                null_reference = (
                    "image_statistic_nulls/per_image_channel_mean"
                )
                null_value = float(
                    cast(float, image_statistic_nulls[name])
                )
            elif name in geometry_nulls:
                null_reference = "geometry_nulls/wrong_image"
                null_value = float(cast(float, geometry_nulls[name]))
            else:
                null_reference = None
                null_value = None
            entry["ground_truth_mean"] = reference
            entry["delta_vs_ground_truth"] = delta
            entry["null_reference"] = null_reference
            entry["null_reference_value"] = null_value
            entry["null_scaled_delta_vs_ground_truth"] = (
                delta / max(abs(null_value), 1e-12)
                if delta is not None and null_value is not None
                else None
            )
            mode_summary[name] = entry
        measure_distribution[mode] = mode_summary

    by_mode_draw = {
        (str(value["route_mode"]), int(value["route_draw"])): (
            value,
            report.parent,
        )
        for value, report in zip(report_values, reports)
    }
    ordered_modes = [
        mode
        for mode in ("ground_truth", "a_only", "b_only", "public")
        if mode in modes
    ]
    ordered_modes += [mode for mode in modes if mode not in ordered_modes]
    comparison_figures: list[str] = []
    reference_value, reference_directory = by_mode_draw[
        (ordered_modes[0], 0)
    ]
    strip_evaluation = cast(
        Mapping[str, object],
        cast(Mapping[str, object], reference_value["configuration"])[
            "evaluation"
        ],
    )
    evidence_side = int(cast(int, strip_evaluation["evidence_side"]))
    evidence_views = min(
        int(cast(int, strip_evaluation["evidence_views"])),
        len(cast(list, reference_value["sample_keys"])),
    )
    strip_deepest = max(
        int(key)
        for key in cast(
            Mapping[str, object],
            reference_value["image_statistics_by_complete_content_scales"],
        )
    )
    for view in range(evidence_views):
        evidence_name = (
            f"view_{view}_complete_content_scales_"
            f"{strip_deepest}_evidence.png"
        )
        input_evidence = reference_directory / evidence_name
        if not input_evidence.exists():
            continue
        columns = []
        for mode in ordered_modes:
            column_value, column_directory = by_mode_draw[(mode, 0)]
            column_evidence = column_directory / evidence_name
            if not column_evidence.exists():
                continue
            positions_by_document = next(
                cast(list, entry["content_positions_by_document"])
                for entry in cast(
                    list, column_value["continuous_rates"]
                )
                if int(cast(int, entry["complete_scales"])) == strip_deepest
            )
            realized_tokens = int(positions_by_document[view])
            native_height, native_width = (
                int(value)
                for value in cast(
                    list, column_value["documents"]
                )[view]["native_shape"]
            )
            tokens_per_pixel = realized_tokens / max(
                native_height * native_width, 1
            )
            epsilons = column_value.get(
                "sampled_log_relative_epsilon_by_document"
            )
            epsilon_text = (
                f"ln_rel_eps={float(epsilons[view]):+.4f}"
                if epsilons is not None
                else "ln_rel_eps=unrecorded"
            )
            columns.append(
                {
                    "evidence_png": column_evidence,
                    "header_lines": (
                        f"{mode} draw={int(column_value['route_draw'])}",
                        epsilon_text,
                        (
                            f"tokens={realized_tokens} "
                            f"tokens/px={tokens_per_pixel:.6f}"
                        ),
                    ),
                }
            )
        if not columns:
            continue
        figure_path = manifest.parent / f"route_comparison_view_{view}.png"
        write_route_comparison_strip(
            figure_path,
            input_evidence_png=input_evidence,
            evidence_side=evidence_side,
            header_lines=(
                (
                    "route-mode ablation (4.1): varies route_mode "
                    "(ground_truth/a_only/b_only) at fixed input and "
                    "sampled epsilon"
                ),
                (
                    "reads deepest-prefix image-statistic measures and "
                    "coefficient MSE (aggregated in route_matrix.json)"
                ),
                (
                    f"checkpoint={path.name} view={view} "
                    f"sample="
                    f"{int(cast(list, reference_value['sample_keys'])[view])}"
                    f" complete_content_scales={strip_deepest} "
                    "columns: input | per-mode reconstruction (draw 0)"
                ),
            ),
            columns=columns,
        )
        comparison_figures.append(figure_path.name)

    manifest.write_text(
        json.dumps(
            {
                "checkpoint": str(path),
                "route_modes": list(modes),
                "sampled_route_draws": sampled_draws,
                "reports": [str(report) for report in reports],
                "route_distribution": route_distribution,
                "measure_aggregation": {
                    "ablation_axis": "route_mode",
                    "measure_group": (
                        "deepest complete-content-scale prefix image "
                        "statistics plus coefficient_mse, aggregated "
                        "across draws per route mode"
                    ),
                    "deepest_complete_content_scales": deepest_prefix,
                    "delta_reference_mode": "ground_truth",
                    "null_references": {
                        "image_statistics": (
                            "image_statistic_nulls/per_image_channel_mean"
                        ),
                        "geometry": "geometry_nulls/wrong_image",
                    },
                },
                "measure_distribution": measure_distribution,
                "rate_information_loss": rate_information_loss,
                "route_comparison_figures": comparison_figures,
            },
            indent=2,
        )
        + "\n"
    )
    return manifest


__all__ = [
    "CHECKPOINT_FORMAT",
    "evaluate_checkpoint",
    "evaluate_checkpoint_envelope",
]
