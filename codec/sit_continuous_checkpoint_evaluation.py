"""Strict held-out evaluation for continuous Morton-causal SIT checkpoints."""

from collections.abc import Mapping
import json
from pathlib import Path
from typing import cast

import torch

from codec.device_evaluation_arrival import (
    CudaDeviceEvaluationPublisher,
    DeviceEvaluationArrivals,
)
from codec.device_evaluation_report import consume_device_evaluation
from codec.device_statistical_program import evaluate_device_statistical_relation
from codec.projection_execution_report import projection_execution_report
from codec.sit_evaluation_configuration import (
    resolve_evaluation_configuration,
)
from codec.sit_continuous_experiment import (
    DTYPES,
    complete_checkpoint_model_configuration,
    literal_metadata_transport,
)
from codec.sit_reference_oracle import (
    CHECKPOINT_FORMAT,
    build_reference_codec,
    reconstruct_task_with_auxiliary,
    target_coefficients,
)
from src.data import (
    open_spectral_autoencoding_data_module,
)
from src.data.sparse_haar_device_view import (
    sparse_haar_prefix_device_view_from_rows,
)
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.spectral_morton_device_rows import (
    counted_scalar_metric_space,
    spectral_morton_chunks_to_counted_haar_rows,
)
from src.terminal_host import terminal_host_scalar, terminal_host_values


ROOT = Path(__file__).resolve().parents[1]
REPORT_FORMAT = "sit_continuous_strict_evaluation_v2_literal_metadata"


def _terminal_counted_row_metric_space(
    metric_space: Mapping[str, torch.Tensor],
) -> dict[str, object]:
    """Move compact counted-row metric coordinates through the receipt boundary."""

    return {
        name: (
            terminal_host_scalar(value)
            if value.ndim == 0
            else terminal_host_values(value)
        )
        for name, value in metric_space.items()
    }


def evaluate_checkpoint_envelope(
    path: Path,
    envelope: Mapping[str, object],
    *,
    device_name: str,
    evaluation_profile: str | None = None,
    evaluation_overrides: Mapping[str, object] | None = None,
    output_suffix: str | None = None,
    last_complete_scales: int | None = None,
) -> Path:
    """Render all complete scale prefixes from one loaded dense checkpoint."""

    if envelope["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint {path}")
    configuration = envelope["configuration"]
    evaluation = resolve_evaluation_configuration(
        configuration["evaluation"],
        profile=evaluation_profile,
        overrides=evaluation_overrides,
    )
    data_model_values = complete_checkpoint_model_configuration(configuration)
    model_values = configuration["model"]
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    sample_keys = tuple(int(value) for value in evaluation["sample_keys"])
    dtype = DTYPES[str(model_values["dtype"])]
    data_configuration = dict(configuration["data"])
    if "data_configuration" in evaluation:
        data_configuration["configuration"] = str(
            evaluation["data_configuration"]
        )
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=data_model_values,
        data_configuration=data_configuration,
        device=device,
        model_dtype=dtype,
    )
    prepared = data_module.prepare(sample_keys)
    references = target_coefficients(prepared)
    training_context = prepared[1]
    model = build_reference_codec(
        model_values,
        device=device,
        dtype=dtype,
    )
    model.load_state_dict(envelope["model_state"], strict=True)
    model.eval()

    all_rates = tuple(range(1, len(model.config.tokens_per_scale) + 1))
    rates = (
        all_rates
        if last_complete_scales is None
        else all_rates[-int(last_complete_scales):]
    )
    evaluation["evaluated_complete_scales"] = [
        all_rates.index(rate) + 1 for rate in rates
    ]
    record_model_timing = bool(
        evaluation["record_model_timing"]
    )
    model_started = (
        torch.cuda.Event(enable_timing=True) if record_model_timing else None
    )
    model_finished = (
        torch.cuda.Event(enable_timing=True) if record_model_timing else None
    )
    # Cached NVFP4 packed tensors use source version counters to invalidate
    # their payloads.  ``inference_mode`` removes those counters entirely;
    # ``no_grad`` preserves them while still avoiding an evaluation graph.
    with torch.no_grad():
        if model_started is not None:
            model_started.record()
        encoded, output, decoder_context = reconstruct_task_with_auxiliary(
            model,
            prepared,
        )
        decoder_geometry = decoder_context["decoder_geometry"]
        if model_finished is not None:
            model_finished.record()
    model_seconds = (
        None
        if model_finished is None
        else model_started.elapsed_time(model_finished) / 1000.0
    )

    output_name = (
        path.stem
        if output_suffix is None
        else f"{path.stem}_{output_suffix}"
    )
    output_directory = (
        ROOT / str(evaluation["output_directory"]) / output_name
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    serialization = cast(
        ImageCoefficientSerialization,
        training_context["serialization"],
    )
    target_rows = spectral_morton_chunks_to_counted_haar_rows(
        cast(tuple[torch.Tensor, ...], training_context["target_scale_values"]),
        decoder_geometry,
        cells_per_brick=serialization.cells_per_brick,
    )
    reconstruction_rows = spectral_morton_chunks_to_counted_haar_rows(
        output.decoding.scale_values,
        decoder_geometry,
        cells_per_brick=serialization.cells_per_brick,
    )
    metric_side = int(evaluation["device_metric_side"])
    rate_tensor = torch.tensor(rates, dtype=torch.int64, device=device)
    metric_started = torch.cuda.Event(enable_timing=True)
    metric_finished = torch.cuda.Event(enable_timing=True)
    metric_started.record()
    target_view = sparse_haar_prefix_device_view_from_rows(
        values=target_rows.values,
        valid_counts=target_rows.valid_counts,
        ordinals=target_rows.ordinals,
        logical_row_count=target_rows.logical_row_count,
        scale_document_offsets=target_rows.scale_document_offsets,
        document_scale_counts=target_rows.document_scale_counts,
        coefficient_layout_geometry=target_rows.coefficient_layout_geometry,
        requested_scale_counts=torch.tensor(
            (len(all_rates),), dtype=torch.int64, device=device
        ),
        channel_capacity=target_rows.channel_capacity,
        cells_per_brick=target_rows.cells_per_brick,
        maximum_edge=metric_side,
    )
    reconstruction_view = sparse_haar_prefix_device_view_from_rows(
        values=reconstruction_rows.values,
        valid_counts=reconstruction_rows.valid_counts,
        ordinals=reconstruction_rows.ordinals,
        logical_row_count=reconstruction_rows.logical_row_count,
        scale_document_offsets=reconstruction_rows.scale_document_offsets,
        document_scale_counts=reconstruction_rows.document_scale_counts,
        coefficient_layout_geometry=(
            reconstruction_rows.coefficient_layout_geometry
        ),
        requested_scale_counts=rate_tensor,
        channel_capacity=reconstruction_rows.channel_capacity,
        cells_per_brick=reconstruction_rows.cells_per_brick,
        maximum_edge=metric_side,
    )
    scale_counts = torch.stack(
        tuple(
            offsets.diff().to(torch.int64)
            for offsets in decoder_geometry.scale_document_offsets
        )
    ).cumsum(dim=0)
    retained_embeddings = scale_counts.index_select(
        0, (rate_tensor - 1).clamp_max(scale_counts.shape[0] - 1)
    )
    device_evaluation = evaluate_device_statistical_relation(
        target_view,
        reconstruction_view,
        sample_keys=torch.tensor(sample_keys, dtype=torch.int64, device=device),
        retained_embeddings=retained_embeddings,
        continuous_payload_values=(
            retained_embeddings * int(model_values["latent_dim"])
        ),
        configuration=evaluation,
    )
    target_counted_metric_space = counted_scalar_metric_space(
        values=target_rows.values,
        document_ids=target_rows.document_ids,
        scale_ids=target_rows.scale_ids,
        ordinals=target_rows.ordinals,
        valid_counts=target_rows.valid_counts,
        coefficient_layout_geometry=(
            target_rows.coefficient_layout_geometry
        ),
        channel_capacity=target_rows.channel_capacity,
        cells_per_brick=target_rows.cells_per_brick,
    )
    reconstruction_counted_metric_space = counted_scalar_metric_space(
        values=reconstruction_rows.values,
        document_ids=reconstruction_rows.document_ids,
        scale_ids=reconstruction_rows.scale_ids,
        ordinals=reconstruction_rows.ordinals,
        valid_counts=reconstruction_rows.valid_counts,
        coefficient_layout_geometry=(
            reconstruction_rows.coefficient_layout_geometry
        ),
        channel_capacity=reconstruction_rows.channel_capacity,
        cells_per_brick=reconstruction_rows.cells_per_brick,
    )
    metric_finished.record()
    evidence_rate_indices = (
        tuple(range(len(rates)))
        if str(evaluation["evidence_rate_policy"]) == "all"
        else (len(rates) - 1,)
    )
    evidence_documents = min(
        int(evaluation["evidence_views"]), references.document_count
    )
    publisher = CudaDeviceEvaluationPublisher(
        device=device,
        image_shape=(
            1 + 2 * len(evidence_rate_indices),
            evidence_documents,
            max(layout.channels for layout in references.layouts),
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
        evidence_level_index=int(evaluation["geometry_evidence_level_index"]),
        evidence_side=int(evaluation["evidence_side"]),
        output=output_directory,
        checkpoint_step=int(envelope["training_state"]["steps"]),
    )
    metric_finished.synchronize()
    device_evaluation_seconds = (
        metric_started.elapsed_time(metric_finished) / 1000.0
    )
    counted_scalar_metrics = {
        "target": _terminal_counted_row_metric_space(
            target_counted_metric_space
        ),
        "reconstruction": _terminal_counted_row_metric_space(
            reconstruction_counted_metric_space
        ),
    }
    metadata_transport = literal_metadata_transport(
        model,
        output.encoding.metadata_document_offsets,
    )
    positions_per_scale_by_document = tuple(
        tuple(int(value) for value in terminal_host_values(offsets.diff()))
        for offsets in decoder_geometry.scale_document_offsets
    )
    rows_per_scale = tuple(
        sum(values) for values in positions_per_scale_by_document
    )
    lane_rows_by_projection = (
        sum(
            rows * layout.channels
            for rows, layout in zip(
                positions_per_scale_by_document[0],
                references.layouts,
                strict=True,
            )
        ),
        sum(
            rows * layout.channels
            for scale_rows in positions_per_scale_by_document[1:]
            for rows, layout in zip(
                scale_rows,
                references.layouts,
                strict=True,
            )
        ),
    )
    reported_configuration = dict(configuration)
    reported_configuration["evaluation"] = evaluation
    report = {
        "format": REPORT_FORMAT,
        "checkpoint": str(path),
        "checkpoint_format": envelope["format"],
        "configuration": reported_configuration,
        "codec_name": configuration["name"],
        "steps": int(envelope["training_state"]["steps"]),
        "images_seen": int(envelope["training_state"]["images_seen"]),
        "training_seconds": float(
            envelope["training_state"]["training_seconds"]
        ),
        "training_state": envelope["training_state"],
        "critical_batch_state": envelope["critical_batch_state"],
        "sample_keys": list(sample_keys),
        "evaluation_throughput": {
            "packed_documents": references.document_count,
            "model_seconds": model_seconds,
            "model_documents_per_second": (
                None
                if model_seconds is None
                else references.document_count / model_seconds
            ),
            "device_evaluation_seconds": device_evaluation_seconds,
        },
        "evaluation_shape": (
            device_report.report["display_shapes"][0]
            if all(
                shape == device_report.report["display_shapes"][0]
                for shape in device_report.report["display_shapes"]
            )
            else None
        ),
        "evaluation_shapes": device_report.report["display_shapes"],
        "counted_scalar_metric_space": counted_scalar_metrics,
        "literal_metadata_transport": metadata_transport,
        "projection_execution": projection_execution_report(
            model_values,
            model.config.patch_dimensions,
            lane_rows_by_projection,
        ),
        "continuous_rates": [
            {
                "complete_scales": rate,
                "content_positions_by_document": [
                    sum(
                        positions_per_scale_by_document[scale][document]
                        for scale in range(rate)
                    )
                    for document in range(references.document_count)
                ],
                "continuous_values_by_document": [
                    sum(
                        positions_per_scale_by_document[scale][document]
                        for scale in range(rate)
                    )
                    * int(model_values["latent_dim"])
                    for document in range(references.document_count)
                ],
            }
            for rate in rates
        ],
        "image_statistics_by_complete_content_scales": {
            str(rate): device_report.report["statistics_by_rate"][index]
            for index, rate in enumerate(rates)
        },
        "image_statistic_nulls": device_report.report[
            "image_statistic_nulls"
        ],
        "strict_image_evaluation": {
            "measurement_relation": device_report.report[
                "measurement_relation"
            ],
            "control_relations": device_report.report["control_relations"],
            "evidence": device_report.evidence,
            "metric_backend": "cuda_device_relation",
        },
        "documents": [
            {
                "view": view,
                "sample_key": sample_keys[view],
                "shape": device_report.report["display_shapes"][view],
                "coefficient_blocks": references.layouts[view].brick_count,
                "literal_metadata_tokens": metadata_transport[
                    "token_counts_by_document"
                ][view],
                "minimum_literal_metadata_bytes": metadata_transport[
                    "minimum_packed_bytes_by_document"
                ][view],
                "content_positions_per_scale": [
                    values[view] for values in positions_per_scale_by_document
                ],
            }
            for view in range(references.document_count)
        ],
        "decoder_boundary": [
            "literal_metadata_token_ids",
            "literal_metadata_document_offsets",
            "continuous_scale_major_morton_latents",
            "content_document_offsets",
        ],
        "bitrate_qualification": (
            "Literal metadata token counts and minimum fixed-width packed "
            "bytes are exact. Continuous content positions and scalar counts "
            "are reported without a discrete content payload-byte claim."
        ),
    }
    report_path = output_directory / "eval.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report_path


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device_name: str,
    evaluation_profile: str | None = None,
    evaluation_overrides: Mapping[str, object] | None = None,
    output_suffix: str | None = None,
    last_complete_scales: int | None = None,
) -> Path:
    """Load and evaluate one dense continuous SIT checkpoint."""

    path = Path(checkpoint_path).expanduser().resolve()
    envelope = torch.load(path, map_location="cpu", weights_only=False)
    return evaluate_checkpoint_envelope(
        path,
        envelope,
        device_name=device_name,
        evaluation_profile=evaluation_profile,
        evaluation_overrides=evaluation_overrides,
        output_suffix=output_suffix,
        last_complete_scales=last_complete_scales,
    )


__all__ = ["evaluate_checkpoint", "evaluate_checkpoint_envelope"]
