"""Strict held-out evaluation for continuous Morton-causal SIT checkpoints."""

from collections.abc import Mapping
import json
from pathlib import Path
import time

import torch

from codec.coefficient_evaluation import coefficient_reconstruction_report
from codec.projection_execution_report import projection_execution_report
from codec.sit_continuous_experiment import (
    CHECKPOINT_FORMAT,
    DTYPES,
    build_codec,
    literal_metadata_transport,
    prefix_reconstructions,
    reconstruct_task_with_auxiliary,
    target_coefficients,
)
from codec.terminal_codec_evaluation import evaluate_terminal_reconstructions
from src.data import (
    open_spectral_autoencoding_data_module,
    pack_documents,
    reconstruct_spectral_patches,
)
from src.data.export import export_array
from src.dnn.modules import StochasticSITEncoderForward


ROOT = Path(__file__).resolve().parents[1]
REPORT_FORMAT = "sit_continuous_strict_evaluation_v2_literal_metadata"


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device_name: str,
    evaluation_profile: str | None = None,
    evaluation_overrides: Mapping[str, object] | None = None,
    output_suffix: str | None = None,
    last_complete_scales: int | None = None,
) -> Path:
    """Render all complete scale prefixes from one continuous checkpoint."""

    path = Path(checkpoint_path).expanduser().resolve()
    envelope = torch.load(path, map_location="cpu", weights_only=False)
    if envelope["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint {path}")
    configuration = envelope["configuration"]
    evaluation = dict(configuration["evaluation"])
    if evaluation_profile is not None:
        evaluation.update(
            dict(evaluation["profiles"][evaluation_profile])
        )
    if evaluation_overrides is not None:
        evaluation.update(evaluation_overrides)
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
        model_configuration=model_values,
        data_configuration=data_configuration,
        device=device,
        model_dtype=dtype,
    )
    prepared = data_module.prepare(sample_keys)
    references = target_coefficients(prepared)
    model = build_codec(
        model_values,
        tuple(int(value) for value in envelope["patch_dimensions"]),
        device=device,
        dtype=dtype,
    )
    model.load_state_dict(envelope["model_state"], strict=True)
    model.prepare_compiled_execution_(
        maximum_documents=references.document_count,
    ).eval()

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
        evaluation.get("record_model_timing", False)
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
        reconstruction_started = time.perf_counter()
        complete = reconstruct_spectral_patches(
            output.decoding.scale_values,
            decoder_geometry,
        )
        prefixes = prefix_reconstructions(
            output.decoding.scale_values,
            decoder_geometry,
            complete,
        )
    targets = []
    reconstruction_arrays = {rate: [] for rate in rates}
    reconstruction_documents = {rate: [] for rate in rates}
    target_documents = []
    for view in range(references.document_count):
        document = references.document(view)
        target_documents.append(document)
        targets.append(export_array(document.bricks, document.layout))
        for rate, reconstruction in zip(all_rates, prefixes):
            if rate not in reconstruction_arrays:
                continue
            reconstructed = reconstruction.document(view)
            reconstruction_documents[rate].append(reconstructed)
            reconstruction_arrays[rate].append(
                export_array(
                    reconstructed.bricks,
                    reconstructed.layout,
                )
            )
    model_seconds = (
        None
        if model_finished is None
        else model_started.elapsed_time(model_finished) / 1000.0
    )
    reconstruction_seconds = time.perf_counter() - reconstruction_started

    output_name = (
        path.stem
        if output_suffix is None
        else f"{path.stem}_{output_suffix}"
    )
    output_directory = (
        ROOT / str(evaluation["output_directory"]) / output_name
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    terminal_started = time.perf_counter()
    terminal = evaluate_terminal_reconstructions(
        targets=tuple(targets),
        reconstructions_by_rate={
            rate: tuple(reconstruction_arrays[rate]) for rate in rates
        },
        sample_keys=sample_keys,
        evaluation_configuration=evaluation,
        output=output_directory,
        checkpoint_name=path.name,
        checkpoint_step=int(envelope["training_state"]["steps"]),
        rate_unit="complete_content_scales",
    )
    terminal_seconds = time.perf_counter() - terminal_started
    packed_targets = pack_documents(tuple(target_documents))
    metadata_transport = literal_metadata_transport(
        model,
        output.encoding.metadata_document_offsets,
    )
    positions_per_scale_by_document = tuple(
        tuple(int(value) for value in offsets.diff().detach().cpu().tolist())
        for offsets in decoder_geometry.scale_document_offsets
    )
    rows_per_scale = tuple(
        sum(values) for values in positions_per_scale_by_document
    )
    reported_configuration = dict(configuration)
    reported_configuration["evaluation"] = evaluation
    stochastic_routing = (
        None
        if not isinstance(encoded, StochasticSITEncoderForward)
        else {
            "coefficient_expected_retention": (
                None
                if encoded.routing.coefficient_support is None
                else float(
                    encoded.routing.coefficient_support
                    .expected_child_retention
                )
            ),
            "coefficient_hard_retention": (
                None
                if encoded.routing.coefficient_support is None
                else float(
                    encoded.routing.coefficient_support
                    .sampled_child_retention
                )
            ),
            "latent_expected_retention": (
                None
                if encoded.routing.latent_emission is None
                else float(
                    encoded.routing.latent_emission.expected_retention
                )
            ),
            "latent_hard_retention": (
                None
                if encoded.routing.latent_emission is None
                else float(
                    encoded.routing.latent_emission.sampled_retention
                )
            ),
            "geometry_is_physically_compacted": False,
        }
    )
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
            "prefix_reconstruction_and_export_seconds": (
                reconstruction_seconds
            ),
            "terminal_metric_seconds": terminal_seconds,
        },
        "evaluation_shape": terminal["evaluation_shape"],
        "evaluation_shapes": terminal["native_shapes"],
        "literal_metadata_transport": metadata_transport,
        "projection_execution": projection_execution_report(
            model_values,
            tuple(int(value) for value in envelope["patch_dimensions"]),
            rows_per_scale,
        ),
        "stochastic_routing": stochastic_routing,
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
        "coefficient_reconstruction_by_complete_content_scales": {
            str(rate): coefficient_reconstruction_report(
                pack_documents(tuple(reconstruction_documents[rate])),
                packed_targets,
            )
            for rate in rates
        },
        "image_statistics_by_complete_content_scales": terminal[
            "statistics_by_rate"
        ],
        "color_histogram_conditioning_controls_by_complete_content_scales": terminal[
            "histogram_conditioning_controls_by_rate"
        ],
        "image_statistic_nulls": terminal["image_statistic_nulls"],
        "covariance_reference": terminal["covariance_reference"],
        "strict_image_evaluation": terminal["strict_image_evaluation"],
        "documents": [
            {
                "view": view,
                "sample_key": sample_keys[view],
                "shape": terminal["native_shapes"][view],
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


__all__ = ["evaluate_checkpoint"]
