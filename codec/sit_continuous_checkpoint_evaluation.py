"""Strict held-out evaluation for continuous Morton-causal SIT checkpoints."""

from collections.abc import Mapping
import json
from itertools import accumulate
from pathlib import Path
import time

import torch

from codec.coefficient_evaluation import coefficient_reconstruction_report
from codec.sit_continuous_experiment import (
    CHECKPOINT_FORMAT,
    DTYPES,
    build_codec,
    prefix_reconstructions,
)
from codec.sit_continuous_configuration import scale_token_counts
from codec.terminal_codec_evaluation import evaluate_terminal_reconstructions
from src.data import (
    open_source,
    pack_documents,
    prepare_batch,
    prepare_spectral_autoencoding,
    reconstruct_spectral_patches,
    serialization_from_data_configuration,
)
from src.data.export import export_array


ROOT = Path(__file__).resolve().parents[1]
REPORT_FORMAT = "sit_continuous_strict_evaluation_v1"


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device_name: str,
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
    if evaluation_overrides is not None:
        evaluation.update(evaluation_overrides)
    model_values = configuration["model"]
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    data = configuration["data"]
    source = open_source(
        str(data["source"]),
        config=data["config"],
        device=device,
    )
    sample_keys = tuple(int(value) for value in evaluation["sample_keys"])
    dtype = DTYPES[str(model_values["dtype"])]
    task = prepare_spectral_autoencoding(
        prepare_batch(source, sample_keys),
        serialization=serialization_from_data_configuration(data),
        tokens_per_scale=scale_token_counts(model_values),
        cells_per_patch=(
            None
            if "cells_per_patch" not in model_values
            else tuple(
                int(value) for value in model_values["cells_per_patch"]
            )
        ),
        model_dtype=dtype,
    )
    references = task.target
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

    scale_count = int(model_values["scale_count"])
    tokens_per_scale = scale_token_counts(model_values)
    all_rates = tuple(accumulate(tokens_per_scale))
    rates = (
        all_rates
        if last_complete_scales is None
        else all_rates[-int(last_complete_scales):]
    )
    evaluation["evaluated_complete_scales"] = [
        all_rates.index(rate) + 1 for rate in rates
    ]
    model_started = torch.cuda.Event(enable_timing=True)
    model_finished = torch.cuda.Event(enable_timing=True)
    with torch.inference_mode():
        model_started.record()
        output = model(task.model_input)
        model_finished.record()
        model_finished.synchronize()
        model_seconds = model_started.elapsed_time(model_finished) / 1000.0
        reconstruction_started = time.perf_counter()
        complete = reconstruct_spectral_patches(
            output.decoding.scale_values,
            output.decoding.framing,
        )
        prefixes = prefix_reconstructions(
            output.decoding.scale_values,
            output.decoding.framing,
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
        rate_unit="continuous_latent_positions",
    )
    terminal_seconds = time.perf_counter() - terminal_started
    packed_targets = pack_documents(tuple(target_documents))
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
                references.document_count / model_seconds
            ),
            "prefix_reconstruction_and_export_seconds": (
                reconstruction_seconds
            ),
            "terminal_metric_seconds": terminal_seconds,
        },
        "evaluation_shape": terminal["evaluation_shape"],
        "evaluation_shapes": terminal["native_shapes"],
        "continuous_rates": [
            {
                "complete_scales": all_rates.index(rate) + 1,
                "continuous_latent_positions": rate,
                "continuous_values_per_document": (
                    rate * int(model_values["latent_dim"])
                ),
            }
            for rate in rates
        ],
        "coefficient_reconstruction_by_continuous_latent_positions": {
            str(rate): coefficient_reconstruction_report(
                pack_documents(tuple(reconstruction_documents[rate])),
                packed_targets,
            )
            for rate in rates
        },
        "image_statistics_by_continuous_latent_positions": terminal[
            "statistics_by_rate"
        ],
        "color_histogram_conditioning_controls_by_continuous_latent_positions": terminal[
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
            }
            for view in range(references.document_count)
        ],
        "decoder_boundary": [
            "continuous_scale_major_morton_latents",
            "packed_document_offsets",
            "coefficient_layouts",
        ],
        "bitrate_qualification": (
            "Continuous ablation: positions and scalar count are reported; "
            "no discrete payload-byte claim is made."
        ),
    }
    report_path = output_directory / "eval.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report_path


__all__ = ["evaluate_checkpoint"]
