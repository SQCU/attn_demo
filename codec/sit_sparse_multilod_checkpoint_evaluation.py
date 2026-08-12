"""Strict held-out evaluation for counted sparse multi-LOD SIT checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import statistics
from pathlib import Path
import time
from typing import cast

import torch

from codec.sit_continuous_experiment import (
    DTYPES,
    build_codec,
    literal_metadata_transport,
)
from codec.sit_evaluation_configuration import (
    resolve_evaluation_configuration,
)
from codec.sparse_coefficient_evaluation import (
    sparse_coefficient_reconstruction_report,
)
from codec.terminal_codec_evaluation import evaluate_terminal_reconstructions
from codec.text_ocr_metrics import (
    ocr,
    sequence_recovery,
    terminal_image,
    word_support,
)
from src.data import (
    LinearSchedule,
    SparsityOperands,
    allocate_sparse_coefficient_token_workspace,
    open_sparse_multilod_autoencoding_data_module,
)
from src.data.sparse_export import export_sparse_haar_prefix_arrays
from src.dnn.modules import SparseMultiLODContinuousSpectralImageTokenizer


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_FORMAT = "sit_sparse_multilod_training_v6_single_nfe"
REPORT_FORMAT = "sit_sparse_multilod_strict_evaluation_v1"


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


def _perplexity(nll: torch.Tensor, count: torch.Tensor) -> float:
    return float((nll / count.clamp_min(1)).exp().detach().cpu())


def _row_counts(offsets: torch.Tensor) -> list[list[int]]:
    return offsets.diff(dim=1).transpose(0, 1).detach().cpu().tolist()


def _terminal_ocr_report(
    targets,
    reconstructions,
    configuration: Mapping[str, object] | None,
) -> dict[str, object] | None:
    """Measure OCR recovery on the exact terminal arrays used by image eval."""

    if configuration is None:
        return None
    executable = str(configuration["executable"])
    page_segmentation_mode = int(configuration["page_segmentation_mode"])
    timeout_seconds = float(configuration["timeout_seconds"])
    documents = []
    for target, reconstruction in zip(targets, reconstructions, strict=True):
        target_text = ocr(
            terminal_image(target),
            executable=executable,
            page_segmentation_mode=page_segmentation_mode,
            timeout_seconds=timeout_seconds,
        )
        reconstruction_text = ocr(
            terminal_image(reconstruction),
            executable=executable,
            page_segmentation_mode=page_segmentation_mode,
            timeout_seconds=timeout_seconds,
        )
        documents.append({
            "target_text": target_text,
            "reconstruction_text": reconstruction_text,
            "character_recovery": sequence_recovery(
                target_text,
                reconstruction_text,
            ),
            "word_support": word_support(
                target_text,
                reconstruction_text,
            ),
        })
    character_recovery = sum(
        float(document["character_recovery"])
        for document in documents
    ) / max(len(documents), 1)
    mean_word_support = sum(
        float(document["word_support"])
        for document in documents
    ) / max(len(documents), 1)
    return {
        "character_recovery": character_recovery,
        "character_error": 1.0 - character_recovery,
        "word_support": mean_word_support,
        "documents": documents,
    }


def _execute_public_codec(
    model: SparseMultiLODContinuousSpectralImageTokenizer,
    prepared,
    *,
    row_capacity: int,
    document_count: int,
    scale_count: int,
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
    }
    try:
        use_a, use_b = modes[route_mode]
    except KeyError as error:
        raise ValueError(f"unknown evaluation route mode {route_mode!r}") from error
    a_selections = torch.full(
        (document_count,), use_a, dtype=torch.bool, device=reference.device
    )
    b_selections = torch.full(
        (document_count,), use_b, dtype=torch.bool, device=reference.device
    )
    if sampling_temperature <= 0.0:
        raise ValueError("evaluation RVQ sampling temperature must be positive")
    rvq_temperatures = torch.full(
        (document_count,),
        sampling_temperature,
        dtype=torch.float32,
        device=reference.device,
    )
    rvq_stage_counts = torch.full(
        (document_count,),
        model.config.epsilon_ztc_field.rvq_stage_count,
        dtype=torch.int32,
        device=reference.device,
    )
    workspace = model.allocate_execution_workspace(
        reference,
        row_capacity=row_capacity,
        document_capacity=document_count,
        scale_capacity=scale_count,
    )
    sparsity_operands = SparsityOperands(
        a_selections,
        b_selections,
        rvq_temperatures,
        rvq_temperatures,
        rvq_stage_counts,
        rvq_stage_counts,
        torch.tensor(
            (rng_counter, rng_seed ^ 0x243F6A88),
            dtype=torch.int64,
            device=reference.device,
        ),
        torch.tensor(
            (rng_counter, rng_seed ^ 0x13198A2E),
            dtype=torch.int64,
            device=reference.device,
        ),
    )
    forward = model(
        prepared,
        workspace=workspace,
        sparsity_operands=sparsity_operands,
    )
    status = int(
        torch.bitwise_or(forward.a_route.status, forward.b_route.status)
        .detach()
        .cpu()
    )
    if status != 0:
        required = int(
            torch.maximum(
                forward.a_route.required_row_capacity,
                forward.b_route.required_row_capacity,
            )
            .detach()
            .cpu()
        )
        raise RuntimeError(
            "configured sparse evaluation workspace is too small: "
            f"capacity={row_capacity}, required={required}"
        )
    if not use_b:
        return forward, forward.decoding

    decode_workspace = model.allocate_execution_workspace(
        reference,
        row_capacity=row_capacity,
        document_capacity=document_count,
        scale_capacity=scale_count,
    )
    public = model.decode(
        forward.sparsity_operand,
        forward.encoding,
        workspace=decode_workspace,
    )
    status = int(public.status.detach().cpu())
    if status != 0:
        required = int(public.required_row_capacity.detach().cpu())
        raise RuntimeError(
            "configured public decode workspace is too small: "
            f"capacity={row_capacity}, required={required}"
        )
    return forward, public.decoding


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

    configuration = cast(Mapping[str, object], envelope["configuration"])
    evaluation = resolve_evaluation_configuration(
        cast(Mapping[str, object], configuration["evaluation"]),
        profile=evaluation_profile,
        overrides=evaluation_overrides,
    )
    model_values = cast(Mapping[str, object], configuration["model"])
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
            SparseMultiLODContinuousSpectralImageTokenizer,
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
        data_module = open_sparse_multilod_autoencoding_data_module(
            model_configuration=model_values,
            data_configuration=data_configuration,
            device=device,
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
        staged = data_module.acquire_coefficient_program(len(sample_keys))
        staged.sample_ids.copy_(torch.tensor(sample_keys, dtype=torch.int64))
        data_module.stage_coefficient_program(staged, maximum_scale_count)
        references = data_module.retire_coefficient_program(staged)
        document_count = references.document_scale_counts.shape[0]
        row_count = int(
            cast(Mapping[str, object], configuration["training"])[
                "sparse_workspace_row_capacity"
            ]
        )
        scale_count = references.scale_count
        metadata_width = int(
            cast(Mapping[str, object], model_values["metadata_rvq"])[
                "descriptor_width"
            ]
        )
        token_workspace = allocate_sparse_coefficient_token_workspace(
            references.values,
            row_capacity=row_count,
            document_capacity=document_count,
            scale_capacity=scale_count,
            metadata_descriptor_width=metadata_width,
        )
        prepared = data_module.prepare_ground_truth_batch(
            references,
            token_workspace,
        )
        model = cast(
            SparseMultiLODContinuousSpectralImageTokenizer,
            build_codec(model_values, (48, 144), device=device, dtype=dtype),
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
    started = torch.cuda.Event(enable_timing=True)
    finished = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        started.record()
        forward, decoding = _execute_public_codec(
            model,
            prepared,
            row_capacity=max(
                row_count,
                int(
                    cast(Mapping[str, object], configuration["training"])[
                        "sparse_workspace_row_capacity"
                    ]
                ),
            ),
            document_count=document_count,
            scale_count=scale_count,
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

    export_started = time.perf_counter()
    maximum_edge = int(evaluation["terminal_maximum_edge"])
    targets = export_sparse_haar_prefix_arrays(
        references.values,
        references.document_ids,
        references.scale_ids,
        references.ordinals,
        references.logical_row_count,
        references.coefficient_layout_geometry,
        complete_scale_counts=(scale_count,),
        maximum_edge=maximum_edge,
    )[scale_count]
    reconstructions = export_sparse_haar_prefix_arrays(
        decoding.values,
        decoding.document_ids,
        decoding.scale_ids,
        decoding.ordinals,
        decoding.logical_row_count,
        references.coefficient_layout_geometry,
        complete_scale_counts=rates,
        maximum_edge=maximum_edge,
    )
    export_seconds = time.perf_counter() - export_started

    output_name = (
        path.stem if output_suffix is None else f"{path.stem}_{output_suffix}"
    )
    output_directory = ROOT / str(evaluation["output_directory"]) / output_name
    output_directory.mkdir(parents=True, exist_ok=True)
    terminal_started = time.perf_counter()
    training_state = cast(Mapping[str, object], envelope["training_state"])
    terminal = evaluate_terminal_reconstructions(
        targets=targets,
        reconstructions_by_rate=reconstructions,
        sample_keys=sample_keys,
        evaluation_configuration=evaluation,
        output=output_directory,
        checkpoint_name=path.name,
        checkpoint_step=int(training_state["steps"]),
        rate_unit="complete_content_scales",
    )
    terminal_seconds = time.perf_counter() - terminal_started
    terminal_ocr = _terminal_ocr_report(
        targets,
        reconstructions[max(rates)],
        cast(Mapping[str, object] | None, evaluation.get("ocr")),
    )

    metadata_transport = literal_metadata_transport(
        model,
        forward.encoding.metadata_document_offsets,
    )
    route_counts = (
        forward.sparsity_operand.token_document_offsets.diff()
        .detach()
        .cpu()
        .tolist()
    )
    target_counts = _row_counts(references.scale_document_offsets)
    decoded_counts = _row_counts(decoding.scale_document_offsets)
    target_total = int(references.logical_row_count.detach().cpu())
    decoded_total = int(decoding.logical_row_count.detach().cpu())
    coefficient_reports = {
        str(rate): sparse_coefficient_reconstruction_report(
            prediction_values=decoding.values,
            prediction_document_ids=decoding.document_ids,
            prediction_scale_ids=decoding.scale_ids,
            prediction_ordinals=decoding.ordinals,
            logical_prediction_rows=decoding.logical_row_count,
            target_values=references.values,
            target_document_ids=references.document_ids,
            target_scale_ids=references.scale_ids,
            target_ordinals=references.ordinals,
            target_valid_counts=references.valid_counts,
            logical_target_rows=references.logical_row_count,
            coefficient_layout_geometry=(
                references.coefficient_layout_geometry
            ),
            complete_scale_count=rate,
        )
        for rate in rates
    }
    native_geometry = (
        references.coefficient_layout_geometry.detach().cpu().tolist()
    )
    reported_configuration = dict(configuration)
    reported_configuration["evaluation"] = evaluation
    report = {
        "format": REPORT_FORMAT,
        "checkpoint": str(path),
        "checkpoint_format": envelope["format"],
        "configuration": reported_configuration,
        "codec_name": configuration["name"],
        "route_mode": route_mode,
        "route_draw": rng_counter,
        "steps": int(training_state["steps"]),
        "images_seen": int(training_state["images_seen"]),
        "training_seconds": float(training_state["training_seconds"]),
        "training_state": training_state,
        "sample_keys": list(sample_keys),
        "evaluation_throughput": {
            "packed_documents": document_count,
            "model_seconds": model_seconds,
            "model_documents_per_second": document_count / model_seconds,
            "sparse_terminal_export_seconds": export_seconds,
            "terminal_metric_seconds": terminal_seconds,
        },
        "evaluation_shape": terminal["evaluation_shape"],
        "evaluation_shapes": terminal["native_shapes"],
        "source_native_shapes": [
            geometry[:2] for geometry in native_geometry
        ],
        "literal_metadata_transport": metadata_transport,
        "compact_route_transport": {
            "rvq_tokens_by_document": route_counts,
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
            "a_perplexity": _perplexity(
                forward.a_route.nll_sum,
                forward.a_route.supervised_count,
            ),
            "b_perplexity": _perplexity(
                forward.b_route.nll_sum,
                forward.b_route.supervised_count,
            ),
            "a_accuracy": float(
                (
                    forward.a_route.correct_count
                    / forward.a_route.supervised_count.clamp_min(1)
                )
                .detach()
                .cpu()
            ),
            "b_accuracy": float(
                (
                    forward.b_route.correct_count
                    / forward.b_route.supervised_count.clamp_min(1)
                )
                .detach()
                .cpu()
            ),
            "target_rows": target_total,
            "decoded_rows": decoded_total,
            "decoded_to_target_row_ratio": decoded_total / max(target_total, 1),
            "target_rows_by_document_and_scale": target_counts,
            "decoded_rows_by_document_and_scale": decoded_counts,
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
        data_module.release_coefficient_program(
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
        else tuple(
            str(value)
            for value in evaluation.get("route_modes", ("ground_truth",))
        )
    )
    reports = []
    shared_runtime: dict[str, object] = {}
    sampled_draws = int(evaluation.get("sampled_route_draws", 1))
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
            data_module.release_coefficient_program(
                shared_runtime["staged"],
                torch.cuda.current_stream(
                    cast(torch.device, shared_runtime["device"])
                ),
            )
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
            "a_perplexity",
            "b_perplexity",
            "a_accuracy",
            "b_accuracy",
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
    manifest.write_text(
        json.dumps(
            {
                "checkpoint": str(path),
                "route_modes": list(modes),
                "sampled_route_draws": sampled_draws,
                "reports": [str(report) for report in reports],
                "route_distribution": route_distribution,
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
