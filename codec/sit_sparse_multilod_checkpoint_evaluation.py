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

from codec.eval_figures import (
    write_route_comparison_strip,
    write_route_tree_diff_png,
)
from codec.sit_continuous_experiment import (
    DTYPES,
    build_codec,
    literal_metadata_transport,
)
from codec.sit_configuration_io import streaming_preembed_row_capacity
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
from src.data.sparse_document_viewer import export_sparse_haar_prefix_arrays
from src.dnn.modules import ContinuousSpectralImageTokenizer


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_FORMAT = "sit_sparse_multilod_training_v7_ground_truth_policy_gate"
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

    predicted_rows = int(decoding.logical_row_count.detach().cpu())
    target_rows = int(references.logical_row_count.detach().cpu())
    predicted_documents = decoding.document_ids[:predicted_rows].to(torch.int64)
    predicted_scales = decoding.scale_ids[:predicted_rows].to(torch.int64)
    predicted_ordinals = decoding.ordinals[:predicted_rows].to(torch.int64)
    target_documents = references.document_ids[:target_rows].to(torch.int64)
    target_scales = references.scale_ids[:target_rows].to(torch.int64)
    target_row_ordinals = references.ordinals[:target_rows].to(torch.int64)

    def _span(left: torch.Tensor, right: torch.Tensor) -> int:
        maxima = [
            int(tensor.max().detach().cpu())
            for tensor in (left, right)
            if tensor.numel()
        ]
        return max(maxima, default=0) + 1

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
        "matched_rows": int(matched_by_document.sum().detach().cpu()),
        "unmatched_predicted_rows": int(
            unmatched_predicted.sum().detach().cpu()
        ),
        "unmatched_target_rows": int(unmatched_target.sum().detach().cpu()),
        "matched_rows_by_document": (
            matched_by_document.detach().cpu().tolist()
        ),
        "unmatched_predicted_rows_by_document": (
            unmatched_predicted.detach().cpu().tolist()
        ),
        "unmatched_target_rows_by_document": (
            unmatched_target.detach().cpu().tolist()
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
    return deepest, measures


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
    model: ContinuousSpectralImageTokenizer,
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
        "public": (True, True),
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
        training = cast(
            Mapping[str, object], configuration["training"]
        )
        row_count = max(
            streaming_preembed_row_capacity(training, document_count),
            int(references.logical_row_count.detach().cpu()),
        )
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
            minimum_stream_scale=data_module.minimum_stream_scale,
        )
        prepared = data_module.prepare_ground_truth_batch(
            references,
            token_workspace,
        )
        model = cast(
            ContinuousSpectralImageTokenizer,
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
            row_capacity=row_count,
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
    sampled_log_relative_epsilon = (
        forward.encoding.log_relative_epsilon.detach()
        .flatten()
        .float()
        .cpu()
        .tolist()
    )
    join_coverage = _sparse_join_coverage(
        decoding,
        references,
        document_count,
    )
    diff_views = min(int(evaluation["evidence_views"]), document_count)
    route_tree_diff = []
    if diff_views > 0:
        decoded_documents_host = (
            decoding.document_ids[:decoded_total].detach().cpu().numpy()
        )
        decoded_scales_host = (
            decoding.scale_ids[:decoded_total].detach().cpu().numpy()
        )
        decoded_ordinals_host = (
            decoding.ordinals[:decoded_total].detach().cpu().numpy()
        )
        target_documents_host = (
            references.document_ids[:target_total].detach().cpu().numpy()
        )
        target_scales_host = (
            references.scale_ids[:target_total].detach().cpu().numpy()
        )
        target_ordinals_host = (
            references.ordinals[:target_total].detach().cpu().numpy()
        )
        for view in range(diff_views):
            decoded_view_rows = decoded_documents_host == view
            target_view_rows = target_documents_host == view
            decoded_by_scale = [
                decoded_ordinals_host[
                    decoded_view_rows & (decoded_scales_host == scale)
                ]
                for scale in range(scale_count)
            ]
            target_by_scale = [
                target_ordinals_host[
                    target_view_rows & (target_scales_host == scale)
                ]
                for scale in range(scale_count)
            ]
            native_height, native_width = (
                int(value) for value in native_geometry[view][:2]
            )
            realized_tokens = sum(decoded_counts[view])
            tokens_per_pixel = realized_tokens / max(
                native_height * native_width, 1
            )
            figure_name = f"route_tree_diff_view_{view}.png"
            scale_summaries = write_route_tree_diff_png(
                output_directory / figure_name,
                target=targets[view],
                geometry=native_geometry[view],
                decoded_ordinals_by_scale=decoded_by_scale,
                target_ordinals_by_scale=target_by_scale,
                header_lines=(
                    (
                        "route-tree diff: ablation=route_mode; reads "
                        "per-scale admitted-brick sets vs the ground-truth "
                        "tree (red=false-admit, blue=false-prune, "
                        "green=matched)"
                    ),
                    (
                        f"checkpoint={path.name} "
                        f"step={int(training_state['steps'])} "
                        f"view={view} sample={sample_keys[view]} "
                        f"route_mode={route_mode} draw={rng_counter} "
                        f"ln_rel_eps="
                        f"{sampled_log_relative_epsilon[view]:+.4f} "
                        f"tokens={realized_tokens} "
                        f"tokens_per_pixel={tokens_per_pixel:.6f}"
                    ),
                ),
            )
            route_tree_diff.append(
                {
                    "view": view,
                    "sample_key": sample_keys[view],
                    "figure": figure_name,
                    "route_mode": route_mode,
                    "route_draw": rng_counter,
                    "sampled_log_relative_epsilon": (
                        sampled_log_relative_epsilon[view]
                    ),
                    "realized_content_tokens": realized_tokens,
                    "tokens_per_pixel": tokens_per_pixel,
                    "scales": scale_summaries,
                }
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
        "sampled_log_relative_epsilon_by_document": (
            sampled_log_relative_epsilon
        ),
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
            "join_coverage": join_coverage,
        },
        "route_tree_diff": route_tree_diff,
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
    deepest_prefix = None
    for value in report_values:
        prefix, measures = _deepest_prefix_measures(value)
        deepest_prefix = (
            prefix if deepest_prefix is None else max(deepest_prefix, prefix)
        )
        measures_by_mode.setdefault(str(value["route_mode"]), []).append(
            measures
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
