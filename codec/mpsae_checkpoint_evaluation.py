"""Strict coefficient-native evaluation of trained MPSAE checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from de_fault_transformer.routed_interaction_schedule import (
    RoutedInteractionScheduleConfig,
    RoutedInteractionScheduler,
)

from codec.covariance_metrics import reconstruction_covariance
from codec.eval_figures import write_evidence_png
from codec.export_metrics import (
    resize_terminal_image,
    strict_export_statistics_ragged,
)
from codec.mpsae import Codec
from codec.mpsae_configuration import mpsae_config_from_mapping
from codec.sdf_svg_metrics import (
    analyze_prepared_image_geometry,
    prepare_target_geometry,
    write_contour_svg,
)
from src.data import (
    CoefficientBatch,
    frame_coefficient_content_tokens,
    open_source,
    pack_coefficient_morton_prefixes,
    pack_encoder_morton_prefixes,
    prepare_batch,
    prefix_token_schedule,
)
from src.data.export import export_array


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_FORMAT = "mpsae_training_v1"
REPORT_FORMAT = "mpsae_strict_evaluation_v1"
DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_checkpoint_envelope(path: str | Path) -> dict[str, Any]:
    """Load the complete trusted trainer envelope on CPU."""

    checkpoint = torch.load(
        Path(path).expanduser().resolve(),
        map_location="cpu",
        weights_only=False,
    )
    if checkpoint["format"] != CHECKPOINT_FORMAT:
        raise ValueError(
            f"expected checkpoint format {CHECKPOINT_FORMAT!r}, "
            f"received {checkpoint['format']!r}"
        )
    return checkpoint


def _repository_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _codec_configuration(
    training_configuration: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    return (
        dict(training_configuration["codec"]),
        "embedded:configuration.codec",
    )


def strict_load_codec(
    envelope: Mapping[str, Any],
    *,
    coefficient_dim: int,
    device: torch.device,
) -> tuple[Codec, dict[str, Any], str]:
    """Reconstruct the configured codec and strictly load every model tensor."""

    training_configuration = envelope["configuration"]
    codec_configuration, configuration_source = _codec_configuration(
        training_configuration
    )
    model_configuration = codec_configuration["model"]
    dtype = DTYPES[str(model_configuration["dtype"])]
    torch.manual_seed(int(model_configuration["seed"]))
    codec = Codec(
        mpsae_config_from_mapping(
            model_configuration,
            coefficient_dim,
        ),
        device=device,
        dtype=dtype,
    )
    codec.load_state_dict(envelope["model_state"], strict=True)
    codec.prepare_compiled_execution_()
    return codec.eval(), codec_configuration, configuration_source


def _exact_marginal_w1(
    reconstruction: np.ndarray,
    target: np.ndarray,
) -> float:
    reconstruction_values = np.sort(
        reconstruction.reshape(reconstruction.shape[0], -1),
        axis=-1,
    )
    target_values = np.sort(
        target.reshape(target.shape[0], -1),
        axis=-1,
    )
    return float(np.abs(reconstruction_values - target_values).mean())


def _rounded(value: float, digits: int) -> float:
    return round(float(value), digits)


def _token_statistics(
    token_ids: torch.Tensor,
    *,
    vocabulary_size: int,
    bits_per_token: float,
    top_k: int,
    rounding_digits: int,
) -> dict[str, int | float | None]:
    values = token_ids.detach().cpu().numpy().reshape(-1)
    _, counts = np.unique(values, return_counts=True)
    probabilities = counts.astype(np.float64) / counts.sum()
    entropy = float(
        -(probabilities * np.log2(probabilities)).sum()
    )
    top_mass = float(
        np.sort(probabilities)[-top_k:].sum()
    )
    return {
        "tokens": int(values.size),
        "types": int(counts.size),
        "vocabulary_size": int(vocabulary_size),
        "unigram_bits": _rounded(entropy, rounding_digits),
        "entropy_bits": _rounded(entropy, rounding_digits),
        "log2_vocab": _rounded(bits_per_token, rounding_digits),
        "bytes_per_token": _rounded(
            bits_per_token / 8.0,
            rounding_digits,
        ),
        "top_k": int(top_k),
        "top_k_mass": _rounded(top_mass, rounding_digits),
        "top10_mass": _rounded(top_mass, rounding_digits),
    }


def _evaluation_output(
    evaluation_configuration: Mapping[str, Any],
    checkpoint_path: Path,
) -> Path:
    root = _repository_path(evaluation_configuration["output_directory"])
    output = root / checkpoint_path.stem
    output.mkdir(parents=True, exist_ok=True)
    return output


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device_name: str,
) -> Path:
    """Evaluate one trained checkpoint from IDs through native-shape exports."""

    path = Path(checkpoint_path).expanduser().resolve()
    envelope = load_checkpoint_envelope(path)
    training_configuration = envelope["configuration"]
    codec_configuration, _ = _codec_configuration(training_configuration)
    evaluation_configuration = training_configuration["evaluation"]
    data_configuration = codec_configuration["data"]
    model_configuration = codec_configuration["model"]
    sample_keys = tuple(evaluation_configuration["sample_keys"])
    rounding_digits = int(evaluation_configuration["rounding_digits"])
    device = torch.device(device_name)
    source = open_source(
        str(data_configuration["source"]),
        config=data_configuration["config"],
        device=device,
    )
    references = prepare_batch(source, sample_keys)
    codec, codec_configuration, configuration_source = strict_load_codec(
        envelope,
        coefficient_dim=references.layouts[0].brick_width,
        device=device,
    )
    bits_per_token = float(codec.intercode.bits_per_token)
    token_budgets = tuple(
        int(value)
        for value in evaluation_configuration[
            "literal_token_budgets"
        ]
    ) + tuple(
        math.ceil(float(payload_bytes) * 8.0 / bits_per_token)
        for payload_bytes in evaluation_configuration[
            "reference_payload_bytes"
        ].values()
    )

    reconstruction_targets = pack_coefficient_morton_prefixes(
        references,
        codec.config.encoder_context_maximum_blocks,
        codec.config.encoder_context_fraction,
    )
    model_targets = CoefficientBatch(
        bricks=reconstruction_targets.bricks.to(
            dtype=DTYPES[str(model_configuration["dtype"])]
        ),
        geometry=reconstruction_targets.geometry,
        source_parameters=reconstruction_targets.source_parameters,
    )
    targets = tuple(
        export_array(
            reconstruction_targets.document(view).bricks,
            references.layouts[view],
        )
        for view in range(references.document_count)
    )
    reconstructions_by_budget: dict[int, tuple[np.ndarray, ...]] = {}
    token_ids_by_budget: dict[int, torch.Tensor] = {}
    frozen_vq_factors = codec.prepare_frozen_serving_factors()
    training_state = envelope["training_state"]
    relaxation = training_configuration["training"][
        "routed_interaction_relaxation"
    ]
    interaction_scheduler = RoutedInteractionScheduler(
        RoutedInteractionScheduleConfig(
            initial_fraction=float(relaxation["initial_fraction"]),
            final_fraction=float(relaxation["final_fraction"]),
            anneal_examples=int(relaxation["anneal_examples"]),
            jitter_fraction=float(relaxation["jitter_fraction"]),
            seed=int(relaxation["seed"]),
        )
    )
    routed_interaction_fraction = torch.tensor(
        interaction_scheduler.annealed_fraction(
            examples_seen=int(training_state["images_seen"])
        ),
        dtype=torch.float32,
        device=device,
    )

    def encode_program(
        coefficient_documents,
        token_schedule,
        orthogonal_basis,
        factor_levels,
        interaction_fraction,
    ):
        return codec.encode_stream_ids_with_frozen_factors(
            coefficient_documents,
            token_schedule,
            (orthogonal_basis, factor_levels),
            interaction_fraction,
        )

    def decode_program(
        ids,
        offsets,
        header_ids,
        coefficient_geometry,
        pair_count,
        orthogonal_basis,
        factor_levels,
        interaction_fraction,
    ):
        return (
            codec
            .decode_coefficients_from_validated_ids_with_frozen_factors(
                ids,
                offsets,
                header_ids,
                coefficient_geometry,
                (orthogonal_basis, factor_levels),
                sparse_pair_count=pair_count,
                routed_interaction_fraction=interaction_fraction,
            )
        )

    with torch.inference_mode():
        for budget in token_budgets:
            budget_reconstructions = []
            budget_token_ids = []
            for view in range(references.document_count):
                model_document = model_targets.slice(view, view + 1)
                encoder_stream = pack_encoder_morton_prefixes(
                    model_document,
                    codec.config.encoder_context_maximum_blocks,
                )
                schedule = prefix_token_schedule(
                    encoder_stream,
                    (budget,),
                )
                token_ids, token_offsets = encode_program(
                    encoder_stream,
                    schedule,
                    *frozen_vq_factors,
                    routed_interaction_fraction,
                )
                framed = frame_coefficient_content_tokens(
                    codec.frame_header_codec,
                    token_ids,
                    token_offsets,
                    model_document.geometry,
                )
                prepared_decode = codec.prepare_framed_decode(
                    framed.token_ids,
                    framed.document_offsets,
                )
                validated_token_ids = codec.validate_token_ids(
                    prepared_decode.content_token_ids
                )
                reconstruction_bricks = decode_program(
                    validated_token_ids,
                    token_offsets,
                    prepared_decode.header_token_ids,
                    prepared_decode.geometry,
                    prepared_decode.sparse_pair_count,
                    *frozen_vq_factors,
                    routed_interaction_fraction,
                )
                decoding = prepared_decode.geometry.materialize(
                    reconstruction_bricks
                )
                budget_reconstructions.append(
                    export_array(
                        decoding.document(0).bricks,
                        references.layouts[view],
                    )
                )
                budget_token_ids.append(token_ids.detach().cpu())
            reconstructions_by_budget[budget] = tuple(
                budget_reconstructions
            )
            token_ids_by_budget[budget] = torch.cat(
                tuple(budget_token_ids)
            )

    reconstruction_rates = tuple(
        reconstructions_by_budget[budget] for budget in token_budgets
    )
    strict = strict_export_statistics_ragged(
        targets,
        reconstruction_rates,
        histogram_bins=int(evaluation_configuration["histogram_bins"]),
        geometry_views=int(evaluation_configuration["geometry_views"]),
        geometry_side=int(evaluation_configuration["geometry_side"]),
        geometry_workers=int(evaluation_configuration["geometry_workers"]),
        geometry_directions=int(
            evaluation_configuration["geometry_directions"]
        ),
        geometry_level_fractions=tuple(
            float(value)
            for value in evaluation_configuration[
                "geometry_level_fractions"
            ]
        ),
        geometry_eps=float(evaluation_configuration["geometry_epsilon"]),
        covariance_views=int(
            evaluation_configuration["covariance_views"]
        ),
        covariance_lag_radius=int(
            evaluation_configuration["covariance_lag_radius"]
        ),
        eps=float(evaluation_configuration["image_metric_epsilon"]),
        rounding_digits=rounding_digits,
    )

    output = _evaluation_output(evaluation_configuration, path)
    checkpoint_step = int(training_state["steps"])
    evidence = []
    evidence_views = min(
        int(evaluation_configuration["evidence_views"]),
        references.document_count,
    )
    level_fractions = tuple(
        float(value)
        for value in evaluation_configuration["geometry_level_fractions"]
    )
    directions = int(evaluation_configuration["geometry_directions"])
    geometry_epsilon = float(
        evaluation_configuration["geometry_epsilon"]
    )
    evidence_side = int(evaluation_configuration["evidence_side"])
    geometry_side = int(evaluation_configuration["geometry_side"])
    prepared_evidence_geometry = []
    for target in targets[:evidence_views]:
        geometry_target = target
        longest = max(target.shape[-2:])
        if longest > geometry_side:
            scale = geometry_side / longest
            geometry_height = max(1, round(target.shape[-2] * scale))
            geometry_width = max(1, round(target.shape[-1] * scale))
            geometry_target = resize_terminal_image(
                target,
                geometry_height,
                geometry_width,
            )
        prepared_evidence_geometry.append(
            prepare_target_geometry(
                geometry_target,
                level_fractions=level_fractions,
                eps=geometry_epsilon,
            )
        )
    for budget in token_budgets:
        reconstructions = reconstructions_by_budget[budget]
        for view in range(evidence_views):
            target = targets[view]
            reconstruction = reconstructions[view]
            geometry_reconstruction = reconstruction
            longest = max(target.shape[-2:])
            if longest > geometry_side:
                scale = geometry_side / longest
                geometry_height = max(1, round(target.shape[-2] * scale))
                geometry_width = max(1, round(target.shape[-1] * scale))
                geometry_reconstruction = resize_terminal_image(
                    reconstruction,
                    geometry_height,
                    geometry_width,
                )
            geometry = analyze_prepared_image_geometry(
                geometry_reconstruction,
                prepared_evidence_geometry[view],
                directions=directions,
            )
            histogram_w1 = _exact_marginal_w1(
                reconstruction,
                target,
            )
            covariance = reconstruction_covariance(
                reconstruction,
                target,
                lag_radius=int(
                    evaluation_configuration["covariance_lag_radius"]
                ),
                eps=float(
                    evaluation_configuration["image_metric_epsilon"]
                ),
            )
            stem = f"view_{view}_tokens_{budget}"
            evidence_name = f"{stem}_evidence.png"
            svg_name = f"{stem}_sdf_contours.svg"
            write_evidence_png(
                output / evidence_name,
                target=target,
                reconstruction=reconstruction,
                geometry=geometry,
                covariance=covariance,
                color_histogram_w1=histogram_w1,
                budget=budget,
                checkpoint_step=checkpoint_step,
                side=evidence_side,
            )
            write_contour_svg(
                output / svg_name,
                geometry,
                title=(
                    f"checkpoint {path.name}, sample {sample_keys[view]}, "
                    f"{budget} tokens"
                ),
            )
            evidence.append(
                {
                    "view": view,
                    "sample_key": sample_keys[view],
                    "budget": budget,
                    "shape": list(target.shape[-2:]),
                    "evidence_png": evidence_name,
                    "contours_svg": svg_name,
                    "color_histogram_w1": _rounded(
                        histogram_w1,
                        rounding_digits,
                    ),
                    "sdf_svg_transport_distance": _rounded(
                        geometry.statistics[
                            "sdf_svg_transport_distance"
                        ],
                        rounding_digits,
                    ),
                    **{
                        name: _rounded(value, rounding_digits)
                        for name, value in covariance.statistics().items()
                    },
                }
            )

    vocabulary_size = int(codec.intercode.vocabulary_size)
    token_statistics = {
        str(budget): _token_statistics(
            token_ids_by_budget[budget],
            vocabulary_size=vocabulary_size,
            bits_per_token=bits_per_token,
            top_k=int(evaluation_configuration["token_top_k"]),
            rounding_digits=rounding_digits,
        )
        for budget in token_budgets
    }
    native_shapes = [
        list(target.shape[-2:]) for target in targets
    ]
    evaluation_shape = (
        native_shapes[0]
        if all(shape == native_shapes[0] for shape in native_shapes)
        else None
    )
    report = {
        "format": REPORT_FORMAT,
        "checkpoint": str(path),
        "checkpoint_format": envelope["format"],
        "configuration": training_configuration,
        "codec_configuration_source": configuration_source,
        "codec_name": codec_configuration["name"],
        "steps": checkpoint_step,
        "images_seen": int(training_state["images_seen"]),
        "training_seconds": float(training_state["training_seconds"]),
        "training_state": training_state,
        "critical_batch_state": envelope["critical_batch_state"],
        "evaluation_shape": evaluation_shape,
        "evaluation_shapes": native_shapes,
        "sample_keys": list(sample_keys),
        "token_budgets": list(token_budgets),
        "matched_routed_interaction_fraction": float(
            routed_interaction_fraction.item()
        ),
        "training_protocol": {
            "token_vocabulary": {
                "rows": vocabulary_size,
                "bits_per_token": _rounded(
                    bits_per_token,
                    rounding_digits,
                ),
                "bytes_per_token": _rounded(
                    bits_per_token / 8.0,
                    rounding_digits,
                ),
            }
        },
        "tokens_by_budget": token_statistics,
        "image_statistics_by_budget": {
            str(budget): strict["statistics_by_rate"][rate]
            for rate, budget in enumerate(token_budgets)
        },
        "color_histogram_conditioning_controls_by_budget": {
            str(budget): strict[
                "histogram_conditioning_controls_by_rate"
            ][rate]
            for rate, budget in enumerate(token_budgets)
        },
        "image_statistic_nulls": strict["image_statistic_nulls"],
        "covariance_reference": strict["covariance_reference"],
        "strict_image_evaluation": {
            **strict["configuration"],
            "geometry_nulls": strict["geometry_nulls"],
            "evidence": evidence,
        },
        "documents": [
            {
                "view": view,
                "sample_key": sample_keys[view],
                "shape": native_shapes[view],
                "coefficient_blocks": references.layouts[view].brick_count,
            }
            for view in range(references.document_count)
        ],
        "decoder_boundary": [
            "categorical_token_ids",
            "packed_token_offsets",
            "public_coefficient_geometry",
        ],
    }
    report_path = output / "eval.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report_path


__all__ = [
    "CHECKPOINT_FORMAT",
    "REPORT_FORMAT",
    "evaluate_checkpoint",
    "load_checkpoint_envelope",
    "strict_load_codec",
]
