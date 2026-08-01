"""Strict coefficient-native evaluation of Morton-causal LogSNRCat."""

import json
import math
from pathlib import Path

import torch

from codec.coefficient_evaluation import coefficient_reconstruction_report
from codec.logsnrcat_ablation import build_logsnrcat_ablation
from codec.terminal_codec_evaluation import evaluate_terminal_reconstructions
from src.data import (
    FRAME_HEADER_DIGIT_BITS,
    FRAME_HEADER_TOKEN_COUNT,
    open_source,
    pack_documents,
    prepare_batch,
    prepare_morton_prefix_autoencoding,
    select_coefficient_target_prefix,
)
from src.data.export import export_array


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_FORMAT = "logsnrcat_morton_training_v1"
REPORT_FORMAT = "logsnrcat_morton_strict_evaluation_v1"
DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _checkpoint_active_dimensions(configuration: dict, updates: int) -> int:
    training = configuration["training"]
    ending = int(configuration["model"]["active_dimensions"])
    starting = int(training.get("active_dimensions_start", ending))
    anneal_steps = int(training.get("active_dimensions_anneal_steps", 0))
    if starting <= ending or anneal_steps <= 0:
        return ending
    progress = min(updates / anneal_steps, 1.0)
    return max(
        round(starting * ((ending / starting) ** progress)),
        ending,
    )


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device_name: str,
) -> Path:
    """Decode public binary codes and evaluate every residual prefix."""

    path = Path(checkpoint_path).expanduser().resolve()
    envelope = torch.load(path, map_location="cpu", weights_only=False)
    if envelope["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint {path}")
    configuration = envelope["configuration"]
    evaluation = configuration["evaluation"]
    model_values = configuration["model"]
    data = configuration["data"]
    device = torch.device(device_name)
    source = open_source(
        str(data["source"]),
        config=data["config"],
        device=device,
    )
    sample_keys = tuple(int(value) for value in evaluation["sample_keys"])
    sampled_references = prepare_batch(source, sample_keys)
    task = configuration["task"]
    model_references, references = prepare_morton_prefix_autoencoding(
        sampled_references,
        maximum_blocks=int(task["encoder_context_maximum_blocks"]),
        context_fraction=float(task["encoder_context_fraction"]),
    )
    dtype = DTYPES[str(model_values["dtype"])]
    model = build_logsnrcat_ablation(
        model_values,
        device=device,
        dtype=dtype,
    )
    model.load_state_dict(envelope["model_state"], strict=True)
    model.prepare_compiled_execution_().eval()
    training_state = envelope["training_state"]
    active_dimensions = _checkpoint_active_dimensions(
        configuration,
        int(training_state["optimizer_updates"]),
    )

    levels = int(model.config.residual_levels)
    reconstructions_by_level = [[] for _ in range(levels)]
    coefficient_documents_by_level = [[] for _ in range(levels)]
    payload_bytes_by_level = [[] for _ in range(levels)]
    targets = []
    with torch.inference_mode():
        for view in range(references.document_count):
            reference = references.slice(view, view + 1)
            model_reference = model_references.slice(view, view + 1)
            model_reference = type(model_reference)(
                bricks=model_reference.bricks.to(dtype=dtype),
                geometry=model_reference.geometry,
                source_parameters=model_reference.source_parameters,
            )
            bitstream = model.encode_bitstream(
                model_reference,
                active_dimensions=active_dimensions,
            )
            level_reconstructions = model.decode_bitstream(bitstream)
            targets.append(
                export_array(
                    reference.document(0).bricks,
                    reference.layouts[0],
                )
            )
            patch_count = bitstream.level_codes[0].shape[0]
            for level, reconstruction in enumerate(level_reconstructions):
                reconstruction = select_coefficient_target_prefix(
                    reconstruction,
                    reference,
                )
                coefficient_documents_by_level[level].append(
                    reconstruction.document(0)
                )
                reconstructions_by_level[level].append(
                    export_array(
                        reconstruction.document(0).bricks,
                        reference.layouts[0],
                    )
                )
                content_bits = (
                    patch_count
                    * active_dimensions
                    * (level + 1)
                )
                framing_bits = (
                    FRAME_HEADER_TOKEN_COUNT * FRAME_HEADER_DIGIT_BITS
                )
                payload_bytes_by_level[level].append(
                    math.ceil((content_bits + framing_bits) / 8)
                )

    mean_bytes = tuple(
        math.ceil(sum(values) / len(values))
        for values in payload_bytes_by_level
    )
    reconstructions_by_rate = {
        mean_bytes[level]: tuple(reconstructions_by_level[level])
        for level in range(levels)
    }
    coefficient_reconstructions_by_level = tuple(
        pack_documents(tuple(documents))
        for documents in coefficient_documents_by_level
    )
    output = (
        _resolve(evaluation["output_directory"])
        / path.stem
    )
    output.mkdir(parents=True, exist_ok=True)
    terminal = evaluate_terminal_reconstructions(
        targets=tuple(targets),
        reconstructions_by_rate=reconstructions_by_rate,
        sample_keys=sample_keys,
        evaluation_configuration=evaluation,
        output=output,
        checkpoint_name=path.name,
        checkpoint_step=int(training_state["steps"]),
        rate_unit="mean_payload_bytes",
    )
    report = {
        "format": REPORT_FORMAT,
        "checkpoint": str(path),
        "checkpoint_format": envelope["format"],
        "configuration": configuration,
        "codec_name": configuration["name"],
        "steps": int(training_state["steps"]),
        "images_seen": int(training_state["images_seen"]),
        "training_seconds": float(training_state["training_seconds"]),
        "training_state": training_state,
        "critical_batch_state": envelope["critical_batch_state"],
        "sample_keys": list(sample_keys),
        "evaluation_shape": terminal["evaluation_shape"],
        "evaluation_shapes": terminal["native_shapes"],
        "payload_rates": [
            {
                "residual_levels": level + 1,
                "mean_payload_bytes": mean_bytes[level],
                "minimum_payload_bytes": min(
                    payload_bytes_by_level[level]
                ),
                "maximum_payload_bytes": max(
                    payload_bytes_by_level[level]
                ),
                "payload_bytes_by_document": payload_bytes_by_level[level],
                "active_binary_dimensions_per_patch": (
                    active_dimensions
                ),
                "frame_header_bits": (
                    FRAME_HEADER_TOKEN_COUNT * FRAME_HEADER_DIGIT_BITS
                ),
            }
            for level in range(levels)
        ],
        "coefficient_reconstruction_by_payload_bytes": {
            str(mean_bytes[level]): coefficient_reconstruction_report(
                coefficient_reconstructions_by_level[level],
                references,
                configuration["loss"],
            )
            for level in range(levels)
        },
        "image_statistics_by_payload_bytes": terminal[
            "statistics_by_rate"
        ],
        "color_histogram_conditioning_controls_by_payload_bytes": terminal[
            "histogram_conditioning_controls_by_rate"
        ],
        "image_statistic_nulls": terminal["image_statistic_nulls"],
        "covariance_reference": terminal["covariance_reference"],
        "strict_image_evaluation": terminal[
            "strict_image_evaluation"
        ],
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
            "binary_active_coordinate_codes",
            "packed_patch_offsets",
            "public_coefficient_geometry",
        ],
    }
    report_path = output / "eval.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report_path


__all__ = ["evaluate_checkpoint"]
