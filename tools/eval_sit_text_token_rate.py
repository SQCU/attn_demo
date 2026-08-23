#!/usr/bin/env python
"""Measure text recovery at JPEG-matched and completed-scale SIT rates.

The model is executed once per coefficient document. Causality makes every
decoder row a valid prefix result, so terminal OCR scores selected Morton
prefixes without rerunning the network. The measured set is the union of
literal JPEG-matched payload prefixes and every completed coefficient scale.
Continuous-position counts describe model geometry only.
"""

from argparse import ArgumentParser
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from typing import cast

from PIL import Image, ImageDraw
import tiktoken
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    literal_metadata_transport,
    load_configuration,
)
from codec.sit_reference_oracle import (  # noqa: E402
    CHECKPOINT_FORMAT,
    build_reference_codec,
    reconstruct_task,
)
from codec.text_ocr_metrics import (  # noqa: E402
    normalized_text,
    ocr,
    sequence_recovery,
    terminal_image,
    word_support,
)
from src.data import (  # noqa: E402
    CoefficientBatch,
    open_spectral_autoencoding_data_module,
)
from src.data.export import (  # noqa: E402
    encode_jpeg,
    export_array,
    export_morton_chunk_prefix_arrays,
)


REPORT_FORMAT = "sit_text_token_rate_v4_completed_scales"


def _fit_image(image: Image.Image, width: int, height: int) -> Image.Image:
    scale = min(width / image.width, height / image.height)
    resized = image.resize(
        (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        ),
        Image.Resampling.LANCZOS,
    )
    tile = Image.new("RGB", (width, height), "#17191d")
    tile.paste(
        resized,
        ((width - resized.width) // 2, (height - resized.height) // 2),
    )
    return tile


def _wrapped(text: str, width: int) -> tuple[str, ...]:
    words = text.split()
    lines = []
    line = ""
    for word in words:
        candidate = word if not line else f"{line} {word}"
        if len(candidate) <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return tuple(lines)


def _write_evidence(
    path: Path,
    *,
    target: Image.Image,
    target_ocr: str,
    target_bpe_tokens: int,
    rows: list[dict[str, object]],
    images: dict[int, Image.Image],
    jpeg_rows: list[dict[str, object]],
    jpeg_images: dict[int, Image.Image],
) -> None:
    tile_width = 440
    image_height = 270
    text_height = 150
    columns = 3
    panels = [
        (
            "reference",
            target,
            f"reference OCR BPE={target_bpe_tokens}\n{target_ocr[:220]}",
        )
    ]
    rows_by_budget = {int(row["latent_positions"]): row for row in rows}
    for jpeg_row in jpeg_rows:
        quality = int(jpeg_row["jpeg_quality"])
        panels.append(
            (
                f"JPEG q{quality} · {jpeg_row['jpeg_payload_bytes']} bytes",
                jpeg_images[quality],
                (
                    f"source recovery={jpeg_row['jpeg_source_bpe_recovery']:.3f}\n"
                    f"{str(jpeg_row['jpeg_ocr_text'])[:220]}"
                ),
            )
        )
        learned_budget = int(jpeg_row["learned_prefix_positions"])
        learned_row = rows_by_budget[learned_budget]
        panels.append(
            (
                (
                    f"learned <= q{quality} bytes · "
                    f"{learned_budget} positions / "
                    f"{learned_row['minimum_latent_payload_bytes']} bytes"
                ),
                images[learned_budget],
                (
                    f"source recovery={learned_row['source_bpe_recovery']:.3f}\n"
                    f"{str(learned_row['ocr_text'])[:220]}"
                ),
            )
        )
    panel_height = image_height + text_height
    canvas = Image.new(
        "RGB",
        (
            columns * tile_width,
            math.ceil(len(panels) / columns) * panel_height,
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for index, (title, image, description) in enumerate(panels):
        x = (index % columns) * tile_width
        y = (index // columns) * panel_height
        canvas.paste(_fit_image(image, tile_width, image_height), (x, y))
        draw.text((x + 8, y + image_height + 8), title, fill="black")
        description_lines = []
        for paragraph in description.splitlines():
            description_lines.extend(_wrapped(paragraph, 68))
        draw.multiline_text(
            (x + 8, y + image_height + 28),
            "\n".join(description_lines[:7]),
            fill="#20242b",
            spacing=3,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _earliest(
    rows: list[dict[str, object]],
    threshold: float,
    field: str,
) -> int | None:
    return next(
        (
            int(row["minimum_latent_payload_bytes"])
            for row in rows
            if float(row[field]) >= threshold
        ),
        None,
    )


def evaluate(
    *,
    checkpoint_path: Path | None,
    configuration_path: Path | None,
    device_name: str,
    output_directory: Path | None,
    random_seed: int,
    reference_manifest_path: Path | None,
    evaluation_configuration_path: Path | None,
) -> Path:
    envelope = (
        None
        if checkpoint_path is None
        else torch.load(
            checkpoint_path.expanduser().resolve(),
            map_location="cpu",
            weights_only=False,
        )
    )
    if envelope is not None and envelope["format"] != CHECKPOINT_FORMAT:
        raise ValueError(
            "checkpoint predates mandatory runtime channel lanes"
        )
    configuration = (
        load_configuration(configuration_path.expanduser().resolve())
        if envelope is None
        else envelope["configuration"]
    )
    evaluation_configuration = (
        configuration
        if evaluation_configuration_path is None
        else load_configuration(
            evaluation_configuration_path.expanduser().resolve()
        )
    )
    text_evaluation = {
        **evaluation_configuration["text_rate_evaluation"],
        **configuration["text_rate_evaluation"],
    }
    bitrate_evaluation = evaluation_configuration[
        "text_rate_bitrate_evaluation"
    ]
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    torch.manual_seed(int(random_seed))
    reference_manifest = (
        None
        if reference_manifest_path is None
        else json.loads(
            reference_manifest_path.expanduser().resolve().read_text()
        )
    )
    sample_keys = tuple(
        int(value)
        for value in (
            text_evaluation["sample_keys"]
            if reference_manifest is None
            else reference_manifest["selected_sample_keys"]
        )
    )
    model_values = configuration["model"]
    dtype = DTYPES[str(model_values["dtype"])]
    data_configuration = dict(configuration["data"])
    if "data_configuration" in text_evaluation:
        data_configuration["configuration"] = str(
            text_evaluation["data_configuration"]
        )
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=data_configuration,
        device=device,
        model_dtype=dtype,
    )
    first_encoder_tensors, _ = data_module.prepare(sample_keys[:1])
    patch_dimensions = (
        (
            first_encoder_tensors.values.shape[-1],
            first_encoder_tensors.values.shape[-1],
        )
        if envelope is None
        else tuple(int(value) for value in envelope["patch_dimensions"])
    )
    model = build_reference_codec(
        model_values,
        patch_dimensions,
        device=device,
        dtype=dtype,
    )
    if envelope is not None:
        model.load_state_dict(envelope["model_state"], strict=True)
    model.eval()

    tokenizer_name = str(text_evaluation["text_tokenizer"])
    tokenizer = tiktoken.get_encoding(tokenizer_name)
    tesseract = str(text_evaluation["tesseract_executable"])
    page_segmentation_mode = int(
        text_evaluation["page_segmentation_mode"]
    )
    ocr_timeout_seconds = float(text_evaluation["ocr_timeout_seconds"])
    thresholds = tuple(
        float(value) for value in text_evaluation["recovery_thresholds"]
    )
    minimum_reference_ocr_bpe_tokens = int(
        text_evaluation["minimum_reference_ocr_bpe_tokens"]
    )
    minimum_reference_source_bpe_recovery = float(
        text_evaluation["minimum_reference_source_bpe_recovery"]
    )
    latent_transport_bits = int(
        bitrate_evaluation["latent_transport_bits_per_scalar"]
    )
    latent_bytes_per_position = math.ceil(
        int(model_values["latent_dim"]) * latent_transport_bits / 8
    )
    jpeg_qualities = tuple(
        int(value) for value in bitrate_evaluation["jpeg_qualities"]
    )
    jpeg_subsampling = int(bitrate_evaluation["jpeg_subsampling"])
    jpeg_optimize = bool(bitrate_evaluation["jpeg_optimize"])
    output = (
        output_directory.expanduser().resolve()
        if output_directory is not None
        else ROOT
        / str(text_evaluation["output_directory"])
        / (
            checkpoint_path.stem
            if checkpoint_path is not None
            else f"random_init_seed_{random_seed}"
        )
    )
    output.mkdir(parents=True, exist_ok=True)

    documents = []
    with torch.inference_mode():
        for view, sample_key in enumerate(sample_keys):
            prepared = data_module.prepare((sample_key,))
            reference = cast(CoefficientBatch, prepared[1]["target"])
            prediction, decoder_context = reconstruct_task(model, prepared)
            decoder_geometry = decoder_context["decoder_geometry"]
            metadata_transport = literal_metadata_transport(
                model,
                prediction.encoding.metadata_document_offsets,
            )
            metadata_token_count = int(
                metadata_transport["token_counts_by_document"][0]
            )
            metadata_payload_bytes = int(
                metadata_transport["minimum_packed_bytes_by_document"][0]
            )
            actual_scale_tokens = tuple(
                int(values.shape[0])
                for values in prediction.decoding.scale_values
            )
            full_tokens = sum(actual_scale_tokens)
            completed_scale_prefix_positions = []
            completed_scale_position = 0
            for scale_tokens in actual_scale_tokens:
                completed_scale_position += scale_tokens
                completed_scale_prefix_positions.append(
                    completed_scale_position
                )
            source_text = normalized_text(
                str(reference.source_parameters[0].text)
            )
            source_bpe = tokenizer.encode(source_text)
            target_array = export_array(
                reference.document(0).bricks,
                reference.layouts[0],
            )
            target_image = terminal_image(target_array)
            target_ocr = ocr(
                target_image,
                executable=tesseract,
                page_segmentation_mode=page_segmentation_mode,
                timeout_seconds=ocr_timeout_seconds,
            )
            target_ocr_bpe = tokenizer.encode(target_ocr)
            jpeg_rows = []
            jpeg_images = {}
            for quality in jpeg_qualities:
                jpeg_payload = encode_jpeg(
                    reference.document(0).bricks,
                    reference.layouts[0],
                    quality=quality,
                    subsampling=jpeg_subsampling,
                    optimize=jpeg_optimize,
                )
                jpeg_image = Image.open(BytesIO(jpeg_payload)).convert("RGB")
                jpeg_ocr = ocr(
                    jpeg_image,
                    executable=tesseract,
                    page_segmentation_mode=page_segmentation_mode,
                    timeout_seconds=ocr_timeout_seconds,
                )
                jpeg_ocr_bpe = tokenizer.encode(jpeg_ocr)
                learned_positions = min(
                    full_tokens,
                    max(
                        0,
                        (
                            len(jpeg_payload) - metadata_payload_bytes
                        )
                        // latent_bytes_per_position,
                    ),
                )
                jpeg_images[quality] = jpeg_image
                jpeg_rows.append(
                    {
                        "jpeg_quality": quality,
                        "jpeg_payload_bytes": len(jpeg_payload),
                        "bits_per_source_coefficient": (
                            len(jpeg_payload)
                            * 8.0
                            / reference.document(0).bricks.numel()
                        ),
                        "jpeg_ocr_text": jpeg_ocr,
                        "jpeg_ocr_bpe_tokens": len(jpeg_ocr_bpe),
                        "jpeg_source_bpe_recovery": sequence_recovery(
                            source_bpe,
                            jpeg_ocr_bpe,
                        ),
                        "learned_prefix_positions": learned_positions,
                    }
                )
            prefix_rows = []
            images = {}
            measured_budgets = tuple(
                sorted(
                    {
                        int(row["learned_prefix_positions"])
                        for row in jpeg_rows
                    }
                    | set(completed_scale_prefix_positions)
                )
            )
            prefix_arrays = export_morton_chunk_prefix_arrays(
                prediction.decoding.scale_values,
                decoder_geometry,
                measured_budgets,
            )
            for budget, prefix_array in zip(
                measured_budgets,
                prefix_arrays,
            ):
                image = terminal_image(prefix_array)
                ocr_text = ocr(
                    image,
                    executable=tesseract,
                    page_segmentation_mode=page_segmentation_mode,
                    timeout_seconds=ocr_timeout_seconds,
                )
                ocr_bpe = tokenizer.encode(ocr_text)
                images[budget] = image
                prefix_rows.append(
                    {
                        "latent_positions": budget,
                        "continuous_values": budget
                        * int(model_values["latent_dim"]),
                        "minimum_latent_payload_bytes": (
                            metadata_payload_bytes
                            + budget * latent_bytes_per_position
                        ),
                        "ocr_text": ocr_text,
                        "ocr_bpe_tokens": len(ocr_bpe),
                        "target_ocr_bpe_recovery": sequence_recovery(
                            target_ocr_bpe,
                            ocr_bpe,
                        ),
                        "source_bpe_recovery": sequence_recovery(
                            source_bpe,
                            ocr_bpe,
                        ),
                        "target_ocr_character_recovery": sequence_recovery(
                            target_ocr,
                            ocr_text,
                        ),
                        "target_ocr_word_support": word_support(
                            target_ocr,
                            ocr_text,
                        ),
                    }
                )
            reference_source_recovery = sequence_recovery(
                source_bpe,
                target_ocr_bpe,
            )
            reference_ocr_eligible = (
                len(target_ocr_bpe) >= minimum_reference_ocr_bpe_tokens
                and reference_source_recovery
                >= minimum_reference_source_bpe_recovery
            )
            for row in prefix_rows:
                row["source_recovery_fraction_of_reference_ceiling"] = min(
                    1.0,
                    float(row["source_bpe_recovery"])
                    / max(reference_source_recovery, 1e-12),
                )
            earliest_target_ocr = {
                str(threshold): (
                    _earliest(
                        prefix_rows,
                        threshold,
                        "target_ocr_bpe_recovery",
                    )
                    if reference_ocr_eligible
                    else None
                )
                for threshold in thresholds
            }
            earliest_source = {
                str(threshold): (
                    _earliest(
                        prefix_rows,
                        threshold,
                        "source_bpe_recovery",
                    )
                    if reference_ocr_eligible
                    else None
                )
                for threshold in thresholds
            }
            earliest_ceiling_fraction = {
                str(threshold): (
                    _earliest(
                        prefix_rows,
                        threshold,
                        "source_recovery_fraction_of_reference_ceiling",
                    )
                    if reference_ocr_eligible
                    else None
                )
                for threshold in thresholds
            }
            _write_evidence(
                output / f"view_{view}_text_prefixes.png",
                target=target_image,
                target_ocr=target_ocr,
                target_bpe_tokens=len(target_ocr_bpe),
                rows=prefix_rows,
                images=images,
                jpeg_rows=jpeg_rows,
                jpeg_images=jpeg_images,
            )
            documents.append(
                {
                    "view": view,
                    "sample_key": sample_key,
                    "shape": [
                        reference.layouts[0].height,
                        reference.layouts[0].width,
                    ],
                    "actual_latent_positions_per_scale": list(
                        actual_scale_tokens
                    ),
                    "coarsest_scale_latent_positions": actual_scale_tokens[0],
                    "full_latent_positions": full_tokens,
                    "completed_scale_prefix_positions": (
                        completed_scale_prefix_positions
                    ),
                    "measured_latent_position_prefixes": list(
                        measured_budgets
                    ),
                    "latent_transport_bits_per_scalar": latent_transport_bits,
                    "latent_bytes_per_position": latent_bytes_per_position,
                    "literal_metadata_tokens": metadata_token_count,
                    "literal_metadata_vocabulary_size": metadata_transport[
                        "vocabulary_size"
                    ],
                    "literal_metadata_bits_per_token": metadata_transport[
                        "bits_per_token"
                    ],
                    "minimum_literal_metadata_payload_bytes": (
                        metadata_payload_bytes
                    ),
                    "source_text": source_text,
                    "source_bpe_tokens": len(source_bpe),
                    "reference_ocr_text": target_ocr,
                    "reference_ocr_bpe_tokens": len(target_ocr_bpe),
                    "reference_ocr_eligible": reference_ocr_eligible,
                    "reference_ocr_source_bpe_recovery": reference_source_recovery,
                    "earliest_measured_payload_bytes_by_target_ocr_bpe_recovery": (
                        earliest_target_ocr
                    ),
                    "earliest_measured_payload_bytes_by_source_bpe_recovery": (
                        earliest_source
                    ),
                    "earliest_measured_payload_bytes_by_reference_ceiling_fraction": (
                        earliest_ceiling_fraction
                    ),
                    "prefixes": prefix_rows,
                    "jpeg_matched_rates": [
                        {
                            **row,
                            "learned_minimum_payload_bytes": (
                                metadata_payload_bytes
                                + int(row["learned_prefix_positions"])
                                * latent_bytes_per_position
                            ),
                            "learned_source_bpe_recovery": next(
                                float(prefix["source_bpe_recovery"])
                                for prefix in prefix_rows
                                if int(prefix["latent_positions"])
                                == int(row["learned_prefix_positions"])
                            ),
                        }
                        for row in jpeg_rows
                    ],
                    "evidence_png": f"view_{view}_text_prefixes.png",
                }
            )

    target_ocr_summary = {}
    source_summary = {}
    for threshold in thresholds:
        name = str(threshold)
        reached = [
            document[
                "earliest_measured_payload_bytes_by_target_ocr_bpe_recovery"
            ][name]
            for document in documents
        ]
        live = [value for value in reached if value is not None]
        target_ocr_summary[name] = {
            "documents_reaching_threshold": len(live),
            "document_count": len(documents),
            "eligible_document_count": sum(
                bool(document["reference_ocr_eligible"])
                for document in documents
            ),
            "mean_payload_bytes": (
                None if not live else sum(live) / len(live)
            ),
            "minimum_payload_bytes": None if not live else min(live),
            "maximum_payload_bytes": None if not live else max(live),
        }
        source_reached = [
            document[
                "earliest_measured_payload_bytes_by_source_bpe_recovery"
            ][name]
            for document in documents
        ]
        source_live = [
            value for value in source_reached if value is not None
        ]
        source_summary[name] = {
            "documents_reaching_threshold": len(source_live),
            "document_count": len(documents),
            "eligible_document_count": sum(
                bool(document["reference_ocr_eligible"])
                for document in documents
            ),
            "mean_payload_bytes": (
                None
                if not source_live
                else sum(source_live) / len(source_live)
            ),
            "minimum_payload_bytes": (
                None if not source_live else min(source_live)
            ),
            "maximum_payload_bytes": (
                None if not source_live else max(source_live)
            ),
        }
    matched_rate_summary = {}
    for quality in jpeg_qualities:
        rows = [
            next(
                row
                for row in document["jpeg_matched_rates"]
                if int(row["jpeg_quality"]) == quality
            )
            for document in documents
            if bool(document["reference_ocr_eligible"])
        ]
        matched_rate_summary[str(quality)] = {
            "eligible_document_count": len(rows),
            "mean_jpeg_payload_bytes": (
                None
                if not rows
                else sum(float(row["jpeg_payload_bytes"]) for row in rows)
                / len(rows)
            ),
            "mean_learned_positions": (
                None
                if not rows
                else sum(float(row["learned_prefix_positions"]) for row in rows)
                / len(rows)
            ),
            "mean_learned_minimum_payload_bytes": (
                None
                if not rows
                else sum(
                    float(row["learned_minimum_payload_bytes"])
                    for row in rows
                )
                / len(rows)
            ),
            "mean_jpeg_source_bpe_recovery": (
                None
                if not rows
                else sum(
                    float(row["jpeg_source_bpe_recovery"])
                    for row in rows
                )
                / len(rows)
            ),
            "mean_learned_source_bpe_recovery": (
                None
                if not rows
                else sum(
                    float(row["learned_source_bpe_recovery"])
                    for row in rows
                )
                / len(rows)
            ),
            "mean_learned_minus_jpeg_source_bpe_recovery": (
                None
                if not rows
                else sum(
                    float(row["learned_source_bpe_recovery"])
                    - float(row["jpeg_source_bpe_recovery"])
                    for row in rows
                )
                / len(rows)
            ),
        }
    eligible_document_count = sum(
        bool(document["reference_ocr_eligible"])
        for document in documents
    )
    report = {
        "format": REPORT_FORMAT,
        "codec_name": configuration["name"],
        "checkpoint": (
            None if checkpoint_path is None else str(checkpoint_path)
        ),
        "random_seed": random_seed if checkpoint_path is None else None,
        "steps": (
            0
            if envelope is None
            else int(envelope["training_state"]["steps"])
        ),
        "text_tokenizer": tokenizer_name,
        "ocr_timeout_seconds": ocr_timeout_seconds,
        "minimum_reference_ocr_bpe_tokens": minimum_reference_ocr_bpe_tokens,
        "minimum_reference_source_bpe_recovery": (
            minimum_reference_source_bpe_recovery
        ),
        "eligible_document_count": eligible_document_count,
        "reference_manifest": (
            None
            if reference_manifest_path is None
            else str(reference_manifest_path)
        ),
        "latent_position_unit": "continuous_scale_major_morton_position",
        "latent_values_per_image_token": int(model_values["latent_dim"]),
        "latent_transport_bits_per_scalar": latent_transport_bits,
        "latent_bytes_per_position": latent_bytes_per_position,
        "qualification": (
            "Every learned prefix retains its complete literal metadata token "
            "document and truncates content positions only. Metadata bytes use "
            "fixed-width packing at the public RVQ vocabulary width. The "
            "continuous latent body remains a favorable fixed-width minimum "
            "with no entropy-code claim. JPEG payloads are literal terminal "
            "byte strings."
        ),
        "jpeg_matched_bitrate_summary": matched_rate_summary,
        "target_ocr_threshold_summary": target_ocr_summary,
        "source_string_threshold_summary": source_summary,
        "documents": documents,
    }
    report_path = output / "text_token_rate.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "target_ocr": target_ocr_summary,
                "source_string": source_summary,
                "jpeg_matched_bitrate": matched_rate_summary,
            },
            indent=2,
        )
    )
    print(report_path)
    return report_path


def main() -> None:
    parser = ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--random-seed", type=int, default=20260802)
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--evaluation-config", type=Path)
    arguments = parser.parse_args()
    evaluate(
        checkpoint_path=arguments.checkpoint,
        configuration_path=arguments.config,
        device_name=arguments.device,
        output_directory=arguments.output,
        random_seed=arguments.random_seed,
        reference_manifest_path=arguments.reference_manifest,
        evaluation_configuration_path=arguments.evaluation_config,
    )


if __name__ == "__main__":
    main()
