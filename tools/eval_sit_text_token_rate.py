#!/usr/bin/env python
"""Measure text recovery as a function of a SIT latent-prefix length.

The model is executed once per coefficient document. Causality makes every
decoder row a valid prefix result, so terminal OCR scores every successive
Morton patch without rerunning the network. The report compares image
positions with BPE tokens for the known story and OCR of the reference page.
"""

from argparse import ArgumentParser
from difflib import SequenceMatcher
from io import BytesIO
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
import tiktoken
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_configuration import scale_token_counts  # noqa: E402
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    build_codec,
    load_configuration,
    model_patches,
)
from src.data import (  # noqa: E402
    open_source,
    prepare_batch,
)
from src.data.export import (  # noqa: E402
    export_array,
    export_morton_chunk_prefix_arrays,
)


REPORT_FORMAT = "sit_text_token_rate_v1"


def _normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _sequence_recovery(reference, prediction) -> float:
    if not reference:
        return 0.0
    return SequenceMatcher(
        None,
        tuple(reference),
        tuple(prediction),
        autojunk=False,
    ).ratio()


def _word_support(reference: str, prediction: str) -> float:
    reference_words = set(re.findall(r"[a-z0-9]+", reference))
    prediction_words = set(re.findall(r"[a-z0-9]+", prediction))
    return len(reference_words & prediction_words) / max(
        len(reference_words),
        1,
    )


def _terminal_image(array: np.ndarray) -> Image.Image:
    pixels = np.round(
        np.clip(np.moveaxis(array, 0, -1), 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    return Image.fromarray(pixels)


def _ocr(
    image: Image.Image,
    *,
    executable: str,
    page_segmentation_mode: int,
    timeout_seconds: float,
) -> str:
    payload = BytesIO()
    image.save(payload, format="PNG")
    try:
        process = subprocess.run(
            (
                executable,
                "stdin",
                "stdout",
                "--psm",
                str(page_segmentation_mode),
            ),
            input=payload.getvalue(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout_seconds,
        )
        stdout = process.stdout
    except subprocess.TimeoutExpired as timeout:
        stdout = timeout.stdout or b""
    return _normalized_text(
        stdout.decode("utf-8", errors="replace")
    )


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
    selected_budgets: tuple[int, ...],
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
    rows_by_budget = {int(row["image_tokens"]): row for row in rows}
    for budget in selected_budgets:
        row = rows_by_budget[budget]
        panels.append(
            (
                f"prefix={budget}",
                images[budget],
                (
                    f"OCR-BPE recovery={row['target_ocr_bpe_recovery']:.3f}  "
                    f"word support={row['target_ocr_word_support']:.3f}\n"
                    f"{str(row['ocr_text'])[:220]}"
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
            int(row["image_tokens"])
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
    configuration = (
        load_configuration(configuration_path.expanduser().resolve())
        if envelope is None
        else envelope["configuration"]
    )
    text_evaluation = configuration["text_rate_evaluation"]
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    torch.manual_seed(int(random_seed))
    data = configuration["data"]
    source = open_source(
        str(data["source"]),
        config=data["config"],
        device=device,
    )
    sample_keys = tuple(
        int(value) for value in text_evaluation["sample_keys"]
    )
    model_values = configuration["model"]
    dtype = DTYPES[str(model_values["dtype"])]
    scale_capacities = scale_token_counts(model_values)
    cells_per_patch = tuple(
        int(value) for value in model_values["cells_per_patch"]
    )
    first = prepare_batch(source, sample_keys[:1])
    first_patches = model_patches(
        first,
        tokens_per_scale=scale_capacities,
        cells_per_patch=cells_per_patch,
        dtype=dtype,
    )
    patch_dimensions = (
        first_patches.patch_dimensions
        if envelope is None
        else tuple(int(value) for value in envelope["patch_dimensions"])
    )
    model = build_codec(
        model_values,
        patch_dimensions,
        device=device,
        dtype=dtype,
    )
    if envelope is not None:
        model.load_state_dict(envelope["model_state"], strict=True)
    model.prepare_compiled_execution_(maximum_documents=1).eval()

    tokenizer_name = str(text_evaluation["text_tokenizer"])
    tokenizer = tiktoken.get_encoding(tokenizer_name)
    tesseract = str(text_evaluation["tesseract_executable"])
    page_segmentation_mode = int(
        text_evaluation["page_segmentation_mode"]
    )
    ocr_timeout_seconds = float(text_evaluation["ocr_timeout_seconds"])
    prefix_stride = int(text_evaluation["ocr_prefix_stride"])
    thresholds = tuple(
        float(value) for value in text_evaluation["recovery_thresholds"]
    )
    minimum_reference_ocr_bpe_tokens = int(
        text_evaluation["minimum_reference_ocr_bpe_tokens"]
    )
    evidence_limit = int(text_evaluation["evidence_prefixes"])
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
            reference = prepare_batch(source, (sample_key,))
            patches = model_patches(
                reference,
                tokens_per_scale=scale_capacities,
                cells_per_patch=cells_per_patch,
                dtype=dtype,
            )
            prediction = model(patches)
            actual_scale_tokens = tuple(
                int(values.shape[0])
                for values in prediction.decoding.scale_values
            )
            scale_boundaries = tuple(
                sum(actual_scale_tokens[: scale + 1])
                for scale in range(len(actual_scale_tokens))
            )
            full_tokens = sum(actual_scale_tokens)
            source_text = _normalized_text(
                str(reference.source_parameters[0].text)
            )
            source_bpe = tokenizer.encode(source_text)
            target_array = export_array(
                reference.document(0).bricks,
                reference.layouts[0],
            )
            target_image = _terminal_image(target_array)
            target_ocr = _ocr(
                target_image,
                executable=tesseract,
                page_segmentation_mode=page_segmentation_mode,
                timeout_seconds=ocr_timeout_seconds,
            )
            target_ocr_bpe = tokenizer.encode(target_ocr)
            prefix_rows = []
            images = {}
            measured_budgets = tuple(
                sorted(
                    {
                        *range(0, full_tokens + 1, prefix_stride),
                        *scale_boundaries,
                        full_tokens,
                    }
                )
            )
            prefix_arrays = export_morton_chunk_prefix_arrays(
                prediction.decoding.scale_values,
                prediction.decoding.framing,
                measured_budgets,
            )
            for budget, prefix_array in zip(
                measured_budgets,
                prefix_arrays,
            ):
                image = _terminal_image(prefix_array)
                ocr_text = _ocr(
                    image,
                    executable=tesseract,
                    page_segmentation_mode=page_segmentation_mode,
                    timeout_seconds=ocr_timeout_seconds,
                )
                ocr_bpe = tokenizer.encode(ocr_text)
                images[budget] = image
                prefix_rows.append(
                    {
                        "image_tokens": budget,
                        "continuous_values": budget
                        * int(model_values["latent_dim"]),
                        "ocr_text": ocr_text,
                        "ocr_bpe_tokens": len(ocr_bpe),
                        "target_ocr_bpe_recovery": _sequence_recovery(
                            target_ocr_bpe,
                            ocr_bpe,
                        ),
                        "source_bpe_recovery": _sequence_recovery(
                            source_bpe,
                            ocr_bpe,
                        ),
                        "target_ocr_character_recovery": _sequence_recovery(
                            target_ocr,
                            ocr_text,
                        ),
                        "target_ocr_word_support": _word_support(
                            target_ocr,
                            ocr_text,
                        ),
                    }
                )
            reference_ocr_eligible = (
                len(target_ocr_bpe) >= minimum_reference_ocr_bpe_tokens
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
                str(threshold): _earliest(
                    prefix_rows,
                    threshold,
                    "source_bpe_recovery",
                )
                for threshold in thresholds
            }
            selected = {
                0,
                full_tokens,
                *scale_boundaries,
                *(
                    value for value in earliest_target_ocr.values()
                    if value is not None
                ),
                *(
                    value for value in earliest_source.values()
                    if value is not None
                ),
            }
            selected_budgets = tuple(sorted(selected))[:evidence_limit]
            _write_evidence(
                output / f"view_{view}_text_prefixes.png",
                target=target_image,
                target_ocr=target_ocr,
                target_bpe_tokens=len(target_ocr_bpe),
                rows=prefix_rows,
                images=images,
                selected_budgets=selected_budgets,
            )
            documents.append(
                {
                    "view": view,
                    "sample_key": sample_key,
                    "shape": [
                        reference.layouts[0].height,
                        reference.layouts[0].width,
                    ],
                    "actual_tokens_per_scale": list(actual_scale_tokens),
                    "coarsest_scale_tokens": actual_scale_tokens[0],
                    "full_image_tokens": full_tokens,
                    "measured_image_token_prefixes": list(measured_budgets),
                    "source_text": source_text,
                    "source_bpe_tokens": len(source_bpe),
                    "reference_ocr_text": target_ocr,
                    "reference_ocr_bpe_tokens": len(target_ocr_bpe),
                    "reference_ocr_eligible": reference_ocr_eligible,
                    "reference_ocr_source_bpe_recovery": (
                        _sequence_recovery(source_bpe, target_ocr_bpe)
                    ),
                    "earliest_measured_image_tokens_by_target_ocr_bpe_recovery": (
                        earliest_target_ocr
                    ),
                    "earliest_measured_image_tokens_by_source_bpe_recovery": (
                        earliest_source
                    ),
                    "image_minus_source_bpe_margin_by_recovery": {
                        threshold: (
                            None
                            if earliest_source[threshold] is None
                            else earliest_source[threshold] - len(source_bpe)
                        )
                        for threshold in earliest_source
                    },
                    "image_minus_reference_ocr_bpe_margin_by_recovery": {
                        threshold: (
                            None
                            if earliest_target_ocr[threshold] is None
                            else earliest_target_ocr[threshold]
                            - len(target_ocr_bpe)
                        )
                        for threshold in earliest_target_ocr
                    },
                    "prefixes": prefix_rows,
                    "evidence_png": f"view_{view}_text_prefixes.png",
                }
            )

    target_ocr_summary = {}
    source_summary = {}
    for threshold in thresholds:
        name = str(threshold)
        reached = [
            document[
                "earliest_measured_image_tokens_by_target_ocr_bpe_recovery"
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
            "mean_image_tokens": (
                None if not live else sum(live) / len(live)
            ),
            "minimum_image_tokens": None if not live else min(live),
            "maximum_image_tokens": None if not live else max(live),
            "mean_image_minus_source_bpe_margin": (
                None
                if not live
                else sum(
                    value - int(document["source_bpe_tokens"])
                    for value, document in zip(reached, documents)
                    if value is not None
                )
                / len(live)
            ),
        }
        source_reached = [
            document[
                "earliest_measured_image_tokens_by_source_bpe_recovery"
            ][name]
            for document in documents
        ]
        source_live = [
            value for value in source_reached if value is not None
        ]
        source_summary[name] = {
            "documents_reaching_threshold": len(source_live),
            "document_count": len(documents),
            "mean_image_tokens": (
                None
                if not source_live
                else sum(source_live) / len(source_live)
            ),
            "minimum_image_tokens": (
                None if not source_live else min(source_live)
            ),
            "maximum_image_tokens": (
                None if not source_live else max(source_live)
            ),
            "mean_image_minus_source_bpe_margin": (
                None
                if not source_live
                else sum(
                    value - int(document["source_bpe_tokens"])
                    for value, document in zip(source_reached, documents)
                    if value is not None
                )
                / len(source_live)
            ),
        }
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
        "ocr_prefix_stride": prefix_stride,
        "ocr_timeout_seconds": ocr_timeout_seconds,
        "image_token_unit": "continuous_scale_major_morton_latent_position",
        "latent_values_per_image_token": int(model_values["latent_dim"]),
        "qualification": (
            "This compares causal image positions with BPE positions. The "
            "continuous image rows are not entropy-coded discrete payloads, "
            "so a negative token-count margin is not yet a bitrate claim."
        ),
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
    arguments = parser.parse_args()
    evaluate(
        checkpoint_path=arguments.checkpoint,
        configuration_path=arguments.config,
        device_name=arguments.device,
        output_directory=arguments.output,
        random_seed=arguments.random_seed,
    )


if __name__ == "__main__":
    main()
