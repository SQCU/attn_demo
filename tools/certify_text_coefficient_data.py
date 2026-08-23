#!/usr/bin/env python
"""Certify exact text recovery through the configured coefficient data path."""

from argparse import ArgumentParser
from collections.abc import Mapping
import json
import math
from pathlib import Path
import sys
from typing import cast

import numpy as np
from PIL import Image, ImageDraw
import tiktoken
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.text_ocr_metrics import (  # noqa: E402
    normalized_text,
    ocr,
    sequence_recovery,
    terminal_image,
)
from src.data import (  # noqa: E402
    CoefficientBatch,
    SpectralDecoderGeometry,
    open_spectral_autoencoding_data_module,
)
from src.data.export import (  # noqa: E402
    export_array,
    export_morton_chunk_prefix_arrays,
)


def _merge(base: Mapping[str, object], override: Mapping[str, object]):
    merged = dict(base)
    for name, value in override.items():
        previous = merged.get(name)
        if name == "data" and isinstance(value, Mapping) and "source" in value:
            merged[name] = value
        elif isinstance(previous, Mapping) and isinstance(value, Mapping):
            merged[name] = _merge(previous, value)
        else:
            merged[name] = value
    return merged


def _configuration(path: Path) -> dict[str, object]:
    values = json.loads(path.read_text())
    experiment = values.pop("experiment_configuration", None)
    if experiment is not None:
        values = _merge(_configuration(ROOT / str(experiment)), values)
    model_path = values.pop("model_configuration", None)
    if model_path is not None:
        model = dict(json.loads((ROOT / str(model_path)).read_text())["model"])
        model.update(values.get("model", {}))
        values["model"] = model
    return values


def _ocr(
    array: np.ndarray,
    source_tokens: list[int],
    tokenizer: object,
    values: Mapping[str, object],
) -> tuple[dict[str, object], Image.Image]:
    image = terminal_image(array)
    text = ocr(
        image,
        executable=str(values["tesseract_executable"]),
        page_segmentation_mode=int(values["page_segmentation_mode"]),
        timeout_seconds=float(values["ocr_timeout_seconds"]),
    )
    tokens = tokenizer.encode(text)
    return (
        {
            "ocr_text": text,
            "ocr_bpe_tokens": len(tokens),
            "source_bpe_recovery": sequence_recovery(source_tokens, tokens),
        },
        image,
    )


def _earliest(rows: dict[int, dict[str, object]], threshold: float):
    return next(
        (
            budget
            for budget in sorted(rows)
            if float(rows[budget]["source_bpe_recovery"]) >= threshold
        ),
        None,
    )


def _fit(image: Image.Image, width: int, height: int) -> Image.Image:
    scale = min(width / image.width, height / image.height)
    fitted = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (width, height), "#10141a")
    canvas.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
    return canvas


def _write_evidence(
    path: Path,
    *,
    reference: Image.Image,
    scale_rows: list[tuple[int, int, dict[str, object], Image.Image]],
    rate_rows: list[tuple[int, int, dict[str, object], Image.Image]],
) -> None:
    panels = [("full exact coefficient document", reference)]
    panels.extend(
        (
            f"depth {depth} · {budget} rows · OCR {row['source_bpe_recovery']:.2f}",
            image,
        )
        for depth, budget, row, image in scale_rows
    )
    panels.extend(
        (
            (
                f"requested {requested}, effective {effective} · "
                f"OCR {row['source_bpe_recovery']:.2f}"
            ),
            image,
        )
        for requested, effective, row, image in rate_rows
    )
    columns = 3
    width = 360
    image_height = 250
    caption_height = 44
    canvas = Image.new(
        "RGB",
        (
            columns * width,
            math.ceil(len(panels) / columns) * (image_height + caption_height),
        ),
        "#090c11",
    )
    draw = ImageDraw.Draw(canvas)
    for index, (caption, image) in enumerate(panels):
        x = (index % columns) * width
        y = (index // columns) * (image_height + caption_height)
        canvas.paste(_fit(image, width, image_height), (x, y))
        draw.text((x + 7, y + image_height + 7), caption, fill="#edf3fb")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def certify(configuration_path: Path) -> Path:
    configuration = _configuration(configuration_path)
    values = configuration["text_data_certification"]
    output = ROOT / str(values["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=configuration["model"],
        data_configuration=configuration["data"],
        device=torch.device("cpu"),
        model_dtype=torch.float32,
    )
    tokenizer = tiktoken.get_encoding(
        str(configuration["text_rate_evaluation"]["text_tokenizer"])
    )
    thresholds = tuple(float(value) for value in values["recovery_thresholds"])
    evidence_keys = set(int(value) for value in values["evidence_sample_keys"])
    documents = []
    for completed, sample_key in enumerate(values["sample_keys"], start=1):
        encoder_tensors, training_context = data_module.prepare(
            (int(sample_key),)
        )
        target = cast(CoefficientBatch, training_context["target"])
        geometry = cast(
            SpectralDecoderGeometry,
            training_context["decoder_geometry"],
        )
        source_text = normalized_text(str(target.source_parameters[0].text))
        source_tokens = tokenizer.encode(source_text)
        counts = tuple(
            int(value)
            for value in encoder_tensors.scale_offsets.diff().tolist()
        )
        boundaries = tuple(np.cumsum(counts).tolist())
        total = boundaries[-1]
        requested = tuple(
            (int(rate), min(int(rate), total))
            for rate in values["requested_vbr_capacities"]
        )
        stride = int(values["prefix_stride"])
        budgets = tuple(
            sorted(
                set(range(0, total + 1, stride))
                | set(boundaries)
                | {effective for _, effective in requested}
                | {total}
            )
        )
        arrays = export_morton_chunk_prefix_arrays(
            scale_values,
            geometry,
            budgets,
        )
        rows = {}
        images = {}
        for budget, array in zip(budgets, arrays):
            rows[budget], images[budget] = _ocr(
                array,
                source_tokens,
                tokenizer,
                values,
            )
        refinements = set()
        for threshold in thresholds:
            crossing = _earliest(rows, threshold)
            if crossing is not None:
                previous = max(
                    (budget for budget in rows if budget < crossing),
                    default=0,
                )
                refinements.update(range(previous + 1, crossing))
        refinements.difference_update(rows)
        if refinements:
            refinement_budgets = tuple(sorted(refinements))
            refinement_arrays = export_morton_chunk_prefix_arrays(
                scale_values,
                geometry,
                refinement_budgets,
            )
            for budget, array in zip(refinement_budgets, refinement_arrays):
                rows[budget], images[budget] = _ocr(
                    array,
                    source_tokens,
                    tokenizer,
                    values,
                )
        document = target.document(0)
        exact_array = export_array(document.bricks, document.layout)
        exact_row, exact_image = _ocr(
            exact_array,
            source_tokens,
            tokenizer,
            values,
        )
        if int(sample_key) in evidence_keys:
            _write_evidence(
                output / f"view_{sample_key:02d}_scale_and_rate.png",
                reference=exact_image,
                scale_rows=[
                    (depth, budget, rows[budget], images[budget])
                    for depth, budget in enumerate(boundaries)
                ],
                rate_rows=[
                    (rate, effective, rows[effective], images[effective])
                    for rate, effective in requested
                ],
            )
        documents.append(
            {
                "sample_key": int(sample_key),
                "shape_height_width": [document.layout.height, document.layout.width],
                "aspect_ratio_width_over_height": document.layout.width / document.layout.height,
                "render_parameters_json": document.source_parameters.render_parameters_json,
                "source_text": source_text,
                "source_bpe_tokens": len(source_tokens),
                "exact_full_document": exact_row,
                "actual_rows_per_scale": list(counts),
                "scale_boundaries": [
                    {
                        "depth": depth,
                        "rows": budget,
                        **rows[budget],
                    }
                    for depth, budget in enumerate(boundaries)
                ],
                "configured_rates": [
                    {
                        "requested_rows": rate,
                        "effective_rows": effective,
                        **rows[effective],
                    }
                    for rate, effective in requested
                ],
                "minimum_rows_by_source_bpe_recovery": {
                    str(threshold): _earliest(rows, threshold)
                    for threshold in thresholds
                },
            }
        )
        print(
            json.dumps(
                {
                    "completed": completed,
                    "sample_key": int(sample_key),
                    "shape": [document.layout.height, document.layout.width],
                    "full_recovery": exact_row["source_bpe_recovery"],
                }
            ),
            flush=True,
        )
    report = {
        "format": "tinystories_haar_multiaspect_data_certification_v1",
        "configuration": str(configuration_path),
        "method": "authoritative source -> model-owned Haar/Morton preparation -> exact coefficient prefixes -> terminal OCR against rendered source text",
        "documents": documents,
        "summary": {
            "document_count": len(documents),
            "shapes": sorted({tuple(document["shape_height_width"]) for document in documents}),
            "full_document_recovery": {
                "minimum": min(document["exact_full_document"]["source_bpe_recovery"] for document in documents),
                "median": float(np.median([document["exact_full_document"]["source_bpe_recovery"] for document in documents])),
                "maximum": max(document["exact_full_document"]["source_bpe_recovery"] for document in documents),
            },
            "minimum_rows_by_threshold": {
                str(threshold): {
                    "minimum": min(document["minimum_rows_by_source_bpe_recovery"][str(threshold)] for document in documents),
                    "median": float(np.median([document["minimum_rows_by_source_bpe_recovery"][str(threshold)] for document in documents])),
                    "maximum": max(document["minimum_rows_by_source_bpe_recovery"][str(threshold)] for document in documents),
                }
                for threshold in thresholds
            },
        },
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2))
    return report_path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--configuration",
        type=Path,
        default=ROOT / "configs/tinystories_haar_multiaspect_data_certification.json",
    )
    arguments = parser.parse_args()
    print(certify(arguments.configuration.expanduser().resolve()))


if __name__ == "__main__":
    main()
