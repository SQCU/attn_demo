#!/usr/bin/env python
"""Select coefficient-native TinyStories pages whose source text is OCR-visible."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys

from PIL import Image, ImageDraw
import tiktoken
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_experiment import load_configuration  # noqa: E402
from codec.text_ocr_metrics import (  # noqa: E402
    normalized_text,
    ocr,
    sequence_recovery,
    terminal_image,
    word_support,
)
from src.data import open_spectral_autoencoding_data_module  # noqa: E402
from src.data.export import export_array  # noqa: E402


REPORT_FORMAT = "tinystories_ocr_reference_selection_v1"


def _fit(image: Image.Image, width: int, height: int) -> Image.Image:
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


def _write_viewer(
    path: Path,
    selected: list[dict[str, object]],
    images: dict[int, Image.Image],
) -> None:
    columns = 4
    tile_width = 420
    image_height = 260
    text_height = 150
    rows = math.ceil(len(selected) / columns)
    canvas = Image.new(
        "RGB",
        (columns * tile_width, rows * (image_height + text_height)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for index, item in enumerate(selected):
        x = (index % columns) * tile_width
        y = (index // columns) * (image_height + text_height)
        key = int(item["sample_key"])
        canvas.paste(_fit(images[key], tile_width, image_height), (x, y))
        description = (
            f"key={key} shape={item['shape']} "
            f"source recovery={item['source_bpe_recovery']:.3f} "
            f"word support={item['source_word_support']:.3f}\n"
            f"OCR: {str(item['reference_ocr_text'])[:180]}"
        )
        draw.multiline_text(
            (x + 6, y + image_height + 6),
            description,
            fill="#20242b",
            spacing=3,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def select(config_path: Path, device_name: str) -> Path:
    configuration = load_configuration(config_path.expanduser().resolve())
    text = configuration["text_rate_evaluation"]
    selection = configuration["text_rate_reference_selection"]
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    model = configuration["model"]
    data_configuration = dict(configuration["data"])
    if "data_configuration" in text:
        data_configuration["configuration"] = str(
            text["data_configuration"]
        )
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=model,
        data_configuration=data_configuration,
        device=device,
        model_dtype=getattr(torch, str(model["dtype"])),
    )
    tokenizer = tiktoken.get_encoding(str(text["text_tokenizer"]))
    executable = str(text["tesseract_executable"])
    page_segmentation_mode = int(text["page_segmentation_mode"])
    timeout_seconds = float(text["ocr_timeout_seconds"])
    start = int(selection["candidate_sample_key_start"])
    count = int(selection["candidate_count"])
    batch_size = int(selection["preparation_batch_size"])
    workers = int(selection["ocr_workers"])
    minimum_recovery = float(selection["minimum_source_bpe_recovery"])
    output = ROOT / str(selection["output_directory"])
    output.mkdir(parents=True, exist_ok=True)

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch_start in range(start, start + count, batch_size):
            keys = tuple(
                range(
                    batch_start,
                    min(batch_start + batch_size, start + count),
                )
            )
            _encoder_tensors, training_context = data_module.prepare(keys)
            references = training_context["target"]
            prepared = []
            for document, key in enumerate(keys):
                reference = references.document(document)
                image = terminal_image(
                    export_array(reference.bricks, reference.layout)
                )
                source_text = normalized_text(
                    str(reference.source_parameters.text)
                )
                prepared.append((key, reference, image, source_text))
            recognized = tuple(
                pool.map(
                    lambda item: ocr(
                        item[2],
                        executable=executable,
                        page_segmentation_mode=page_segmentation_mode,
                        timeout_seconds=timeout_seconds,
                    ),
                    prepared,
                )
            )
            for (key, reference, image, source_text), recognized_text in zip(
                prepared,
                recognized,
            ):
                source_bpe = tokenizer.encode(source_text)
                recognized_bpe = tokenizer.encode(recognized_text)
                results.append(
                    {
                        "sample_key": key,
                        "shape": [
                            reference.layout.height,
                            reference.layout.width,
                        ],
                        "source_bpe_tokens": len(source_bpe),
                        "reference_ocr_bpe_tokens": len(recognized_bpe),
                        "source_bpe_recovery": sequence_recovery(
                            source_bpe,
                            recognized_bpe,
                        ),
                        "source_word_support": word_support(
                            source_text,
                            recognized_text,
                        ),
                        "source_text": source_text,
                        "reference_ocr_text": recognized_text,
                    }
                )

    qualifying = sorted(
        (
            item
            for item in results
            if float(item["source_bpe_recovery"]) >= minimum_recovery
        ),
        key=lambda item: (
            float(item["source_bpe_recovery"]),
            float(item["source_word_support"]),
            int(item["reference_ocr_bpe_tokens"]),
        ),
        reverse=True,
    )
    selected = qualifying[: int(selection["selected_count"])]
    selected_keys = [int(item["sample_key"]) for item in selected]
    selected_images = {}
    _selected_encoder_tensors, selected_context = data_module.prepare(
        tuple(selected_keys)
    )
    selected_references = selected_context["target"]
    for document, key in enumerate(selected_keys):
        reference = selected_references.document(document)
        selected_images[key] = terminal_image(
            export_array(reference.bricks, reference.layout)
        )
    report = {
        "format": REPORT_FORMAT,
        "configuration": configuration["name"],
        "candidate_sample_key_start": start,
        "candidate_count": count,
        "minimum_source_bpe_recovery": minimum_recovery,
        "qualifying_count": len(qualifying),
        "selected_sample_keys": selected_keys,
        "selected": selected,
        "candidates": results,
        "viewer": "selected_reference_pages.png",
    }
    report_path = output / "reference_manifest.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    _write_viewer(
        output / "selected_reference_pages.png",
        selected,
        selected_images,
    )
    print(
        json.dumps(
            {
                "candidate_count": count,
                "qualifying_count": len(qualifying),
                "selected_sample_keys": selected_keys,
            },
            indent=2,
        )
    )
    print(report_path)
    return report_path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    select(arguments.config, arguments.device)


if __name__ == "__main__":
    main()
