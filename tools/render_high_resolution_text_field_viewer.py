"""Render a compact viewer and support statistics from coefficient archives."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.export import encode_png  # noqa: E402
from src.data.source import open_source, prepare_batch  # noqa: E402


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile-width", type=int, default=640)
    parser.add_argument("--tile-height", type=int, default=400)
    parser.add_argument("--columns", type=int, default=3)
    arguments = parser.parse_args()
    configuration = json.loads(arguments.data_config.read_text())
    source = open_source(
        str(configuration["source"]),
        config=configuration["config"],
        device=torch.device("cpu"),
    )
    documents = prepare_batch(source, range(arguments.count))
    tile_width = arguments.tile_width
    tile_height = arguments.tile_height
    columns = arguments.columns
    rows = (documents.document_count + columns - 1) // columns
    montage = Image.new(
        "RGB",
        (columns * tile_width, rows * (tile_height + 54)),
        (12, 12, 14),
    )
    draw = ImageDraw.Draw(montage)
    records = []
    for index in range(documents.document_count):
        document = documents.document(index)
        image = Image.open(BytesIO(encode_png(
            document.bricks,
            document.layout,
        ))).convert("RGB")
        image.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
        column = index % columns
        row = index // columns
        left = column * tile_width + (tile_width - image.width) // 2
        top = row * (tile_height + 54) + (tile_height - image.height) // 2
        montage.paste(image, (left, top))
        parameters = json.loads(
            document.source_parameters.render_parameters_json
        )
        label = (
            f"{document.layout.width}x{document.layout.height}  "
            f"{parameters['background_style']}  "
            f"delay={parameters['chromatic_delay_pixels']:.2f}px"
        )
        draw.text(
            (column * tile_width + 8, row * (tile_height + 54) + tile_height + 8),
            label,
            fill=(238, 238, 242),
        )
        absolute = document.bricks.float().abs()
        records.append({
            "index": index,
            "height": document.layout.height,
            "width": document.layout.width,
            "coefficient_count": document.bricks.numel(),
            "background_style": parameters["background_style"],
            "chromatic_delay_pixels": parameters[
                "chromatic_delay_pixels"
            ],
            "rendered_characters": len(document.source_parameters.text),
            "coefficient_live_fraction": {
                str(epsilon): float(absolute.gt(epsilon).float().mean())
                for epsilon in (0.0, 1e-4, 1e-3, 1e-2, 5e-2)
            },
        })
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    montage.save(output / "high_resolution_spectral_stress_viewer.png")
    (output / "support_statistics.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )
    print(output)


if __name__ == "__main__":
    main()
