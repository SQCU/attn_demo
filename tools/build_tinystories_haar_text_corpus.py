#!/usr/bin/env python
"""Build a config-driven, OCR-legible, multi-aspect Haar text corpus.

Rasterization exists only inside this offline corpus boundary. The persisted
artifact contains dense, self-described Haar coefficients and rendered source
text; runtime sources never decode or tensorize a raster image.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.terminal_host import terminal_host_array  # noqa: E402

from src.data.coefficients import (  # noqa: E402
    CoefficientLayout,
    pack_packed_subbands,
)
from src.data.haar import analyze_single_scanlines  # noqa: E402


STORY_SEPARATOR = "<|endoftext|>"


def _sanitize(text: str) -> str:
    text = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
    )
    printable = "".join(
        character if 32 <= ord(character) < 127 else " "
        for character in text
    )
    return re.sub(r"\s+", " ", printable).strip().lower()


def _stories(path: Path, start: int, count: int) -> tuple[tuple[int, str], ...]:
    selected = []
    story_index = 0
    remainder = ""
    with path.open(encoding="utf-8", errors="replace") as stream:
        while len(selected) < count:
            block = stream.read(1 << 22)
            if not block:
                break
            remainder += block
            while len(selected) < count:
                boundary = remainder.find(STORY_SEPARATOR)
                if boundary < 0:
                    break
                candidate = _sanitize(remainder[:boundary])
                remainder = remainder[boundary + len(STORY_SEPARATOR) :]
                if len(candidate) >= 20:
                    if story_index >= start:
                        selected.append((story_index, candidate))
                    story_index += 1
    return tuple(selected)


def _line_width(draw: ImageDraw.ImageDraw, text: str, font: object) -> float:
    box = draw.textbbox((0, 0), text, font=font)
    return float(box[2] - box[0])


def _layout_text(
    story: str,
    *,
    draw: ImageDraw.ImageDraw,
    font: object,
    maximum_width: int,
    maximum_height: int,
    line_height: int,
) -> tuple[str, ...]:
    lines = []
    current = ""
    for word in story.split():
        candidate = word if not current else f"{current} {word}"
        if _line_width(draw, candidate, font) <= maximum_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
        if (len(lines) + 1) * line_height > maximum_height:
            current = ""
            break
    if current and (len(lines) + 1) * line_height <= maximum_height:
        lines.append(current)
    return tuple(lines)


def _render(
    story: str,
    *,
    height: int,
    width: int,
    font_path: str,
    font_size: int,
    line_spacing_ratio: float,
    margin_fraction: float,
    minimum_margin: int,
    background: tuple[int, int, int],
    foreground: tuple[int, int, int],
) -> tuple[np.ndarray, str, dict[str, object]]:
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, font_size)
    margin = max(minimum_margin, round(min(height, width) * margin_fraction))
    line_height = max(
        font_size + 2,
        round(font_size * line_spacing_ratio),
    )
    lines = _layout_text(
        story,
        draw=draw,
        font=font,
        maximum_width=width - 2 * margin,
        maximum_height=height - 2 * margin,
        line_height=line_height,
    )
    for row, line in enumerate(lines):
        draw.text(
            (margin, margin + row * line_height),
            line,
            font=font,
            fill=foreground,
        )
    rendered_text = " ".join(lines)
    parameters = {
        "height": height,
        "width": width,
        "aspect_ratio_width_over_height": width / height,
        "font_path": font_path,
        "font_size_px": font_size,
        "line_height_px": line_height,
        "margin_px": margin,
        "background_rgb": list(background),
        "foreground_rgb": list(foreground),
        "rendered_characters": len(rendered_text),
        "rendered_lines": len(lines),
    }
    return np.asarray(image), rendered_text, parameters


def _coefficients(
    image: np.ndarray,
    *,
    levels: int,
    cells_per_brick: int,
    scalar_order: str,
    device: torch.device,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width, channels = (int(value) for value in image.shape)
    source = (
        torch.from_numpy(image.copy())
        .to(device=device, dtype=torch.float32)
        .mul_(1.0 / 255.0)
        .view(height * width, channels)
    )
    bands = analyze_single_scanlines(
        lambda start, stop: source[start:stop],
        shape=(height, width),
        levels=levels,
        maximum_points_per_call=height * width,
    )
    layout = CoefficientLayout(
        height=height,
        width=width,
        channels=channels,
        levels=levels,
        cells_per_brick=cells_per_brick,
        transform="haar",
        scalar_order=scalar_order,
    )
    values = terminal_host_array(
        pack_packed_subbands(bands, (layout,)).flatten(),
        dtype=torch.float16,
    )
    return values, (channels, height, width, levels)


def build(configuration_path: Path, device: torch.device) -> Path:
    configuration = json.loads(configuration_path.read_text())
    serialization = configuration["coefficient_serialization"]
    destination = ROOT / str(configuration["destination"])
    destination.mkdir(parents=True, exist_ok=True)
    stories = _stories(
        ROOT / str(configuration["corpus_path"]),
        int(configuration["story_start"]),
        int(configuration["sample_count"]),
    )
    shapes = tuple(
        (int(height), int(width))
        for height, width in configuration["shapes_height_width"]
    )
    fonts = tuple(str(value) for value in configuration["font_paths"])
    sizes = tuple(int(value) for value in configuration["font_sizes_px"])
    backgrounds = tuple(
        tuple(int(channel) for channel in value)
        for value in configuration["background_rgb"]
    )
    foregrounds = tuple(
        tuple(int(channel) for channel in value)
        for value in configuration["foreground_rgb"]
    )
    rng = np.random.default_rng(int(configuration["sampling_seed"]))
    records = []
    for document, (story_index, story) in enumerate(stories):
        height, width = shapes[document % len(shapes)]
        font_path = fonts[int(rng.integers(len(fonts)))]
        font_size = sizes[int(rng.integers(len(sizes)))]
        background = backgrounds[int(rng.integers(len(backgrounds)))]
        foreground = foregrounds[int(rng.integers(len(foregrounds)))]
        image, rendered_text, parameters = _render(
            story,
            height=height,
            width=width,
            font_path=font_path,
            font_size=font_size,
            line_spacing_ratio=float(configuration["line_spacing_ratio"]),
            margin_fraction=float(configuration["margin_fraction"]),
            minimum_margin=int(configuration["minimum_margin_px"]),
            background=background,
            foreground=foreground,
        )
        values, shape = _coefficients(
            image,
            levels=int(serialization["levels"]),
            cells_per_brick=int(serialization["cells_per_brick"]),
            scalar_order=str(serialization["scalar_order"]),
            device=device,
        )
        records.append(
            (
                story_index,
                values,
                shape,
                rendered_text,
                json.dumps(parameters, separators=(",", ":")),
            )
        )
    per_part = int(configuration["documents_per_part"])
    for part, start in enumerate(range(0, len(records), per_part)):
        subset = records[start : start + per_part]
        offsets = [0]
        for _, values, _, _, _ in subset:
            offsets.append(offsets[-1] + values.size)
        path = destination / f"part_{part:05d}.npz"
        np.savez(
            path,
            coefficient_value=np.concatenate(
                tuple(values for _, values, _, _, _ in subset)
            ),
            coefficient_offset=np.asarray(offsets, dtype=np.int64),
            story=np.asarray(
                tuple(story for story, _, _, _, _ in subset),
                dtype=np.int64,
            ),
            rendition=np.zeros(len(subset), dtype=np.int32),
            pshape=np.asarray(
                tuple(shape for _, _, shape, _, _ in subset),
                dtype=np.int32,
            ),
            rendered_text=np.asarray(
                tuple(text for _, _, _, text, _ in subset)
            ),
            render_parameters_json=np.asarray(
                tuple(parameters for _, _, _, _, parameters in subset)
            ),
            transform=np.asarray(serialization["transform"]),
            ordering=np.asarray(serialization["ordering"]),
            scalar_order=np.asarray(serialization["scalar_order"]),
            cells_per_brick=np.asarray(
                serialization["cells_per_brick"],
                dtype=np.int32,
            ),
            build_configuration=np.asarray(str(configuration_path)),
        )
        print(path, len(subset), offsets[-1], flush=True)
    return destination


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--configuration",
        type=Path,
        default=ROOT / "configs/tinystories_haar_legible_multiaspect_build.json",
    )
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    print(
        build(
            arguments.configuration.expanduser().resolve(),
            torch.device(arguments.device),
        )
    )


if __name__ == "__main__":
    main()
