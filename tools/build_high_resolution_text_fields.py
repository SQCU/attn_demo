#!/usr/bin/env python
"""Build sparse high-resolution text fields with spectral stress backgrounds.

Rasterization is confined to this offline archive boundary.  Output parts are
self-describing Haar coefficient documents consumed by the ordinary
``tinystories_fields`` source; no trainer or model sees raster tensors.
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import dragonviews  # noqa: E402
from src.data.image_serialization import (  # noqa: E402
    CELL_MAJOR_COEFFICIENT_ARCHIVE_FORMAT,
)
from src.terminal_host import terminal_host_array  # noqa: E402
from tools.build_tinystories_haar_text_corpus import (  # noqa: E402
    _coefficients,
    _layout_text,
    _stories,
)


def _checkerboard(
    height: int,
    width: int,
    *,
    angle: float,
    cycles: float,
    colors: tuple[tuple[int, int, int], tuple[int, int, int]],
) -> np.ndarray:
    rows, columns = np.indices((height, width), dtype=np.float32)
    x = (columns + 0.5) / width - 0.5
    y = (rows + 0.5) / height - 0.5
    cosine = math.cos(angle)
    sine = math.sin(angle)
    u = cycles * (cosine * x - sine * y)
    v = cycles * (sine * x + cosine * y)
    phase = (np.floor(u) + np.floor(v)).astype(np.int64) & 1
    palette = np.asarray(colors, dtype=np.float32)
    return palette[phase]


def _dragon_background(
    sheets,
    parameters: torch.Tensor,
    height: int,
    width: int,
    *,
    device: torch.device,
    maximum_points_per_call: int,
) -> np.ndarray:
    pieces = []
    total = height * width
    for start in range(0, total, maximum_points_per_call):
        stop = min(total, start + maximum_points_per_call)
        ordinals = torch.arange(start, stop, device=device)
        columns = ordinals.remainder(width).to(torch.float32)
        rows = torch.div(ordinals, width, rounding_mode="floor").to(
            torch.float32
        )
        xy = torch.stack(
            (
                -1.0 + 2.0 * columns / (width - 1),
                -1.0 + 2.0 * rows / (height - 1),
            ),
            dim=-1,
        )
        xy = dragonviews.project_view_plane(
            xy,
            height=height,
            width=width,
        )
        pieces.append(
            dragonviews.sample_at(
                sheets,
                parameters,
                xy.unsqueeze(0),
                device,
            )[0].transpose(0, 1)
        )
    return terminal_host_array(
        torch.cat(tuple(pieces))
        .clamp(0.0, 1.0)
        .mul(255.0)
        .to(torch.uint8)
    ).reshape(height, width, 3)


def _sparse_text_mask(
    story: str,
    *,
    height: int,
    width: int,
    font_path: str,
    font_size: int,
    line_spacing_ratio: float,
    margin_fraction: float,
    minimum_margin: int,
    block_count: int,
    rng: np.random.Generator,
) -> tuple[Image.Image, str, list[list[int]]]:
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    font = ImageFont.truetype(font_path, font_size)
    margin = max(minimum_margin, round(min(height, width) * margin_fraction))
    line_height = max(font_size + 2, round(font_size * line_spacing_ratio))
    block_width = max(font_size * 8, (width - 2 * margin) // block_count)
    candidate_lines = _layout_text(
        story,
        draw=draw,
        font=font,
        maximum_width=block_width,
        maximum_height=max(line_height, height // 3),
        line_height=line_height,
    )
    per_block = max(1, len(candidate_lines) // block_count)
    rendered = []
    boxes = []
    cursor = 0
    for block in range(block_count):
        lines = candidate_lines[cursor : cursor + per_block]
        cursor += len(lines)
        if not lines:
            continue
        text_width = max(
            draw.textbbox((0, 0), line, font=font)[2] for line in lines
        )
        text_height = line_height * len(lines)
        maximum_x = max(margin, width - margin - text_width)
        maximum_y = max(margin, height - margin - text_height)
        x = int(rng.integers(margin, maximum_x + 1))
        y = int(rng.integers(margin, maximum_y + 1))
        for row, line in enumerate(lines):
            draw.text((x, y + row * line_height), line, font=font, fill=255)
            rendered.append(line)
        boxes.append([x, y, x + text_width, y + text_height])
    return mask, " ".join(rendered), boxes


def _shift_mask(
    mask: Image.Image,
    dx: float,
    dy: float,
) -> np.ndarray:
    shifted = mask.transform(
        mask.size,
        Image.Transform.AFFINE,
        (1.0, 0.0, -dx, 0.0, 1.0, -dy),
        resample=Image.Resampling.BICUBIC,
    )
    return np.asarray(shifted, dtype=np.float32) * (1.0 / 255.0)


def _composite_chromatic_text(
    background: np.ndarray,
    mask: Image.Image,
    foreground: tuple[int, int, int],
    *,
    delay_pixels: float,
    delay_angle: float,
    contrast: float,
) -> np.ndarray:
    direction = np.asarray(
        (math.cos(delay_angle), math.sin(delay_angle)),
        dtype=np.float32,
    )
    offsets = (-delay_pixels, 0.0, delay_pixels)
    image = background.astype(np.float32) * (1.0 / 255.0)
    foreground_array = np.asarray(foreground, dtype=np.float32) * (
        1.0 / 255.0
    )
    for channel, offset in enumerate(offsets):
        alpha = _shift_mask(
            mask,
            float(direction[0] * offset),
            float(direction[1] * offset),
        )
        alpha = np.clip(alpha * contrast, 0.0, 1.0)
        image[..., channel] = (
            image[..., channel] * (1.0 - alpha)
            + foreground_array[channel] * alpha
        )
    return np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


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
    font_sizes = tuple(int(value) for value in configuration["font_sizes_px"])
    background_styles = tuple(configuration["background_styles"])
    solid_colors = tuple(
        tuple(int(channel) for channel in color)
        for color in configuration["solid_background_rgb"]
    )
    checker_colors = tuple(
        tuple(int(channel) for channel in color)
        for color in configuration["checkerboard_rgb"]
    )
    foregrounds = tuple(
        tuple(int(channel) for channel in color)
        for color in configuration["foreground_rgb"]
    )
    seed = int(configuration["sampling_seed"])
    rng = np.random.default_rng(seed)
    dragon_configuration = configuration["dragon_background"]
    dragon_sheets = dragonviews.sheet_pool(
        int(dragon_configuration["mesh_pool_size"]),
        int(dragon_configuration["mesh_seed"]),
        device,
        crinkle_res=int(dragon_configuration["crinkle_resolution"]),
        dtype=torch.float32,
    )
    dragon_parameters = dragonviews.draw_params(
        len(stories),
        len(dragon_sheets),
        seed,
    ).to(device)

    records = []
    for document, (story_index, story) in enumerate(stories):
        height, width = shapes[document % len(shapes)]
        style = str(background_styles[document % len(background_styles)])
        if style == "solid":
            background = np.empty((height, width, 3), dtype=np.uint8)
            background[...] = solid_colors[
                int(rng.integers(len(solid_colors)))
            ]
        elif style == "checkerboard":
            background = _checkerboard(
                height,
                width,
                angle=float(rng.uniform(0.0, math.pi)),
                cycles=float(rng.choice(configuration["checkerboard_cycles"])),
                colors=checker_colors,
            )
        else:
            background = _dragon_background(
                dragon_sheets,
                dragon_parameters[document : document + 1],
                height,
                width,
                device=device,
                maximum_points_per_call=int(
                    dragon_configuration["maximum_points_per_call"]
                ),
            )
        font_path = fonts[int(rng.integers(len(fonts)))]
        font_size = font_sizes[int(rng.integers(len(font_sizes)))]
        mask, rendered_text, boxes = _sparse_text_mask(
            story,
            height=height,
            width=width,
            font_path=font_path,
            font_size=font_size,
            line_spacing_ratio=float(configuration["line_spacing_ratio"]),
            margin_fraction=float(configuration["margin_fraction"]),
            minimum_margin=int(configuration["minimum_margin_px"]),
            block_count=int(rng.choice(configuration["text_block_counts"])),
            rng=rng,
        )
        delay = float(rng.choice(configuration["chromatic_delay_pixels"]))
        delay_angle = float(rng.uniform(0.0, 2.0 * math.pi))
        foreground = foregrounds[int(rng.integers(len(foregrounds)))]
        image = _composite_chromatic_text(
            background,
            mask,
            foreground,
            delay_pixels=delay,
            delay_angle=delay_angle,
            contrast=float(configuration["chromatic_contrast"]),
        )
        values, shape = _coefficients(
            image,
            levels=int(serialization["levels"]),
            cells_per_brick=int(serialization["cells_per_brick"]),
            device=device,
        )
        parameters = {
            "height": height,
            "width": width,
            "background_style": style,
            "font_path": font_path,
            "font_size_px": font_size,
            "text_boxes_xyxy": boxes,
            "foreground_rgb": list(foreground),
            "chromatic_delay_pixels": delay,
            "chromatic_delay_angle_radians": delay_angle,
            "chromatic_contrast": float(configuration["chromatic_contrast"]),
        }
        records.append(
            (
                story_index,
                document,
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
        for _, _, values, _, _, _ in subset:
            offsets.append(offsets[-1] + values.size)
        path = destination / f"part_{part:05d}.npz"
        np.savez(
            path,
            coefficient_value=np.concatenate(
                tuple(values for _, _, values, _, _, _ in subset)
            ),
            coefficient_offset=np.asarray(offsets, dtype=np.int64),
            story=np.asarray(
                tuple(story for story, _, _, _, _, _ in subset),
                dtype=np.int64,
            ),
            rendition=np.asarray(
                tuple(rendition for _, rendition, _, _, _, _ in subset),
                dtype=np.int32,
            ),
            pshape=np.asarray(
                tuple(shape for _, _, _, shape, _, _ in subset),
                dtype=np.int32,
            ),
            rendered_text=np.asarray(
                tuple(text for _, _, _, _, text, _ in subset)
            ),
            render_parameters_json=np.asarray(
                tuple(parameters for _, _, _, _, _, parameters in subset)
            ),
            transform=np.asarray(serialization["transform"]),
            ordering=np.asarray(serialization["ordering"]),
            scalar_order=np.asarray(CELL_MAJOR_COEFFICIENT_ARCHIVE_FORMAT),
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
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    print(build(arguments.configuration.resolve(), torch.device(arguments.device)))


if __name__ == "__main__":
    main()
