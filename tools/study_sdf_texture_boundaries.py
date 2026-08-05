"""Render inductive examples for texture-boundary geometry metrics.

This is a terminal metric-space demonstration.  It does not feed images back
into a codec.  The examples hold global colour statistics nearly fixed while
changing where local texture is supported, making the distinction between a
raw edge cloud and the boundary of a textured region directly visible.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.sdf_svg_metrics import analyze_image_geometry  # noqa: E402


def _texture(mask: np.ndarray, period: int) -> np.ndarray:
    height, width = mask.shape
    yy, xx = np.mgrid[:height, :width]
    image = np.full((height, width, 3), 0.5, dtype=np.float32)
    pattern = (((xx // period + yy // period) & 1) * 2 - 1).astype(
        np.float32
    )
    image[mask] += 0.22 * pattern[mask, None]
    return image


def _oriented_texture(
    shape: tuple[int, int],
    period: int,
    *,
    swap: bool = False,
    vertical_everywhere: bool = False,
) -> np.ndarray:
    height, width = shape
    yy, xx = np.mgrid[:height, :width]
    vertical = (((xx // period) & 1) * 2 - 1).astype(np.float32)
    horizontal = (((yy // period) & 1) * 2 - 1).astype(np.float32)
    left_pattern, right_pattern = (
        (horizontal, vertical) if swap else (vertical, horizontal)
    )
    pattern = np.where(xx < width // 2, left_pattern, right_pattern)
    if vertical_everywhere:
        pattern = vertical
    image = np.full((height, width, 3), 0.5, dtype=np.float32)
    image += 0.22 * pattern[..., None]
    return image


def _image_tile(values: np.ndarray, side: int, label: str) -> Image.Image:
    pixels = np.rint(np.clip(values, 0.0, 1.0) * 255.0).astype(np.uint8)
    tile = Image.fromarray(pixels, mode="RGB").resize(
        (side, side),
        Image.Resampling.NEAREST,
    )
    ImageDraw.Draw(tile).rectangle((0, 0, side, 18), fill=(8, 8, 10))
    ImageDraw.Draw(tile).text((5, 4), label, fill=(245, 245, 245))
    return tile


def _sdf_tile(values: np.ndarray, side: int, label: str) -> Image.Image:
    sdf = np.asarray(values, dtype=np.float32)
    magnitude = np.clip(np.abs(sdf) * 8.0, 0.0, 1.0)
    negative = sdf < 0.0
    pixels = np.empty((*sdf.shape, 3), dtype=np.float32)
    pixels[..., 0] = np.where(negative, 0.15, 0.15 + 0.85 * magnitude)
    pixels[..., 1] = 0.12 + 0.25 * (1.0 - magnitude)
    pixels[..., 2] = np.where(negative, 0.15 + 0.85 * magnitude, 0.15)
    tile = _image_tile(pixels, side, label)
    return tile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--side", type=int, default=192)
    args = parser.parse_args()

    height = width = 128
    _, xx = np.mgrid[:height, :width]
    right = xx >= width // 2
    left = ~right
    full = np.ones((height, width), dtype=bool)
    support_target = _texture(right, 2)
    structure_target = _oriented_texture((height, width), 2)
    examples = (
        ("support identity", support_target, support_target),
        (
            "support aligned period 8",
            support_target,
            _texture(right, 8),
        ),
        (
            "support aligned period 32",
            support_target,
            _texture(right, 32),
        ),
        ("support shifted period 8", support_target, _texture(left, 8)),
        ("support monochrome", support_target, np.full_like(support_target, 0.5)),
        ("support texture everywhere", support_target, _texture(full, 8)),
        ("structure identity", structure_target, structure_target),
        (
            "structure aligned period 8",
            structure_target,
            _oriented_texture((height, width), 8),
        ),
        (
            "structure aligned period 16",
            structure_target,
            _oriented_texture((height, width), 16),
        ),
        (
            "structure swapped",
            structure_target,
            _oriented_texture((height, width), 8, swap=True),
        ),
        (
            "structure erased",
            structure_target,
            _oriented_texture(
                (height, width),
                8,
                vertical_everywhere=True,
            ),
        ),
        (
            "structure monochrome",
            structure_target,
            np.full_like(structure_target, 0.5),
        ),
    )

    rows = []
    report = []
    for name, target, reconstruction in examples:
        geometry = analyze_image_geometry(
            reconstruction,
            target,
            level_fractions=(0.2, 0.4, 0.6, 0.8),
            texture_radii=(1, 2, 4, 8),
            directions=16,
            eps=1e-8,
        )
        boundary = geometry.representative_boundary_slice()
        texture = geometry.representative_texture_slice()
        texture_envelope = geometry.representative_texture_envelope_slice()
        texture_region = geometry.representative_texture_region_slice()
        texture_partition = geometry.representative_texture_partition_slice()
        texture_structure = geometry.representative_texture_structure_slice()
        statistics = geometry.statistics
        report.append(
            {
                "example": name,
                "absolute_sdf_svg_transport": statistics[
                    "sdf_svg_transport_distance"
                ],
                "raw_edge_sdf_svg_transport": statistics[
                    "boundary_sdf_svg_transport_distance"
                ],
                "texture_support_sdf_svg_transport": statistics[
                    "texture_sdf_svg_transport_distance"
                ],
                "texture_envelope_sdf_svg_transport": statistics[
                    "texture_envelope_sdf_svg_transport_distance"
                ],
                "texture_region_sdf_svg_transport": statistics[
                    "texture_region_sdf_svg_transport_distance"
                ],
                "texture_partition_sdf_svg_transport": statistics[
                    "texture_partition_sdf_svg_transport_distance"
                ],
                "texture_structure_sdf_svg_transport": statistics[
                    "texture_structure_sdf_svg_transport_distance"
                ],
            }
        )
        rows.append(
            (
                name,
                statistics,
                (
                    _image_tile(target, args.side, "target"),
                    _image_tile(reconstruction, args.side, "reconstruction"),
                    _sdf_tile(
                        boundary.target_sdf,
                        args.side,
                        "target raw-edge SDF",
                    ),
                    _sdf_tile(
                        boundary.reconstruction_sdf,
                        args.side,
                        "recon raw-edge SDF",
                    ),
                    _sdf_tile(
                        texture.target_sdf,
                        args.side,
                        "target texture-support SDF",
                    ),
                    _sdf_tile(
                        texture.reconstruction_sdf,
                        args.side,
                        "recon texture-support SDF",
                    ),
                    _sdf_tile(
                        texture_envelope.target_sdf,
                        args.side,
                        "target texture-envelope SDF",
                    ),
                    _sdf_tile(
                        texture_envelope.reconstruction_sdf,
                        args.side,
                        "recon texture-envelope SDF",
                    ),
                    _sdf_tile(
                        texture_region.target_sdf,
                        args.side,
                        "target texture-region SDF",
                    ),
                    _sdf_tile(
                        texture_region.reconstruction_sdf,
                        args.side,
                        "recon texture-region SDF",
                    ),
                    _sdf_tile(
                        texture_partition.target_sdf,
                        args.side,
                        "target adaptive partition SDF",
                    ),
                    _sdf_tile(
                        texture_partition.reconstruction_sdf,
                        args.side,
                        "recon adaptive partition SDF",
                    ),
                    _sdf_tile(
                        texture_structure.target_sdf,
                        args.side,
                        "target texture-structure SDF",
                    ),
                    _sdf_tile(
                        texture_structure.reconstruction_sdf,
                        args.side,
                        "recon texture-structure SDF",
                    ),
                ),
            )
        )

    label_width = 240
    columns = max(len(tiles) for _, _, tiles in rows)
    canvas = Image.new(
        "RGB",
        (label_width + columns * args.side, len(rows) * args.side),
        (8, 8, 10),
    )
    draw = ImageDraw.Draw(canvas)
    for row_index, (name, statistics, tiles) in enumerate(rows):
        top = row_index * args.side
        draw.multiline_text(
            (8, top + 12),
            (
                f"{name}\n"
                f"absolute {statistics['sdf_svg_transport_distance']:.4f}\n"
                "raw edge "
                f"{statistics['boundary_sdf_svg_transport_distance']:.4f}\n"
                "texture support "
                f"{statistics['texture_sdf_svg_transport_distance']:.4f}\n"
                "texture envelope "
                f"{statistics['texture_envelope_sdf_svg_transport_distance']:.4f}"
                "\ntexture region "
                f"{statistics['texture_region_sdf_svg_transport_distance']:.4f}"
                "\ntexture partition "
                f"{statistics['texture_partition_sdf_svg_transport_distance']:.4f}"
                "\ntexture structure "
                f"{statistics['texture_structure_sdf_svg_transport_distance']:.4f}"
            ),
            fill=(245, 245, 245),
            spacing=5,
        )
        for column, tile in enumerate(tiles):
            canvas.paste(tile, (label_width + column * args.side, top))

    destination = Path(args.out)
    destination.mkdir(parents=True, exist_ok=True)
    canvas.save(destination / "texture_boundary_parser_study.png")
    (destination / "texture_boundary_parser_study.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
