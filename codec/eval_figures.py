"""Rendered evidence for colour and SDF/SVG codec evaluation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

from codec.covariance_metrics import ReconstructionCovariance
from codec.sdf_svg_metrics import ImageGeometry


_CHANNEL_COLOURS = (
    (255, 80, 80),
    (80, 235, 110),
    (90, 130, 255),
)


def _as_hwc(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("figure images must have rank three")
    if values.shape[0] == 3:
        values = np.moveaxis(values, 0, -1)
    if values.shape[-1] != 3:
        raise ValueError("figure images must have three channels")
    return np.clip(values, 0.0, 1.0)


def _letterbox(image: np.ndarray, side: int) -> tuple[Image.Image, tuple[int, int, int, int]]:
    source = Image.fromarray(np.round(_as_hwc(image) * 255.0).astype(np.uint8))
    scale = min(side / source.width, side / source.height)
    width = max(1, round(source.width * scale))
    height = max(1, round(source.height * scale))
    source = source.resize((width, height), Image.Resampling.NEAREST)
    tile = Image.new("RGB", (side, side), (14, 14, 16))
    left = (side - width) // 2
    top = (side - height) // 2
    tile.paste(source, (left, top))
    return tile, (left, top, width, height)


def _label(tile: Image.Image, text: str) -> None:
    draw = ImageDraw.Draw(tile)
    box = draw.textbbox((0, 0), text)
    width = box[2] - box[0]
    draw.rectangle((0, 0, min(tile.width, width + 8), 17), fill=(0, 0, 0))
    draw.text((4, 3), text, fill=(238, 238, 238))


def _histogram_panel(
    target: np.ndarray,
    reconstruction: np.ndarray,
    side: int,
    *,
    bins: int = 64,
) -> Image.Image:
    target = _as_hwc(target)
    reconstruction = _as_hwc(reconstruction)
    tile = Image.new("RGB", (side, side), (14, 14, 16))
    draw = ImageDraw.Draw(tile)
    margin = 16
    plot_left = margin
    plot_top = 23
    plot_right = side - 8
    plot_bottom = side - 15
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=(110,) * 3)
    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=(110,) * 3)
    paired = []
    for channel in range(3):
        target_histogram = np.histogram(
            target[..., channel],
            bins=bins,
            range=(0.0, 1.0),
            density=False,
        )[0].astype(np.float64)
        reconstruction_histogram = np.histogram(
            reconstruction[..., channel],
            bins=bins,
            range=(0.0, 1.0),
            density=False,
        )[0].astype(np.float64)
        target_histogram /= max(1.0, target_histogram.sum())
        reconstruction_histogram /= max(1.0, reconstruction_histogram.sum())
        paired.append((target_histogram, reconstruction_histogram))
    maximum = max(
        1e-12,
        max(float(histogram.max()) for pair in paired for histogram in pair),
    )

    def points(histogram: np.ndarray) -> list[tuple[float, float]]:
        return [
            (
                plot_left + index * (plot_right - plot_left) / (bins - 1),
                plot_bottom - value * (plot_bottom - plot_top) / maximum,
            )
            for index, value in enumerate(histogram)
        ]

    for colour, (target_histogram, reconstruction_histogram) in zip(
        _CHANNEL_COLOURS,
        paired,
    ):
        draw.line(points(target_histogram), fill=colour, width=2)
        reconstruction_points = points(reconstruction_histogram)
        for index in range(0, len(reconstruction_points) - 1, 2):
            draw.line(
                (
                    reconstruction_points[index],
                    reconstruction_points[index + 1],
                ),
                fill=tuple(max(0, component - 65) for component in colour),
                width=1,
            )
    _label(tile, "RGB hist: target solid / recon dashed")
    return tile


def _sdf_panel(sdf: np.ndarray, side: int, label: str) -> Image.Image:
    values = np.asarray(sdf, dtype=np.float32)
    magnitude = np.clip(np.abs(values) * 8.0, 0.0, 1.0)
    negative = values < 0.0
    pixels = np.empty((*values.shape, 3), dtype=np.float32)
    pixels[..., 0] = np.where(negative, 0.15, 0.15 + 0.85 * magnitude)
    pixels[..., 1] = 0.12 + 0.25 * (1.0 - magnitude)
    pixels[..., 2] = np.where(negative, 0.15 + 0.85 * magnitude, 0.15)
    tile, _ = _letterbox(pixels, side)
    _label(tile, label)
    return tile


def _covariance_panel(
    covariance: np.ndarray,
    side: int,
    label: str,
) -> Image.Image:
    values = np.asarray(covariance, dtype=np.float32)
    magnitude = np.clip(np.abs(values), 0.0, 1.0)
    positive = values >= 0.0
    pixels = np.empty((*values.shape, 3), dtype=np.float32)
    pixels[..., 0] = 0.08 + np.where(positive, 0.92 * magnitude, 0.0)
    pixels[..., 1] = 0.08 + 0.16 * (1.0 - magnitude)
    pixels[..., 2] = 0.08 + np.where(positive, 0.0, 0.92 * magnitude)
    tile, _ = _letterbox(pixels, side)
    _label(tile, label)
    return tile


def _contour_panel(
    target: np.ndarray,
    geometry: ImageGeometry,
    covariance: ReconstructionCovariance,
    side: int,
    *,
    boundary: bool = False,
    texture: bool = False,
    texture_envelope: bool = False,
    texture_region: bool = False,
    texture_partition: bool = False,
    texture_structure: bool = False,
) -> Image.Image:
    tile, placement = _letterbox(target, side)
    overlay = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    left, top, width, height = placement
    scale_x = width / geometry.width
    scale_y = height / geometry.height
    if texture_structure:
        representative = geometry.representative_texture_structure_slice()
    elif texture_partition:
        representative = geometry.representative_texture_partition_slice()
    elif texture_region:
        representative = geometry.representative_texture_region_slice()
    elif texture_envelope:
        representative = geometry.representative_texture_envelope_slice()
    elif texture:
        representative = geometry.representative_texture_slice()
    elif boundary:
        representative = geometry.representative_boundary_slice()
    else:
        representative = geometry.representative_slice()

    def draw_segments(segments: np.ndarray, colour: tuple[int, int, int, int]) -> None:
        for first, second in segments:
            draw.line(
                (
                    left + first[0] * scale_x,
                    top + first[1] * scale_y,
                    left + second[0] * scale_x,
                    top + second[1] * scale_y,
                ),
                fill=colour,
                width=2,
            )

    draw_segments(representative.target_segments, (40, 255, 255, 245))
    draw_segments(representative.reconstruction_segments, (255, 45, 255, 245))
    tile = Image.alpha_composite(tile.convert("RGBA"), overlay).convert("RGB")
    prefix = (
        "texture structure "
        if texture_structure
        else "texture partition "
        if texture_partition
        else "texture region "
        if texture_region
        else "texture envelope "
        if texture_envelope
        else "texture "
        if texture
        else "boundary "
        if boundary
        else ""
    )
    _label(tile, f"{prefix}SDF->SVG: target cyan / recon magenta")
    return tile


def write_evidence_png(
    destination: str | Path,
    *,
    target: np.ndarray,
    reconstruction: np.ndarray,
    geometry: ImageGeometry,
    covariance: ReconstructionCovariance,
    color_histogram_w1: float,
    budget: int,
    checkpoint_step: int,
    conditional_color_support_gate_margin: float | None = None,
    context: str | None = None,
    side: int = 256,
) -> None:
    """Write a self-qualifying raster, histogram, SDF, and contour figure."""
    if side < 128:
        raise ValueError("evidence tiles must be at least 128 pixels")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    target_tile, _ = _letterbox(target, side)
    reconstruction_tile, _ = _letterbox(reconstruction, side)
    _label(target_tile, "input")
    _label(reconstruction_tile, "reconstruction")
    representative = geometry.representative_slice()
    boundary = geometry.representative_boundary_slice()
    texture = geometry.representative_texture_slice()
    texture_envelope = geometry.representative_texture_envelope_slice()
    texture_region = geometry.representative_texture_region_slice()
    texture_partition = geometry.representative_texture_partition_slice()
    texture_structure = geometry.representative_texture_structure_slice()
    panels = (
        target_tile,
        reconstruction_tile,
        _histogram_panel(target, reconstruction, side),
        _sdf_panel(representative.target_sdf, side, "target signed distance"),
        _sdf_panel(
            representative.reconstruction_sdf,
            side,
            "reconstruction signed distance",
        ),
        _contour_panel(target, geometry, covariance, side),
        _sdf_panel(
            boundary.target_sdf,
            side,
            "target normalized colour-boundary SDF",
        ),
        _sdf_panel(
            boundary.reconstruction_sdf,
            side,
            "reconstruction normalized colour-boundary SDF",
        ),
        _contour_panel(
            target,
            geometry,
            covariance,
            side,
            boundary=True,
        ),
        _sdf_panel(
            texture.target_sdf,
            side,
            "target multiscale texture-support SDF",
        ),
        _sdf_panel(
            texture.reconstruction_sdf,
            side,
            "reconstruction multiscale texture-support SDF",
        ),
        _contour_panel(
            target,
            geometry,
            covariance,
            side,
            texture=True,
        ),
        _sdf_panel(
            texture_envelope.target_sdf,
            side,
            "target carrier-scale-invariant texture-envelope SDF",
        ),
        _sdf_panel(
            texture_envelope.reconstruction_sdf,
            side,
            "reconstruction carrier-scale-invariant texture-envelope SDF",
        ),
        _contour_panel(
            target,
            geometry,
            covariance,
            side,
            texture_envelope=True,
        ),
        _sdf_panel(
            texture_region.target_sdf,
            side,
            "target carrier-tolerant texture-region SDF",
        ),
        _sdf_panel(
            texture_region.reconstruction_sdf,
            side,
            "reconstruction carrier-tolerant texture-region SDF",
        ),
        _contour_panel(
            target,
            geometry,
            covariance,
            side,
            texture_region=True,
        ),
        _sdf_panel(
            texture_partition.target_sdf,
            side,
            "target adaptive texture-partition SDF",
        ),
        _sdf_panel(
            texture_partition.reconstruction_sdf,
            side,
            "reconstruction adaptive texture-partition SDF",
        ),
        _contour_panel(
            target,
            geometry,
            covariance,
            side,
            texture_partition=True,
        ),
        _sdf_panel(
            texture_structure.target_sdf,
            side,
            "target coarse texture-structure SDF",
        ),
        _sdf_panel(
            texture_structure.reconstruction_sdf,
            side,
            "reconstruction coarse texture-structure SDF",
        ),
        _contour_panel(
            target,
            geometry,
            covariance,
            side,
            texture_structure=True,
        ),
        _covariance_panel(
            covariance.reconstruction.normalized_covariance,
            side,
            (
                "recon covariance "
                f"d0={covariance.reconstruction.distance_monochrome:.4f} "
                f"dN={covariance.reconstruction.distance_unit_gaussian:.4f}"
            ),
        ),
        _covariance_panel(
            covariance.absolute_error.normalized_covariance,
            side,
            (
                "|error| covariance "
                f"d0={covariance.absolute_error.distance_monochrome:.4f} "
                f"dN={covariance.absolute_error.distance_unit_gaussian:.4f}"
            ),
        ),
    )
    header_height = 30
    columns = min(6, len(panels))
    rows = math.ceil(len(panels) / columns)
    canvas = Image.new(
        "RGB",
        (columns * side, header_height + rows * side),
        (9, 9, 11),
    )
    for index, panel in enumerate(panels):
        row, column = divmod(index, columns)
        canvas.paste(
            panel,
            (column * side, header_height + row * side),
        )
    draw = ImageDraw.Draw(canvas)
    identity = (
        context
        if context is not None
        else f"step={checkpoint_step}  tokens={budget}"
    )
    draw.text(
        (7, 8),
        (
            f"{identity}  "
            f"hist-W1={color_histogram_w1:.5f}  "
            + (
                "support-gate="
                f"{conditional_color_support_gate_margin:+.5f}  "
                if conditional_color_support_gate_margin is not None
                else ""
            )
            + "SDF/SVG transport="
            f"{geometry.statistics['sdf_svg_transport_distance']:.5f}"
            + "  boundary-SDF/SVG="
            f"{geometry.statistics['boundary_sdf_svg_transport_distance']:.5f}"
            + "  texture-SDF/SVG="
            f"{geometry.statistics['texture_sdf_svg_transport_distance']:.5f}"
            + "  texture-envelope-SDF/SVG="
            f"{geometry.statistics['texture_envelope_sdf_svg_transport_distance']:.5f}"
            + "  texture-region-SDF/SVG="
            f"{geometry.statistics['texture_region_sdf_svg_transport_distance']:.5f}"
            + "  texture-partition-SDF/SVG="
            f"{geometry.statistics['texture_partition_sdf_svg_transport_distance']:.5f}"
            + "  texture-structure-SDF/SVG="
            f"{geometry.statistics['texture_structure_sdf_svg_transport_distance']:.5f}"
        ),
        fill=(245, 245, 245),
    )
    canvas.save(destination)


def write_trajectory_montage(
    destination: str | Path,
    rows: Iterable[tuple[str, str | Path]],
) -> None:
    """Stack checkpoint evidence panels into one optimization trajectory."""
    loaded = []
    for label, path in rows:
        image = Image.open(path).convert("RGB")
        loaded.append((label, image))
    if not loaded:
        raise ValueError("a trajectory montage needs at least one evidence row")
    label_width = 140
    row_height = max(image.height for _, image in loaded)
    width = label_width + max(image.width for _, image in loaded)
    canvas = Image.new("RGB", (width, row_height * len(loaded)), (8, 8, 10))
    draw = ImageDraw.Draw(canvas)
    for row, (label, image) in enumerate(loaded):
        top = row * row_height
        canvas.paste(image, (label_width, top))
        draw.multiline_text((8, top + 12), label, fill=(240, 240, 240), spacing=4)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
