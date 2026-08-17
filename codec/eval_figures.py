"""Rendered evidence for colour and SDF/SVG codec evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

from src.data.covariance_metrics import ReconstructionCovariance


_CHANNEL_COLOURS = (
    (255, 80, 80),
    (80, 235, 110),
    (90, 130, 255),
)

# ``write_evidence_png`` reserves this many pixels above its panel row; every
# panel is one ``side`` by ``side`` tile pasted at ``(panel * side, header)``.
_EVIDENCE_HEADER_HEIGHT = 30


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


def _absolute_error_panel(
    target: np.ndarray,
    reconstruction: np.ndarray,
    side: int,
) -> Image.Image:
    error = np.abs(_as_hwc(target) - _as_hwc(reconstruction))
    tile, _ = _letterbox(np.clip(4.0 * error, 0.0, 1.0), side)
    _label(tile, f"4x |input-reconstruction| mean={error.mean():.4f}")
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


def write_evidence_png(
    destination: str | Path,
    *,
    target: np.ndarray,
    reconstruction: np.ndarray,
    covariance: ReconstructionCovariance,
    color_histogram_w1: float,
    geometry_transport_distance: float,
    budget: int,
    checkpoint_step: int,
    conditional_color_support_gate_margin: float | None = None,
    context: str | None = None,
    side: int = 256,
) -> None:
    """Write the six panels needed to decide whether reconstruction exists."""
    if side < 128:
        raise ValueError("evidence tiles must be at least 128 pixels")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    target_tile, _ = _letterbox(target, side)
    reconstruction_tile, _ = _letterbox(reconstruction, side)
    _label(target_tile, "input")
    _label(reconstruction_tile, "reconstruction")
    panels = (
        target_tile,
        reconstruction_tile,
        _histogram_panel(target, reconstruction, side),
        _absolute_error_panel(target, reconstruction, side),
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
    header_height = _EVIDENCE_HEADER_HEIGHT
    columns = len(panels)
    rows = 1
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
            f"{geometry_transport_distance:.5f}  "
            + "recon-var="
            f"{covariance.reconstruction.spatial_variance:.5f}  "
            + "|error|-var="
            f"{covariance.absolute_error.spatial_variance:.5f}"
        ),
        fill=(245, 245, 245),
    )
    canvas.save(destination)


def write_contour_svg(
    destination: str | Path,
    *,
    width: int,
    height: int,
    target_segments: np.ndarray,
    reconstruction_segments: np.ndarray,
    title: str,
) -> None:
    """Write contours selected by explicit statistical coordinates."""

    def path(values: np.ndarray) -> str:
        coordinates = np.rint(values).astype(np.int32, copy=False)
        return " ".join(
            f"M{first[0]} {first[1]}L{second[0]} {second[1]}"
            for first, second in coordinates
        )

    view_width = 2 * width
    rows = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {view_width} {height + 20}" '
            'shape-rendering="geometricPrecision">'
        ),
        f"<title>{title}</title>",
        f'<rect width="{view_width}" height="{height + 20}" fill="#111"/>',
        '<text x="4" y="14" fill="#8ff" font-size="11">target</text>',
        (
            f'<text x="{width + 4}" y="14" fill="#f8f" '
            'font-size="11">reconstruction</text>'
        ),
        '<g transform="translate(0 20)">',
    ]
    if len(target_segments):
        rows.append(
            '<path d="'
            + path(target_segments)
            + '" fill="none" stroke="#55ffff" stroke-width="0.7"/>'
        )
    rows.extend(("</g>", f'<g transform="translate({width} 20)">'))
    if len(reconstruction_segments):
        rows.append(
            '<path d="'
            + path(reconstruction_segments)
            + '" fill="none" stroke="#ff55ff" stroke-width="0.7"/>'
        )
    rows.extend(("</g>", "</svg>"))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(rows) + "\n")


def evidence_panel_box(
    panel_index: int,
    side: int,
) -> tuple[int, int, int, int]:
    """Exact pixel box of one panel inside a ``write_evidence_png`` strip.

    Panel 0 is the input tile and panel 1 the reconstruction tile; both are
    ``side`` by ``side`` and sit below the ``_EVIDENCE_HEADER_HEIGHT`` text
    band, exactly as pasted by :func:`write_evidence_png`.
    """

    return (
        panel_index * side,
        _EVIDENCE_HEADER_HEIGHT,
        (panel_index + 1) * side,
        _EVIDENCE_HEADER_HEIGHT + side,
    )


def _crop_evidence_panel(
    path: str | Path,
    panel_index: int,
    side: int,
) -> Image.Image:
    with Image.open(path) as strip:
        return strip.convert("RGB").crop(evidence_panel_box(panel_index, side))


def write_route_comparison_strip(
    destination: str | Path,
    *,
    input_evidence_png: str | Path,
    evidence_side: int,
    header_lines: Sequence[str],
    columns: Sequence[Mapping[str, object]],
) -> None:
    """Compose input plus per-route-mode reconstructions from existing strips.

    Every reconstruction column is cropped from an already rendered
    ``write_evidence_png`` strip (panel 1); the input column is panel 0 of the
    reference strip. Each column carries its own provenance header lines
    (route mode, draw, sampled epsilon, realized tokens and tokens-per-pixel).
    """

    tiles = [_crop_evidence_panel(input_evidence_png, 0, evidence_side)]
    tile_headers: list[tuple[str, ...]] = [("input",)]
    for column in columns:
        tiles.append(
            _crop_evidence_panel(
                column["evidence_png"],
                1,
                evidence_side,
            )
        )
        tile_headers.append(
            tuple(str(line) for line in column["header_lines"])
        )
    header_height = 10 + 13 * max(1, len(header_lines))
    column_band_height = 48
    canvas = Image.new(
        "RGB",
        (
            len(tiles) * evidence_side,
            header_height + column_band_height + evidence_side,
        ),
        (9, 9, 11),
    )
    draw = ImageDraw.Draw(canvas)
    draw.multiline_text(
        (7, 5),
        "\n".join(header_lines),
        fill=(245, 245, 245),
        spacing=3,
    )
    for index, (tile, lines) in enumerate(zip(tiles, tile_headers)):
        draw.multiline_text(
            (index * evidence_side + 6, header_height + 4),
            "\n".join(lines),
            fill=(228, 228, 234),
            spacing=2,
        )
        canvas.paste(
            tile,
            (index * evidence_side, header_height + column_band_height),
        )
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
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
