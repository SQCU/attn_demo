"""Rendered evidence for colour and SDF/SVG codec evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

from src.data.covariance_metrics import ReconstructionCovariance
from src.data.sdf_svg_metrics import ImageGeometry
from src.data.sparse_document_viewer import (
    compact_rectangular_morton_coordinates,
)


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
            f"{geometry.statistics['sdf_svg_transport_distance']:.5f}  "
            + "recon-var="
            f"{covariance.reconstruction.spatial_variance:.5f}  "
            + "|error|-var="
            f"{covariance.absolute_error.spatial_variance:.5f}"
        ),
        fill=(245, 245, 245),
    )
    canvas.save(destination)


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


_ROUTE_DIFF_PALETTE = np.array(
    (
        (0, 0, 0),  # background (unused: zero alpha)
        (0, 0, 0),  # matched admitted brick (zero alpha)
        (255, 64, 88),  # false admit: in sampled route, not in GT tree
        (84, 140, 255),  # false prune: in GT tree, missing from route
    ),
    dtype=np.uint8,
)


def write_route_tree_diff_png(
    destination: str | Path,
    *,
    target: np.ndarray,
    geometry: Sequence[int],
    decoded_ordinals_by_scale: Sequence[np.ndarray],
    target_ordinals_by_scale: Sequence[np.ndarray],
    header_lines: Sequence[str],
    side: int = 256,
) -> list[dict[str, int]]:
    """Render per-scale brick masks of false-admit and false-prune routing.

    Each tile overlays only errors in that scale's compact Morton brick plane:
    red bricks were admitted by the sampled route but absent from the ground-
    truth tree, and blue bricks are ground-truth rows the sampled route pruned.
    Correctly matched bricks remain transparent. Returns per-scale matched /
    false-admit / false-prune brick counts.
    """

    height, width, levels, cells_per_brick = (
        int(value) for value in tuple(geometry)[:4]
    )
    input_tile, _ = _letterbox(target, side)
    _label(input_tile, "input")
    tiles = [input_tile]
    dimmed = np.clip(_as_hwc(target) * 0.4, 0.0, 1.0)
    summaries = []
    for scale in range(len(target_ordinals_by_scale)):
        exponent = levels if scale <= 1 else levels - scale + 1
        span = 1 << max(exponent, 0)
        plane_height = (height + span - 1) // span
        plane_width = (width + span - 1) // span
        decoded = np.unique(
            np.asarray(decoded_ordinals_by_scale[scale], dtype=np.int64)
        )
        expected = np.unique(
            np.asarray(target_ordinals_by_scale[scale], dtype=np.int64)
        )
        matched = np.intersect1d(decoded, expected)
        false_admit = np.setdiff1d(decoded, expected)
        false_prune = np.setdiff1d(expected, decoded)
        classes = np.zeros((plane_height, plane_width), dtype=np.uint8)
        for value, ordinals in (
            (1, matched),
            (2, false_admit),
            (3, false_prune),
        ):
            if ordinals.size == 0:
                continue
            cell_ranks = (
                ordinals[:, None] * cells_per_brick
                + np.arange(cells_per_brick, dtype=np.int64)[None, :]
            ).reshape(-1)
            cell_ranks = cell_ranks[cell_ranks < plane_height * plane_width]
            if cell_ranks.size == 0:
                continue
            rows, columns = compact_rectangular_morton_coordinates(
                cell_ranks,
                plane_height,
                plane_width,
            )
            classes[rows, columns] = value
        tile, (left, top, region_width, region_height) = _letterbox(
            dimmed,
            side,
        )
        mask = Image.fromarray(_ROUTE_DIFF_PALETTE[classes]).resize(
            (region_width, region_height),
            Image.Resampling.NEAREST,
        )
        alpha = Image.fromarray(
            (classes > 1).astype(np.uint8) * 200
        ).resize(
            (region_width, region_height),
            Image.Resampling.NEAREST,
        )
        tile.paste(mask, (left, top), alpha)
        _label(
            tile,
            (
                f"s{scale} admit+{false_admit.size} "
                f"prune-{false_prune.size} ok={matched.size}"
            ),
        )
        tiles.append(tile)
        summaries.append(
            {
                "scale": scale,
                "matched_bricks": int(matched.size),
                "false_admit_bricks": int(false_admit.size),
                "false_prune_bricks": int(false_prune.size),
            }
        )
    header_height = 10 + 13 * max(1, len(header_lines))
    canvas = Image.new(
        "RGB",
        (len(tiles) * side, header_height + side),
        (9, 9, 11),
    )
    draw = ImageDraw.Draw(canvas)
    draw.multiline_text(
        (7, 5),
        "\n".join(header_lines),
        fill=(245, 245, 245),
        spacing=3,
    )
    for index, tile in enumerate(tiles):
        canvas.paste(tile, (index * side, header_height))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return summaries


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
