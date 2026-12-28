"""Shared bounded figures for retained metric series."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw

from src.artifact_publication import publish_file_atomic


class MetricFigureLayout(NamedTuple):
    columns: int
    rows: int
    panel_width: int
    panel_height: int


class MetricSeries(NamedTuple):
    title: str
    x_label: str
    x_values: tuple[float, ...]
    center_values: tuple[float, ...]
    lower_values: tuple[float, ...] | None
    upper_values: tuple[float, ...] | None


def metric_figure_layout_from_mapping(
    values: Mapping[str, object],
) -> MetricFigureLayout:
    match values:
        case {
            "columns": int() as columns,
            "rows": int() as rows,
            "panel_width": int() as panel_width,
            "panel_height": int() as panel_height,
        }:
            return MetricFigureLayout(
                columns,
                rows,
                panel_width,
                panel_height,
            )
        case malformed:
            raise TypeError(f"unsupported metric figure layout {malformed!r}")


def _finite_values(series: MetricSeries) -> tuple[float, ...]:
    finite = []
    for values in (
        series.center_values,
        series.lower_values,
        series.upper_values,
    ):
        match values:
            case None:
                pass
            case _:
                for value in values:
                    match math.isfinite(value):
                        case True:
                            finite.append(value)
                        case False:
                            pass
    match finite:
        case []:
            return (0.0, 1.0)
        case _:
            return tuple(finite)


def _series_bounds(series: MetricSeries) -> tuple[float, float, float, float]:
    finite = _finite_values(series)
    x_minimum = min(series.x_values)
    x_maximum = max(series.x_values)
    y_minimum = min(finite)
    y_maximum = max(finite)
    return (
        x_minimum,
        x_maximum,
        y_minimum,
        y_maximum,
    )


def _series_points(
    x_values: Sequence[float],
    y_values: Sequence[float],
    bounds: tuple[float, float, float, float],
    panel_origin: tuple[int, int],
    panel_size: tuple[int, int],
) -> tuple[tuple[float, float], ...]:
    x_minimum, x_maximum, y_minimum, y_maximum = bounds
    origin_x, origin_y = panel_origin
    width, height = panel_size
    x_span = max(x_maximum - x_minimum, 1.0e-12)
    y_span = max(y_maximum - y_minimum, 1.0e-12)
    points = []
    for x, y in zip(x_values, y_values):
        match math.isfinite(y):
            case True:
                points.append(
                    (
                        origin_x
                        + 42
                        + (x - x_minimum) * (width - 62) / x_span,
                        origin_y
                        + height
                        - 32
                        - (y - y_minimum) * (height - 72) / y_span,
                    )
                )
            case False:
                pass
    return tuple(points)


def _draw_metric_panel(
    draw: ImageDraw.ImageDraw,
    series: MetricSeries,
    panel_origin: tuple[int, int],
    panel_size: tuple[int, int],
    *,
    terminal_index: int | None,
) -> None:
    bounds = _series_bounds(series)
    center = _series_points(
        series.x_values,
        series.center_values,
        bounds,
        panel_origin,
        panel_size,
    )
    match (series.lower_values, series.upper_values):
        case (tuple() as lower_values, tuple() as upper_values):
            lower = _series_points(
                series.x_values,
                lower_values,
                bounds,
                panel_origin,
                panel_size,
            )
            upper = _series_points(
                series.x_values,
                upper_values,
                bounds,
                panel_origin,
                panel_size,
            )
            polygon = (*upper, *reversed(lower))
            match len(polygon) >= 4:
                case True:
                    draw.polygon(polygon, fill=(42, 72, 96))
                case False:
                    pass
        case (None, None):
            pass
        case values:
            raise TypeError(f"incomplete metric interval {values!r}")
    match len(center) > 1:
        case True:
            draw.line(center, fill=(100, 190, 255), width=3)
        case False:
            pass
    for coordinate in center:
        draw.ellipse(
            (
                coordinate[0] - 2,
                coordinate[1] - 2,
                coordinate[0] + 2,
                coordinate[1] + 2,
            ),
            fill=(230, 245, 255),
        )
    match terminal_index:
        case None:
            pass
        case int() as index:
            match index > 0:
                case True:
                    draw.line(
                        center[: index + 1],
                        fill=(255, 180, 70),
                        width=4,
                    )
                case False:
                    pass
            cursor_x = center[index][0]
            draw.line(
                (
                    (cursor_x, panel_origin[1] + 24),
                    (cursor_x, panel_origin[1] + panel_size[1] - 26),
                ),
                fill=(255, 180, 70),
                width=2,
            )
    draw.text(
        (panel_origin[0] + 12, panel_origin[1] + 8),
        series.title,
        fill=(240, 240, 240),
    )
    x_minimum, x_maximum, y_minimum, y_maximum = bounds
    draw.text(
        (panel_origin[0] + 12, panel_origin[1] + panel_size[1] - 20),
        (
            f"{series.x_label} {x_minimum:.5g}..{x_maximum:.5g}; "
            f"value {y_minimum:.5g}..{y_maximum:.5g}"
        ),
        fill=(180, 180, 180),
    )


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    points: tuple[tuple[float, float], ...],
    fill: tuple[int, int, int],
    *,
    width: int = 2,
) -> None:
    for position in range(0, len(points) - 1, 2):
        draw.line((points[position], points[position + 1]), fill=fill, width=width)


def write_png_atomic(path: str | Path, image: Image.Image) -> Path:
    output = Path(path)
    publish_file_atomic(
        output,
        lambda stream: image.save(stream, format="PNG"),
    )
    return output


def write_paired_line_figure(
    path: str | Path,
    series: Sequence[
        tuple[
            Sequence[float | int],
            Sequence[float | int],
            tuple[int, int, int],
        ]
    ],
    *,
    heading: str,
    size: tuple[int, int] = (640, 360),
    margins: tuple[int, int, int, int] = (48, 30, 20, 40),
) -> Path:
    """Render solid reference and dashed comparison lines on one shared panel."""

    width, height = size
    left_margin, top_margin, right_margin, bottom_margin = margins
    left, top = left_margin, top_margin
    right, bottom = width - right_margin, height - bottom_margin
    image = Image.new("RGB", (width, height), (14, 14, 18))
    draw = ImageDraw.Draw(image)
    draw.line(((left, top), (left, bottom), (right, bottom)), fill=(190, 190, 190))
    draw.text((left, 8), heading, fill=(240, 240, 240))
    maximum = max(
        (
            float(value)
            for solid, dashed, _ in series
            for value in (*solid, *dashed)
        ),
        default=0.0,
    )
    maximum = max(maximum, 1.0e-12)
    for solid, dashed, color in series:
        count = max(len(solid) - 1, 1)
        solid_points = tuple(
            (
                left + index * (right - left) / count,
                bottom - float(value) * (bottom - top) / maximum,
            )
            for index, value in enumerate(solid)
        )
        dashed_points = tuple(
            (
                left + index * (right - left) / count,
                bottom - float(value) * (bottom - top) / maximum,
            )
            for index, value in enumerate(dashed)
        )
        draw.line(solid_points, fill=color, width=3)
        draw_dashed_line(draw, dashed_points, color)
    return write_png_atomic(path, image)


def write_metric_grid(
    path: str | Path,
    series: Sequence[MetricSeries],
    layout: MetricFigureLayout,
    *,
    heading: str,
) -> Path:
    output = Path(path)
    width = layout.columns * layout.panel_width
    height = 42 + layout.rows * layout.panel_height
    image = Image.new("RGB", (width, height), (14, 14, 18))
    draw = ImageDraw.Draw(image)
    draw.text((12, 12), heading, fill=(255, 255, 255))
    for index, item in enumerate(series):
        row, column = divmod(index, layout.columns)
        _draw_metric_panel(
            draw,
            item,
            (column * layout.panel_width, 42 + row * layout.panel_height),
            (layout.panel_width, layout.panel_height),
            terminal_index=None,
        )
    return write_png_atomic(output, image)


__all__ = [
    "MetricFigureLayout",
    "MetricSeries",
    "draw_dashed_line",
    "metric_figure_layout_from_mapping",
    "write_metric_grid",
    "write_paired_line_figure",
    "write_png_atomic",
]
