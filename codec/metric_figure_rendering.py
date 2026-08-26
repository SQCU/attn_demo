"""Shared bounded figures for retained metric series."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw
import torch

from src.data.video_export import open_video_sink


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
    image.save(output)
    return output


def write_metric_grid_pages(
    output_directory: str | Path,
    stem: str,
    heading: str,
    series: Sequence[MetricSeries],
    layout: MetricFigureLayout,
) -> tuple[Path, ...]:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    page_capacity = layout.columns * layout.rows
    paths = []
    for begin in range(0, len(series), page_capacity):
        page_index = begin // page_capacity + 1
        path = output / f"{stem}_{page_index:03d}.png"
        paths.append(
            write_metric_grid(
                path,
                series[begin : begin + page_capacity],
                layout,
                heading=f"{heading} | page {page_index}",
            )
        )
    return tuple(paths)


def write_metric_plot(
    path: str | Path,
    values: Sequence[float | int],
    *,
    title: str,
) -> Path:
    layout = MetricFigureLayout(1, 1, 960, 320)
    series = MetricSeries(
        title,
        "index",
        tuple(float(index) for index in range(len(values))),
        tuple(float(value) for value in values),
        None,
        None,
    )
    return write_metric_grid(path, (series,), layout, heading=title)


def write_metric_video(
    path: str | Path,
    values: Sequence[float | int],
    *,
    title: str,
    rate: int,
    x_values: Sequence[float | int] | None = None,
    x_label: str = "index",
) -> Path:
    output = Path(path)
    size = 512
    match x_values:
        case None:
            coordinates = tuple(float(index) for index in range(len(values)))
        case _:
            coordinates = tuple(float(value) for value in x_values)
    series = MetricSeries(
        title,
        x_label,
        coordinates,
        tuple(float(value) for value in values),
        None,
        None,
    )
    sink = open_video_sink(output, size, rate)
    for terminal in range(len(values)):
        image = Image.new("RGB", (size, size), (14, 14, 18))
        draw = ImageDraw.Draw(image)
        _draw_metric_panel(
            draw,
            series,
            (0, 0),
            (size, size),
            terminal_index=terminal,
        )
        frame = torch.frombuffer(
            bytearray(image.tobytes()),
            dtype=torch.uint8,
        ).reshape(size, size, 3).to(torch.float32) / 255.0
        sink.write_frame(frame)
    sink.close()
    return output


__all__ = [
    "MetricFigureLayout",
    "MetricSeries",
    "metric_figure_layout_from_mapping",
    "write_metric_grid",
    "write_metric_grid_pages",
    "write_metric_plot",
    "write_metric_video",
]
