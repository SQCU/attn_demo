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


class MetricComparisonSeries(NamedTuple):
    title: str
    x_label: str
    x_values: tuple[float, ...]
    primary_values: tuple[float, ...]
    reference_values: tuple[float, ...]
    primary_observed_x: tuple[float, ...]
    primary_observed_values: tuple[float, ...]
    reference_observed_x: tuple[float, ...]
    reference_observed_values: tuple[float, ...]
    primary_label: str
    reference_label: str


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


def _comparison_bounds(
    series: MetricComparisonSeries,
) -> tuple[float, float, float, float]:
    finite = []
    for values in (
        series.primary_values,
        series.reference_values,
        series.primary_observed_values,
        series.reference_observed_values,
    ):
        for value in values:
            match math.isfinite(value):
                case True:
                    finite.append(value)
                case False:
                    pass
    match tuple(finite):
        case ():
            y_minimum, y_maximum = 0.0, 1.0
        case retained:
            y_minimum, y_maximum = min(retained), max(retained)
    return (
        min(series.x_values),
        max(series.x_values),
        y_minimum,
        y_maximum,
    )


def _draw_comparison_panel(
    draw: ImageDraw.ImageDraw,
    series: MetricComparisonSeries,
    panel_origin: tuple[int, int],
    panel_size: tuple[int, int],
) -> None:
    bounds = _comparison_bounds(series)
    primary = _series_points(
        series.x_values,
        series.primary_values,
        bounds,
        panel_origin,
        panel_size,
    )
    reference = _series_points(
        series.x_values,
        series.reference_values,
        bounds,
        panel_origin,
        panel_size,
    )
    primary_observed = _series_points(
        series.primary_observed_x,
        series.primary_observed_values,
        bounds,
        panel_origin,
        panel_size,
    )
    reference_observed = _series_points(
        series.reference_observed_x,
        series.reference_observed_values,
        bounds,
        panel_origin,
        panel_size,
    )
    for coordinates, color in (
        (primary, (100, 190, 255)),
        (reference, (255, 180, 70)),
    ):
        match len(coordinates) > 1:
            case True:
                draw.line(coordinates, fill=color, width=3)
            case False:
                pass
    for coordinates, color in (
        (primary_observed, (220, 245, 255)),
        (reference_observed, (255, 225, 175)),
    ):
        for coordinate in coordinates:
            draw.ellipse(
                (
                    coordinate[0] - 4,
                    coordinate[1] - 4,
                    coordinate[0] + 4,
                    coordinate[1] + 4,
                ),
                fill=color,
            )
    draw.text(
        (panel_origin[0] + 12, panel_origin[1] + 8),
        series.title,
        fill=(240, 240, 240),
    )
    draw.text(
        (panel_origin[0] + 12, panel_origin[1] + 24),
        f"blue {series.primary_label} | orange {series.reference_label}",
        fill=(180, 180, 180),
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


def write_metric_comparison_grid(
    path: str | Path,
    series: Sequence[MetricComparisonSeries],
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
        _draw_comparison_panel(
            draw,
            item,
            (column * layout.panel_width, 42 + row * layout.panel_height),
            (layout.panel_width, layout.panel_height),
        )
    pending = output.with_name(f".{output.stem}.pending{output.suffix}")
    image.save(pending)
    pending.replace(output)
    return output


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
    pending = output.with_name(f".{output.stem}.pending{output.suffix}")
    image.save(pending)
    pending.replace(output)
    return output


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


def _metric_video_coordinates(
    series: Sequence[MetricSeries],
) -> tuple[float, ...]:
    match tuple(series):
        case ():
            raise ValueError("a metric-grid video requires at least one series")
        case retained:
            frame_count = max(len(item.x_values) for item in retained)
            x_minimum = min(min(item.x_values) for item in retained)
            x_maximum = max(max(item.x_values) for item in retained)
    match frame_count:
        case 0:
            raise ValueError("a metric-grid video requires nonempty coordinates")
        case 1:
            return (x_maximum,)
        case _:
            return tuple(
                x_minimum
                + frame * (x_maximum - x_minimum) / (frame_count - 1)
                for frame in range(frame_count)
            )


def _metric_terminal_index(series: MetricSeries, coordinate: float) -> int:
    preceding = []
    for index, value in enumerate(series.x_values):
        match value <= coordinate:
            case True:
                preceding.append(index)
            case False:
                pass
    match tuple(preceding):
        case ():
            return 0
        case (*_, terminal):
            return terminal


def write_metric_grid_video(
    path: str | Path,
    series: Sequence[MetricSeries],
    layout: MetricFigureLayout,
    *,
    heading: str,
    rate: int,
) -> Path:
    """Animate one cursor through every series in one bounded metric grid."""

    output = Path(path)
    width = layout.columns * layout.panel_width
    height = 42 + layout.rows * layout.panel_height
    size = max(width, height)
    sink = open_video_sink(output, size, rate)
    for coordinate in _metric_video_coordinates(series):
        image = Image.new("RGB", (size, size), (14, 14, 18))
        draw = ImageDraw.Draw(image)
        draw.text((12, 12), heading, fill=(255, 255, 255))
        for index, item in enumerate(series):
            row, column = divmod(index, layout.columns)
            _draw_metric_panel(
                draw,
                item,
                (
                    column * layout.panel_width,
                    42 + row * layout.panel_height,
                ),
                (layout.panel_width, layout.panel_height),
                terminal_index=_metric_terminal_index(item, coordinate),
            )
        frame = torch.frombuffer(
            bytearray(image.tobytes()),
            dtype=torch.uint8,
        ).reshape(size, size, 3).to(torch.float32) / 255.0
        sink.write_frame(frame)
    sink.close()
    return output


__all__ = [
    "MetricComparisonSeries",
    "MetricFigureLayout",
    "MetricSeries",
    "metric_figure_layout_from_mapping",
    "write_metric_comparison_grid",
    "write_metric_grid",
    "write_metric_grid_video",
    "write_metric_plot",
]
