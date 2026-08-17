"""Terminal report and artifact encoding for arrived device measurements."""

from __future__ import annotations

import math
from pathlib import Path
import statistics
from typing import NamedTuple

from PIL import Image, ImageDraw
import torch

from codec.device_evaluation_arrival import DeviceEvaluationArrivals
from codec.device_statistical_program import DeviceStatisticalEvaluation


class DeviceEvaluationReport(NamedTuple):
    report: dict[str, object]
    evidence: list[dict[str, object]]


_CHANNEL_COLOURS = (
    (255, 80, 80),
    (80, 235, 110),
    (90, 130, 255),
)


def _shape_rows(values: tuple[float, ...], rows: int, columns: int):
    return [
        list(values[row * columns : (row + 1) * columns])
        for row in range(rows)
    ]


def _distribution(values: list[float]) -> dict[str, float | int]:
    finite = sorted(value for value in values if math.isfinite(value))
    if not finite:
        return {"count": 0, "undefined_count": len(values)}

    def quantile(fraction: float) -> float:
        position = fraction * (len(finite) - 1)
        lower = int(position)
        upper = min(lower + 1, len(finite) - 1)
        weight = position - lower
        return finite[lower] * (1.0 - weight) + finite[upper] * weight

    median = quantile(0.5)
    return {
        "count": len(finite),
        "undefined_count": len(values) - len(finite),
        "mean": statistics.fmean(finite),
        "median": median,
        "standard_deviation": (
            statistics.pstdev(finite) if len(finite) > 1 else 0.0
        ),
        "median_absolute_deviation": statistics.median(
            abs(value - median) for value in finite
        ),
        "minimum": finite[0],
        "q05": quantile(0.05),
        "q25": quantile(0.25),
        "q75": quantile(0.75),
        "q95": quantile(0.95),
        "maximum": finite[-1],
    }


def _image_from_chw(values: torch.Tensor, height: int, width: int) -> Image.Image:
    pixels = (
        values[:, :height, :width]
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .contiguous()
    )
    return Image.frombytes(
        "RGB",
        (width, height),
        bytes(pixels.untyped_storage()),
    )


def _tile(image: Image.Image, side: int, label: str) -> Image.Image:
    scale = min(side / image.width, side / image.height)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    resized = image.resize((width, height), Image.Resampling.NEAREST)
    tile = Image.new("RGB", (side, side), (14, 14, 16))
    tile.paste(resized, ((side - width) // 2, (side - height) // 2))
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, side, 18), fill=(0, 0, 0))
    draw.text((4, 3), label, fill=(238, 238, 238))
    return tile


def _histogram_tile(
    target: tuple[float, ...],
    reconstruction: tuple[float, ...],
    *,
    bins: int,
    side: int,
) -> Image.Image:
    tile = Image.new("RGB", (side, side), (14, 14, 16))
    draw = ImageDraw.Draw(tile)
    left, top, right, bottom = 16, 23, side - 8, side - 15
    draw.line((left, bottom, right, bottom), fill=(110, 110, 110))
    maximum = max(max(target), max(reconstruction), 1.0e-12)
    for channel, colour in enumerate(_CHANNEL_COLOURS):
        begin = channel * bins
        target_values = target[begin : begin + bins]
        reconstruction_values = reconstruction[begin : begin + bins]

        def points(values: tuple[float, ...]):
            return [
                (
                    left + index * (right - left) / max(bins - 1, 1),
                    bottom - value * (bottom - top) / maximum,
                )
                for index, value in enumerate(values)
            ]

        draw.line(points(target_values), fill=colour, width=2)
        reconstruction_points = points(reconstruction_values)
        for index in range(0, len(reconstruction_points) - 1, 2):
            draw.line(
                (
                    reconstruction_points[index],
                    reconstruction_points[index + 1],
                ),
                fill=tuple(max(0, component - 65) for component in colour),
            )
    draw.rectangle((0, 0, side, 18), fill=(0, 0, 0))
    draw.text(
        (4, 3),
        "RGB hist: target solid / recon dashed",
        fill=(238, 238, 238),
    )
    return tile


def _covariance_tile(
    values: tuple[float, ...],
    *,
    width: int,
    side: int,
    label: str,
) -> Image.Image:
    pixels = bytearray(width * width * 3)
    for index, value in enumerate(values):
        magnitude = min(abs(value), 1.0)
        positive = value >= 0.0
        pixels[3 * index] = round(20 + (235 * magnitude if positive else 0))
        pixels[3 * index + 1] = round(20 + 40 * (1.0 - magnitude))
        pixels[3 * index + 2] = round(20 + (235 * magnitude if not positive else 0))
    return _tile(
        Image.frombytes("RGB", (width, width), bytes(pixels)),
        side,
        label,
    )


def _hull_tile(
    target: tuple[float, ...],
    reconstruction: tuple[float, ...],
    *,
    side: int,
) -> Image.Image:
    tile = Image.new("RGB", (side, side), (14, 14, 16))
    draw = ImageDraw.Draw(tile)
    center = side / 2
    radius = 0.42 * side

    def polygon(values: tuple[float, ...]):
        count = len(values)
        return [
            (
                center
                + radius
                * (0.5 + 0.5 * value)
                * math.cos(2.0 * math.pi * index / count),
                center
                + radius
                * (0.5 + 0.5 * value)
                * math.sin(2.0 * math.pi * index / count),
            )
            for index, value in enumerate(values)
        ]

    target_points = polygon(target)
    reconstruction_points = polygon(reconstruction)
    draw.line((*target_points, target_points[0]), fill=(85, 255, 255), width=2)
    draw.line(
        (*reconstruction_points, reconstruction_points[0]),
        fill=(255, 85, 255),
        width=2,
    )
    draw.rectangle((0, 0, side, 18), fill=(0, 0, 0))
    draw.text((4, 3), "convex support: input cyan / recon magenta", fill=(238,) * 3)
    return tile


def _write_evidence(
    destination: Path,
    *,
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    absolute_error: torch.Tensor,
    height: int,
    width: int,
    target_histogram: tuple[float, ...],
    reconstruction_histogram: tuple[float, ...],
    reconstruction_covariance: tuple[float, ...],
    error_covariance: tuple[float, ...],
    target_hull: tuple[float, ...],
    reconstruction_hull: tuple[float, ...],
    covariance_width: int,
    histogram_bins: int,
    side: int,
    header: str,
) -> None:
    panels = (
        _tile(_image_from_chw(target, height, width), side, "input"),
        _tile(
            _image_from_chw(reconstruction, height, width),
            side,
            "reconstruction",
        ),
        _histogram_tile(
            target_histogram,
            reconstruction_histogram,
            bins=histogram_bins,
            side=side,
        ),
        _tile(
            _image_from_chw(absolute_error.mul(4.0), height, width),
            side,
            "4x |input-reconstruction|",
        ),
        _covariance_tile(
            reconstruction_covariance,
            width=covariance_width,
            side=side,
            label="reconstruction covariance",
        ),
        _covariance_tile(
            error_covariance,
            width=covariance_width,
            side=side,
            label="absolute-error covariance",
        ),
        _hull_tile(target_hull, reconstruction_hull, side=side),
    )
    header_height = 30
    canvas = Image.new(
        "RGB", (len(panels) * side, header_height + side), (9, 9, 11)
    )
    for index, panel in enumerate(panels):
        canvas.paste(panel, (index * side, header_height))
    ImageDraw.Draw(canvas).text((7, 8), header, fill=(245, 245, 245))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def consume_device_evaluation(
    arrivals: DeviceEvaluationArrivals,
    evaluation: DeviceStatisticalEvaluation,
    *,
    sample_keys: tuple[int, ...],
    rates: tuple[int, ...],
    evidence_rate_indices: tuple[int, ...],
    evidence_documents: int,
    metric_side: int,
    histogram_bins: int,
    covariance_lag_radius: int,
    evidence_descriptor_index: int,
    evidence_level_index: int,
    evidence_side: int,
    output: Path,
    checkpoint_step: int,
) -> DeviceEvaluationReport:
    """Wait only at artifact/report consumption after both copies are queued."""

    columns = arrivals.columns.wait_consume(lambda value: value)
    coordinates = arrivals.coordinates.wait_consume(lambda value: value)
    rates_count = len(rates)
    documents = len(sample_keys)
    controls = len(evaluation.image.control_names)
    native_sizes = coordinates["image/native_sizes"]
    display_shapes = []
    for document in range(documents):
        height = int(native_sizes[2 * document])
        width = int(native_sizes[2 * document + 1])
        longest = max(height, width)
        if longest > metric_side:
            height = max(1, round(height * metric_side / longest))
            width = max(1, round(width * metric_side / longest))
        display_shapes.append((height, width))
    image_rows = rates_count * documents
    image_columns = {}
    image_controls = {
        name: {} for name in evaluation.image.control_names
    }
    statistics_by_rate = [dict() for _ in rates]
    distributions_by_rate = [dict() for _ in rates]
    for name in evaluation.image.metric_columns:
        values = columns[f"image/{name}"]
        actual = _shape_rows(values[:image_rows], rates_count, documents)
        image_columns[name] = actual
        for rate_index, row in enumerate(actual):
            finite = [value for value in row if math.isfinite(value)]
            statistics_by_rate[rate_index][name] = (
                statistics.fmean(finite) if finite else math.nan
            )
            distributions_by_rate[rate_index][name] = _distribution(row)
        control_values = values[image_rows:]
        for control_index, control in enumerate(
            evaluation.image.control_names
        ):
            image_controls[control][name] = list(
                control_values[
                    control_index * documents : (control_index + 1) * documents
                ]
            )

    descriptors = len(evaluation.geometry.descriptor_names)
    levels = evaluation.geometry.target_thresholds.shape[-1]
    geometry_actual_rows = rates_count * documents * descriptors * levels
    geometry_columns = {
        name: list(columns[f"geometry/{name}"])
        for name in evaluation.geometry.metric_columns
    }
    geometry_coordinates = {
        name: [int(value) for value in coordinates[f"geometry/{name}"]]
        for name in (
            "rate_index",
            "control_index",
            "document_index",
            "descriptor_index",
            "level_index",
        )
    }

    target_histograms = columns["image/target_rgb_histograms"]
    reconstruction_histograms = columns[
        "image/reconstruction_rgb_histograms"
    ]
    reconstruction_covariances = columns[
        "image/reconstruction_normalized_covariance"
    ]
    error_covariances = columns[
        "image/absolute_error_normalized_covariance"
    ]
    target_hulls = columns["geometry/target_hull_support"]
    reconstruction_hulls = columns[
        "geometry/reconstruction_hull_support"
    ]
    bins_per_document = 3 * histogram_bins
    covariance_width = 2 * covariance_lag_radius + 1
    covariance_values = covariance_width * covariance_width
    directions = evaluation.geometry.target_hull_support.shape[-1]
    hull_row_stride = descriptors * levels * directions

    def render(host_images: torch.Tensor) -> list[dict[str, object]]:
        selected_rate_count = len(evidence_rate_indices)
        evidence = []
        for selected_index, rate_index in enumerate(evidence_rate_indices):
            rate = rates[rate_index]
            for document, sample_key in enumerate(
                sample_keys[:evidence_documents]
            ):
                histogram_row = (rate_index * documents + document)
                hull_row = (
                    (rate_index * documents + document) * hull_row_stride
                    + (evidence_descriptor_index * levels + evidence_level_index)
                    * directions
                )
                target_hull_row = (
                    (rate_index * documents + document) * hull_row_stride
                    + (evidence_descriptor_index * levels + evidence_level_index)
                    * directions
                )
                name = f"view_{document}_complete_content_scales_{rate}_evidence.png"
                _write_evidence(
                    output / name,
                    target=host_images[0, document],
                    reconstruction=host_images[selected_index + 1, document],
                    absolute_error=host_images[
                        selected_rate_count + selected_index + 1, document
                    ],
                    height=display_shapes[document][0],
                    width=display_shapes[document][1],
                    target_histogram=target_histograms[
                        histogram_row * bins_per_document :
                        (histogram_row + 1) * bins_per_document
                    ],
                    reconstruction_histogram=reconstruction_histograms[
                        histogram_row * bins_per_document :
                        (histogram_row + 1) * bins_per_document
                    ],
                    reconstruction_covariance=reconstruction_covariances[
                        histogram_row * covariance_values :
                        (histogram_row + 1) * covariance_values
                    ],
                    error_covariance=error_covariances[
                        histogram_row * covariance_values :
                        (histogram_row + 1) * covariance_values
                    ],
                    target_hull=target_hulls[
                        target_hull_row : target_hull_row + directions
                    ],
                    reconstruction_hull=reconstruction_hulls[
                        hull_row : hull_row + directions
                    ],
                    covariance_width=covariance_width,
                    histogram_bins=histogram_bins,
                    side=evidence_side,
                    header=(
                        f"step={checkpoint_step} complete_content_scales={rate} "
                        f"sample={sample_key}"
                    ),
                )
                evidence.append({
                    "view": document,
                    "sample_key": sample_key,
                    "rate": rate,
                    "evidence_png": name,
                    "geometry_descriptor_index": evidence_descriptor_index,
                    "geometry_level_index": evidence_level_index,
                })
        return evidence

    evidence = arrivals.images.wait_consume(render)
    report = {
        "measurement_relation": {
            "axes": {
                "sample_keys": list(sample_keys),
                "scale_depths": list(rates),
                "controls": ["reconstruction", *evaluation.image.control_names],
            },
            "columns": image_columns,
            "distributions_by_rate": distributions_by_rate,
            "geometry": {
                "axes": {
                    "descriptors": list(evaluation.geometry.descriptor_names),
                    "levels": list(range(levels)),
                },
                "coordinates": geometry_coordinates,
                "columns": geometry_columns,
                "actual_row_count": geometry_actual_rows,
            },
        },
        "statistics_by_rate": statistics_by_rate,
        "control_relations": image_controls,
        "image_statistic_nulls": {
            control: {
                name: statistics.fmean(values)
                for name, values in columns_by_name.items()
            }
            for control, columns_by_name in image_controls.items()
        },
        "evidence": evidence,
        "display_shapes": [list(shape) for shape in display_shapes],
        "execution": {
            "metric_backend": "cuda_device_relation",
            "host_boundary": "async_compact_columns_and_selected_artifacts",
        },
    }
    return DeviceEvaluationReport(report=report, evidence=evidence)


__all__ = ["DeviceEvaluationReport", "consume_device_evaluation"]
