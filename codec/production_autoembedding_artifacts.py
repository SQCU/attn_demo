"""One bounded presentation of production coefficient autoembedding."""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw
import torch

from codec.named_tensor_arrival import CudaNamedTensorArrivalPublisher
from src.data.production_autoembedding_schema import (
    PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
    PRODUCTION_AUTOEMBEDDING_POPULATION_METRICS,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
)
from src.data.production_autoembedding_relation import (
    ProductionAutoembeddingEvidence,
)


PANEL_WIDTH = 460
PANEL_HEIGHT = 480


class ProductionAutoembeddingPanel(NamedTuple):
    """Compact host values for one source/checkpoint cell."""

    checkpoint_name: str
    member_name: str
    source_identity: int
    document_metrics: tuple[float, ...]
    projection_metrics: tuple[tuple[float, ...], tuple[float, ...]]
    population_coordinates: tuple[tuple[int, int], ...]
    population_metrics: tuple[tuple[float, ...], ...]
    complete_task_normalized_mse: float
    secondary_headlines: tuple[tuple[str, float], tuple[str, float]]
    density_counts: torch.Tensor
    density_minimum: float
    density_maximum: float


def _retain_arrived_values(values):
    return values


def retain_production_autoembedding_density(
    evidence: ProductionAutoembeddingEvidence,
) -> torch.Tensor:
    """Transfer only the bounded histogram through a pinned CUDA arrival."""

    publisher = CudaNamedTensorArrivalPublisher(
        evidence.density_counts.device,
        torch.int64,
    )
    match publisher.publish((("density_counts", evidence.density_counts),)):
        case None:
            raise RuntimeError(
                "production-autoembedding density arrival had no free buffer"
            )
        case arrival:
            retained = arrival.wait_consume(_retain_arrived_values)
    return torch.tensor(
        retained["density_counts"],
        dtype=torch.int64,
    ).view(evidence.density_counts.shape)


def _metric(
    names: tuple[str, ...],
    values: tuple[float, ...],
    name: str,
) -> float:
    return float(values[names.index(name)])


def _display_number(value: float) -> str:
    match math.isfinite(value):
        case True:
            return f"{value:.4g}"
        case False:
            return "undefined"


def _projection_total(
    panel: ProductionAutoembeddingPanel,
    metric_name: str,
) -> float:
    return sum(
        _metric(
            PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
            values,
            metric_name,
        )
        for values in panel.projection_metrics
    )


def _density_color(position: float) -> tuple[int, int, int]:
    """Fixed multihue map from log-probability position in [0, 1]."""

    bounded = max(0.0, min(position, 1.0))
    palette = (
        (8, 10, 30),
        (55, 18, 100),
        (155, 32, 92),
        (235, 92, 42),
        (252, 220, 92),
    )
    scaled = bounded * (len(palette) - 1)
    left = min(int(math.floor(scaled)), len(palette) - 2)
    fraction = scaled - left
    lower = palette[left]
    upper = palette[left + 1]
    return tuple(
        int(round(a + fraction * (b - a)))
        for a, b in zip(lower, upper, strict=True)
    )


def _draw_density_legend(
    draw: ImageDraw.ImageDraw,
    image_width: int,
) -> None:
    left = image_width - 260
    top = 11
    width = 180
    for position in range(width):
        draw.line(
            (left + position, top, left + position, top + 11),
            fill=_density_color(position / (width - 1)),
        )
    draw.rectangle(
        (left, top, left + width, top + 11),
        outline=(210, 214, 224),
    )
    draw.text((left, top + 15), "log10 p  -6", fill=(185, 190, 202))
    draw.text((left + width - 8, top + 15), "0", fill=(185, 190, 202))


def _draw_density(
    draw: ImageDraw.ImageDraw,
    panel: ProductionAutoembeddingPanel,
    origin: tuple[int, int],
) -> None:
    origin_x, origin_y = origin
    plot_x = origin_x + 70
    plot_y = origin_y + 46
    plot_size = 256
    counts = panel.density_counts.sum(0)
    bin_count = counts.shape[0]
    bin_pixels = plot_size / bin_count
    total = int(counts.sum())
    selected_scalars = int(
        _metric(
            PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
            panel.document_metrics,
            "selected_autoembedding_coefficient_scalars",
        )
    )
    out_of_bound = int(
        _projection_total(
            panel,
            "selected_autoembedding_density_out_of_bound_scalars",
        )
    )
    nonfinite = int(
        _projection_total(
            panel,
            "selected_autoembedding_nonfinite_scalars",
        )
    )
    draw.rectangle(
        (plot_x, plot_y, plot_x + plot_size, plot_y + plot_size),
        fill=(8, 10, 30),
        outline=(110, 116, 132),
    )
    match selected_scalars, total:
        case 0, _:
            draw.line(
                (plot_x, plot_y, plot_x + plot_size, plot_y + plot_size),
                fill=(210, 75, 75),
                width=3,
            )
            draw.line(
                (plot_x + plot_size, plot_y, plot_x, plot_y + plot_size),
                fill=(210, 75, 75),
                width=3,
            )
            draw.text(
                (plot_x + 62, plot_y + 120),
                "EMPTY SELECTED RELATION",
                fill=(255, 205, 205),
            )
        case _, 0:
            draw.line(
                (plot_x, plot_y, plot_x + plot_size, plot_y + plot_size),
                fill=(210, 75, 75),
                width=3,
            )
            draw.line(
                (plot_x + plot_size, plot_y, plot_x, plot_y + plot_size),
                fill=(210, 75, 75),
                width=3,
            )
            draw.text(
                (plot_x + 43, plot_y + 112),
                "NO FINITE PAIRS IN AXES",
                fill=(255, 205, 205),
            )
            draw.text(
                (plot_x + 74, plot_y + 128),
                f"overflow {out_of_bound} | nonfinite {nonfinite}",
                fill=(255, 205, 205),
            )
        case _, _:
            for target_bin in range(bin_count):
                for output_bin in range(bin_count):
                    count = int(counts[target_bin, output_bin])
                    match count:
                        case 0:
                            pass
                        case _:
                            probability = count / selected_scalars
                            log_position = (
                                math.log10(probability) + 6.0
                            ) / 6.0
                            left = plot_x + round(target_bin * bin_pixels)
                            right = plot_x + round(
                                (target_bin + 1) * bin_pixels
                            )
                            bottom = plot_y + plot_size - round(
                                output_bin * bin_pixels
                            )
                            top = plot_y + plot_size - round(
                                (output_bin + 1) * bin_pixels
                            )
                            draw.rectangle(
                                (left, top, right, bottom),
                                fill=_density_color(log_position),
                            )
            draw.line(
                (plot_x, plot_y + plot_size, plot_x + plot_size, plot_y),
                fill=(245, 250, 255),
                width=2,
            )
    for position, label in (
        (0, f"{panel.density_minimum:g}"),
        (plot_size // 2, "0"),
        (plot_size, f"{panel.density_maximum:g}"),
    ):
        draw.text(
            (plot_x + position - 7, plot_y + plot_size + 4),
            label,
            fill=(190, 195, 205),
        )
        draw.text(
            (plot_x - 34, plot_y + plot_size - position - 6),
            label,
            fill=(190, 195, 205),
        )
    draw.text(
        (plot_x + 62, plot_y + plot_size + 17),
        "target / population sigma",
        fill=(205, 210, 220),
    )
    draw.text(
        (plot_x - 42, plot_y - 18),
        "output / population sigma",
        fill=(205, 210, 220),
    )


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    panel: ProductionAutoembeddingPanel,
    origin: tuple[int, int],
) -> None:
    origin_x, origin_y = origin
    draw.rectangle(
        (origin_x, origin_y, origin_x + PANEL_WIDTH, origin_y + PANEL_HEIGHT),
        fill=(14, 14, 18),
        outline=(54, 58, 68),
    )
    draw.text(
        (origin_x + 10, origin_y + 8),
        f"{panel.member_name} | {panel.checkpoint_name}",
        fill=(245, 245, 248),
    )
    draw.text(
        (origin_x + 10, origin_y + 23),
        f"source identity {panel.source_identity}",
        fill=(170, 176, 188),
    )
    _draw_density(draw, panel, origin)
    document = panel.document_metrics
    rows = _metric(
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        document,
        "selected_autoembedding_coefficient_rows",
    )
    scalars = _metric(
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        document,
        "selected_autoembedding_coefficient_scalars",
    )
    target_rms = _metric(
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        document,
        "selected_autoembedding_target_coefficient_rms_after_c_out",
    )
    output_rms = _metric(
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        document,
        "selected_autoembedding_output_coefficient_rms_after_c_out",
    )
    raw_mse = _metric(
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        document,
        "selected_autoembedding_raw_coefficient_mse_after_c_out",
    )
    normalized_mse = _metric(
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        document,
        "selected_autoembedding_normalized_coefficient_mse_before_c_out",
    )
    normalized_target_rms = _metric(
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        document,
        "selected_autoembedding_target_normalized_coefficient_rms_before_c_out",
    )
    normalized_output_rms = _metric(
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        document,
        "selected_autoembedding_output_normalized_coefficient_rms_before_c_out",
    )
    error_to_target_energy = _metric(
        PRODUCTION_AUTOEMBEDDING_DOCUMENT_METRICS,
        document,
        "selected_autoembedding_normalized_coefficient_error_to_target_energy_ratio_before_c_out",
    )
    draw.text(
        (origin_x + 10, origin_y + 332),
        f"rows {rows:.0f} | live scalars {scalars:.0f}",
        fill=(220, 224, 232),
    )
    draw.text(
        (origin_x + 10, origin_y + 347),
        (
            f"coefficient RMS target {_display_number(target_rms)} | "
            f"output {_display_number(output_rms)}"
        ),
        fill=(220, 224, 232),
    )
    draw.text(
        (origin_x + 10, origin_y + 362),
        (
            "normalized RMS target "
            f"{_display_number(normalized_target_rms)} | output "
            f"{_display_number(normalized_output_rms)}"
        ),
        fill=(220, 224, 232),
    )
    draw.text(
        (origin_x + 10, origin_y + 377),
        (
            f"MSE raw after c_out {_display_number(raw_mse)} | "
            f"normalized {_display_number(normalized_mse)} | "
            f"error/target {_display_number(error_to_target_energy)}"
        ),
        fill=(220, 224, 232),
    )
    out_of_bound = _projection_total(
        panel,
        "selected_autoembedding_density_out_of_bound_scalars",
    )
    nonfinite = _projection_total(
        panel,
        "selected_autoembedding_nonfinite_scalars",
    )
    population_sigmas = tuple(
        _metric(
            PRODUCTION_AUTOEMBEDDING_POPULATION_METRICS,
            values,
            "population_root_mean_square",
        )
        for values in panel.population_metrics
    )
    match population_sigmas:
        case ():
            sigma_extent = "undefined"
        case _:
            sigma_extent = (
                f"{_display_number(min(population_sigmas))}.."
                f"{_display_number(max(population_sigmas))}"
            )
    draw.text(
        (origin_x + 10, origin_y + 392),
        (
            f"density overflow {out_of_bound:.0f} | nonfinite {nonfinite:.0f}"
            f" | class×band {len(panel.population_coordinates)} "
            f"sigma {sigma_extent}"
        ),
        fill=(176, 184, 198),
    )
    for family_ordinal, (name, values) in enumerate(
        zip(
            PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
            panel.projection_metrics,
            strict=True,
        )
    ):
        count = _metric(
            PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
            values,
            "selected_autoembedding_coefficient_scalars",
        )
        mse = _metric(
            PRODUCTION_AUTOEMBEDDING_PROJECTION_METRICS,
            values,
            "selected_autoembedding_normalized_coefficient_mse_before_c_out",
        )
        draw.text(
            (origin_x + 10, origin_y + 407 + family_ordinal * 15),
            f"{name} n={count:.0f} mse={_display_number(mse)}",
            fill=(176, 184, 198),
        )
    draw.text(
        (origin_x + 10, origin_y + 437),
        (
            "complete C population-normalized MSE "
            f"{_display_number(panel.complete_task_normalized_mse)}"
        ),
        fill=(220, 224, 232),
    )
    for position, (name, value) in enumerate(panel.secondary_headlines):
        draw.text(
            (origin_x + 10, origin_y + 452 + position * 15),
            f"{name} {_display_number(value)}",
            fill=(196, 208, 226),
        )


def write_production_autoembedding_grid(
    path: str | Path,
    panels: tuple[ProductionAutoembeddingPanel, ...],
    member_names: tuple[str, ...],
    checkpoint_names: tuple[str, ...],
) -> Path:
    """Write the one 4-source by 3-checkpoint fixed-density figure."""

    output = Path(path)
    heading_height = 58
    image = Image.new(
        "RGB",
        (
            PANEL_WIDTH * len(checkpoint_names),
            heading_height + PANEL_HEIGHT * len(member_names),
        ),
        (10, 10, 14),
    )
    draw = ImageDraw.Draw(image)
    draw.text(
        (12, 10),
        "Production coefficient autoembedding: target vs output",
        fill=(255, 255, 255),
    )
    draw.text(
        (12, 27),
        (
            "fixed axes and fixed log10 bin-probability color scale [-6, 0]; "
            "white diagonal is identity"
        ),
        fill=(185, 190, 202),
    )
    _draw_density_legend(draw, image.width)
    panel_by_coordinate = {
        (panel.member_name, panel.checkpoint_name): panel
        for panel in panels
    }
    for member_ordinal, member_name in enumerate(member_names):
        for checkpoint_ordinal, checkpoint_name in enumerate(checkpoint_names):
            _draw_panel(
                draw,
                panel_by_coordinate[(member_name, checkpoint_name)],
                (
                    checkpoint_ordinal * PANEL_WIDTH,
                    heading_height + member_ordinal * PANEL_HEIGHT,
                ),
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(f".{output.stem}.pending{output.suffix}")
    image.save(pending)
    pending.replace(output)
    return output


__all__ = [
    "ProductionAutoembeddingPanel",
    "retain_production_autoembedding_density",
    "write_production_autoembedding_grid",
]
