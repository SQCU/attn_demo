"""Source-neutral complete-row coefficient population measurement.

Planning and value acquisition remain owned by the one task-basis source
integration boundary.  This module sees only the resulting complete row
layout, its source-declared statistical coordinates, and bounded value spans.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from codec.task_basis_source_operations import (
    CompleteTaskBasisLayoutPreparation,
    analyze_task_basis_source,
    materialize_planned_task_basis_source_values,
    plan_task_basis_source,
)
from src.data.header import (
    PackedCoefficientRowBoundary,
)
from src.data.task_basis_source_case import TaskBasisSourceCase


POPULATION_MEASUREMENT_FORMAT = (
    "attn_demo_complete_coefficient_population_rms_v2"
)


class DeviceCoefficientPopulationMoments(NamedTuple):
    """Compact sufficient statistics for observed class/band coordinates."""

    statistical_class_ids: torch.Tensor
    resolution_band_ids: torch.Tensor
    complete_row_counts: torch.Tensor
    live_scalar_counts: torch.Tensor
    sum_squares: torch.Tensor
    scale_covariant_sum_squares: torch.Tensor


class RetainedCoefficientPopulationEntry(NamedTuple):
    statistical_class_id: int
    resolution_band_id: int
    population_root_mean_square: float
    scale_covariant_population_root_mean_square: float
    complete_row_count: int
    scalar_count: int
    sum_squares: float
    scale_covariant_sum_squares: float


class RetainedSourceCoefficientPopulation(NamedTuple):
    source_member: str
    source_identities: tuple[int, ...]
    entries: tuple[RetainedCoefficientPopulationEntry, ...]


def _coefficient_population_span_moments(
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    boundary: PackedCoefficientRowBoundary,
) -> DeviceCoefficientPopulationMoments:
    coordinates = boundary.statistical_coordinates
    scale_factors = boundary.scale_covariant_factors.to(
        dtype=torch.float64,
        device=values.device,
    )
    match scale_factors.shape == (values.shape[0],):
        case True:
            pass
        case False:
            raise ValueError(
                "coefficient scale-covariant factors must align one-to-one "
                "with measured rows"
            )
    match bool(
        (torch.isfinite(scale_factors) & scale_factors.gt(0.0)).all().item()
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "coefficient scale-covariant factors must be finite and positive"
            )
    population_coordinates, inverse = torch.unique(
        torch.stack((
            coordinates.statistical_class_ids,
            coordinates.resolution_band_ids,
        ), dim=1),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    population_count = population_coordinates.shape[0]
    lane_positions = torch.arange(
        values.shape[1],
        dtype=torch.int64,
        device=values.device,
    )
    live = lane_positions[None, :].lt(valid_counts[:, None])
    row_squared_sums = torch.where(
        live,
        values.to(torch.float64).square(),
        torch.zeros((), dtype=torch.float64, device=values.device),
    ).sum(1)
    scale_covariant_row_squared_sums = (
        row_squared_sums / scale_factors.square()
    )
    return DeviceCoefficientPopulationMoments(
        statistical_class_ids=population_coordinates[:, 0],
        resolution_band_ids=population_coordinates[:, 1],
        complete_row_counts=torch.bincount(
            inverse,
            minlength=population_count,
        ),
        live_scalar_counts=torch.zeros(
            population_count,
            dtype=torch.int64,
            device=values.device,
        ).index_add(0, inverse, valid_counts.to(torch.int64)),
        sum_squares=torch.zeros(
            population_count,
            dtype=torch.float64,
            device=values.device,
        ).index_add(0, inverse, row_squared_sums),
        scale_covariant_sum_squares=torch.zeros(
            population_count,
            dtype=torch.float64,
            device=values.device,
        ).index_add(0, inverse, scale_covariant_row_squared_sums),
    )


def _combine_coefficient_population_moments(
    moments: Sequence[DeviceCoefficientPopulationMoments],
) -> DeviceCoefficientPopulationMoments:
    coordinates = torch.cat(tuple(
        torch.stack((
            item.statistical_class_ids,
            item.resolution_band_ids,
        ), dim=1)
        for item in moments
    ))
    population_coordinates, inverse = torch.unique(
        coordinates,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    population_count = population_coordinates.shape[0]
    first = moments[0]
    row_counts = torch.zeros(
        population_count,
        dtype=torch.int64,
        device=first.complete_row_counts.device,
    )
    scalar_counts = torch.zeros_like(row_counts)
    sum_squares = torch.zeros(
        population_count,
        dtype=torch.float64,
        device=first.sum_squares.device,
    )
    scale_covariant_sum_squares = torch.zeros_like(sum_squares)
    offset = 0
    for item in moments:
        count = item.statistical_class_ids.shape[0]
        destinations = inverse[offset : offset + count]
        row_counts.index_add_(0, destinations, item.complete_row_counts)
        scalar_counts.index_add_(0, destinations, item.live_scalar_counts)
        sum_squares.index_add_(0, destinations, item.sum_squares)
        scale_covariant_sum_squares.index_add_(
            0,
            destinations,
            item.scale_covariant_sum_squares,
        )
        offset += count
    return DeviceCoefficientPopulationMoments(
        population_coordinates[:, 0],
        population_coordinates[:, 1],
        row_counts,
        scalar_counts,
        sum_squares,
        scale_covariant_sum_squares,
    )


def measure_task_basis_source_coefficient_population(
    source_member: str,
    source_case: TaskBasisSourceCase,
    source: object,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    source_identities: Sequence[int],
    *,
    documents_per_pack: int,
    maximum_rows_per_cover: int,
) -> RetainedSourceCoefficientPopulation:
    """Measure complete raw rows in heterogeneous document packs."""

    if documents_per_pack <= 0 or maximum_rows_per_cover <= 0:
        raise ValueError("population measurement capacities must be positive")
    identities = tuple(int(value) for value in source_identities)
    compact_moments = []
    with torch.inference_mode():
        for document_begin in range(0, len(identities), documents_per_pack):
            document_limit = min(
                document_begin + documents_per_pack,
                len(identities),
            )
            planned = plan_task_basis_source(
                source_case,
                source,
                model_configuration,
                source_configuration,
                device,
                identities[document_begin:document_limit],
                layout_preparation=CompleteTaskBasisLayoutPreparation(),
            )
            analyzed = analyze_task_basis_source(
                source_case,
                source,
                planned,
            )
            layout = analyzed.complete_layout.prepared.rows
            boundary = analyzed.coefficient_row_boundary
            row_count = layout.addresses.shape[0]
            for row_begin in range(0, row_count, maximum_rows_per_cover):
                row_limit = min(row_begin + maximum_rows_per_cover, row_count)
                positions = torch.arange(
                    row_begin,
                    row_limit,
                    dtype=torch.int64,
                    device=device,
                )
                values = materialize_planned_task_basis_source_values(
                    source_case,
                    source,
                    planned,
                    positions,
                    device,
                )
                coordinates = boundary.statistical_coordinates
                span_boundary = boundary._replace(
                    statistical_coordinates=coordinates._replace(
                        statistical_class_ids=(
                            coordinates.statistical_class_ids[
                                row_begin:row_limit
                            ]
                        ),
                        resolution_band_ids=coordinates.resolution_band_ids[
                            row_begin:row_limit
                        ],
                    ),
                    scale_covariant_factors=(
                        boundary.scale_covariant_factors[row_begin:row_limit]
                    ),
                )
                compact_moments.append(
                    _coefficient_population_span_moments(
                        values,
                        layout.valid_counts[row_begin:row_limit],
                        span_boundary,
                    )
                )
    combined = _combine_coefficient_population_moments(compact_moments)
    scalar_counts = combined.live_scalar_counts.to(torch.float64)
    root_mean_squares = torch.sqrt(combined.sum_squares / scalar_counts)
    scale_covariant_root_mean_squares = torch.sqrt(
        combined.scale_covariant_sum_squares / scalar_counts
    )
    retained = tuple(
        RetainedCoefficientPopulationEntry(
            statistical_class_id=int(statistical_class_id),
            resolution_band_id=int(resolution_band_id),
            population_root_mean_square=float(root_mean_square),
            scale_covariant_population_root_mean_square=float(
                scale_covariant_root_mean_square
            ),
            complete_row_count=int(row_count),
            scalar_count=int(scalar_count),
            sum_squares=float(sum_square),
            scale_covariant_sum_squares=float(scale_covariant_sum_square),
        )
        for (
            statistical_class_id,
            resolution_band_id,
            root_mean_square,
            scale_covariant_root_mean_square,
            row_count,
            scalar_count,
            sum_square,
            scale_covariant_sum_square,
        ) in zip(
            combined.statistical_class_ids.to("cpu"),
            combined.resolution_band_ids.to("cpu"),
            root_mean_squares.to("cpu"),
            scale_covariant_root_mean_squares.to("cpu"),
            combined.complete_row_counts.to("cpu"),
            combined.live_scalar_counts.to("cpu"),
            combined.sum_squares.to("cpu"),
            combined.scale_covariant_sum_squares.to("cpu"),
            strict=True,
        )
    )
    return RetainedSourceCoefficientPopulation(
        source_member,
        identities,
        retained,
    )


def coefficient_population_measurement_receipt(
    configuration: str,
    repository_revision: str,
    device: torch.device,
    populations: Sequence[RetainedSourceCoefficientPopulation],
) -> dict[str, object]:
    """Publish compact sufficient statistics and exact measurement operands."""

    return {
        "format": POPULATION_MEASUREMENT_FORMAT,
        "configuration": configuration,
        "repository_revision": repository_revision,
        "device": str(device),
        "input_relation": "complete_raw_coefficient_rows",
        "scale_covariant_relation": (
            "raw_coefficient_divided_by_source_declared_scale_factor"
        ),
        "scalar_relation": "source_declared_live_value_prefix",
        "members": [
            {
                "source_member": population.source_member,
                "source_identities": list(population.source_identities),
                "entries": [entry._asdict() for entry in population.entries],
            }
            for population in populations
        ],
    }


__all__ = [
    "coefficient_population_measurement_receipt",
    "DeviceCoefficientPopulationMoments",
    "measure_task_basis_source_coefficient_population",
    "POPULATION_MEASUREMENT_FORMAT",
    "RetainedCoefficientPopulationEntry",
    "RetainedSourceCoefficientPopulation",
]
