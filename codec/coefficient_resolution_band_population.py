"""Source-neutral complete-row coefficient population measurement.

Planning and value acquisition remain owned by the one task-basis source
integration boundary.  This module sees only the resulting complete row
layout, its source-declared statistical coordinates, and bounded value spans.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
from time import perf_counter
from typing import NamedTuple

import torch

from codec.task_basis_source_operations import (
    acquisition_partitions,
    complete_source_layouts,
    plan_task_basis_source,
    row_covers,
    task_basis_source_coefficient_row_boundary,
    task_basis_source_complete_value_covers,
)
from src.data.dataset_service import cpu_tensor_byte_view
from src.data.header import (
    PackedCoefficientRowBoundary,
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisSource,
)
from src.data.task_basis_source_case import TaskBasisSourceMember


POPULATION_MEASUREMENT_FORMAT = (
    "attn_demo_complete_coefficient_population_rms_v3_nested_identity_prefixes"
)

IDENTITY_PREFIX_LAW = "ordered_power_of_two_counts_plus_final_v1"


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


class PopulationIdentityPrefix(NamedTuple):
    source_identity_count: int
    entries: tuple[RetainedCoefficientPopulationEntry, ...]


class RetainedSourceCoefficientPopulation(NamedTuple):
    source_member: str
    source_identities: tuple[int, ...]
    identity_prefixes: tuple[PopulationIdentityPrefix, ...]
    layout_measurements: tuple[dict[str, object], ...]


def _layout_digest(layout) -> str:
    """Content identity of source rows, metadata, permutations and exact CSR."""

    digest = hashlib.sha256()
    pending = [layout.topology.node_mandatory, layout.prepared]
    while pending:
        value = pending.pop()
        match value:
            case torch.Tensor():
                digest.update(f"{value.dtype}:{tuple(value.shape)};".encode())
                host = value.detach().contiguous().view(torch.uint8).cpu()
                digest.update(cpu_tensor_byte_view(host).view)
            case tuple():
                digest.update(f"{type(value).__name__}:{len(value)};".encode())
                pending.extend(reversed(value))
            case int():
                digest.update(f"int:{value};".encode())
            case unsupported:
                raise TypeError(f"unsupported layout measurement value {type(unsupported)}")
    return digest.hexdigest()


def _coefficient_population_span_moments(
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    boundary: PackedCoefficientRowBoundary,
    document_ids: torch.Tensor,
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
    document_coordinates, row_destinations = torch.unique(
        torch.stack((
            document_ids,
            coordinates.statistical_class_ids,
            coordinates.resolution_band_ids,
        ), dim=1),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    document_coordinate_count = document_coordinates.shape[0]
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
    document_row_counts = torch.bincount(
        row_destinations,
        minlength=document_coordinate_count,
    )
    document_scalar_counts = torch.zeros(
        document_coordinate_count,
        dtype=torch.int64,
        device=values.device,
    ).index_add(0, row_destinations, valid_counts.to(torch.int64))
    document_sum_squares = torch.zeros(
        document_coordinate_count,
        dtype=torch.float64,
        device=values.device,
    ).index_add(0, row_destinations, row_squared_sums)
    document_scale_covariant_sum_squares = torch.zeros_like(
        document_sum_squares
    ).index_add(0, row_destinations, scale_covariant_row_squared_sums)
    population_coordinates, document_destinations = torch.unique(
        document_coordinates[:, 1:],
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    population_count = population_coordinates.shape[0]
    return DeviceCoefficientPopulationMoments(
        statistical_class_ids=population_coordinates[:, 0],
        resolution_band_ids=population_coordinates[:, 1],
        complete_row_counts=torch.zeros(
            population_count,
            dtype=torch.int64,
            device=values.device,
        ).index_add(0, document_destinations, document_row_counts),
        live_scalar_counts=torch.zeros(
            population_count,
            dtype=torch.int64,
            device=values.device,
        ).index_add(0, document_destinations, document_scalar_counts),
        sum_squares=torch.zeros(
            population_count,
            dtype=torch.float64,
            device=values.device,
        ).index_add(0, document_destinations, document_sum_squares),
        scale_covariant_sum_squares=torch.zeros(
            population_count,
            dtype=torch.float64,
            device=values.device,
        ).index_add(
            0,
            document_destinations,
            document_scale_covariant_sum_squares,
        ),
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


def _retain_coefficient_population_entries(
    moments: DeviceCoefficientPopulationMoments,
) -> tuple[RetainedCoefficientPopulationEntry, ...]:
    scalar_counts = moments.live_scalar_counts.to(torch.float64)
    root_mean_squares = torch.sqrt(moments.sum_squares / scalar_counts)
    scale_covariant_root_mean_squares = torch.sqrt(
        moments.scale_covariant_sum_squares / scalar_counts
    )
    return tuple(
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
            moments.statistical_class_ids.to("cpu"),
            moments.resolution_band_ids.to("cpu"),
            root_mean_squares.to("cpu"),
            scale_covariant_root_mean_squares.to("cpu"),
            moments.complete_row_counts.to("cpu"),
            moments.live_scalar_counts.to("cpu"),
            moments.sum_squares.to("cpu"),
            moments.scale_covariant_sum_squares.to("cpu"),
            strict=True,
        )
    )


def coefficient_population_identity_prefix_counts(
    identity_count: int,
) -> tuple[int, ...]:
    """Return increasing powers of two and the exact final population size."""

    if identity_count <= 0:
        raise ValueError("population identity count must be positive")
    counts = []
    count = 1
    while count < identity_count:
        counts.append(count)
        count *= 2
    counts.append(identity_count)
    return tuple(counts)


def measure_task_basis_source_coefficient_population(
    member: TaskBasisSourceMember,
    source: object,
    model_configuration: Mapping[str, object],
    device: torch.device,
    source_identities: Sequence[int],
    *,
    documents_per_pack: int,
    maximum_rows_per_cover: int,
    value_acquisition_byte_capacity: int,
) -> RetainedSourceCoefficientPopulation:
    """Measure cumulative complete-row moments along one identity stream."""

    if (
        documents_per_pack <= 0
        or maximum_rows_per_cover <= 0
        or value_acquisition_byte_capacity <= 0
    ):
        raise ValueError("population measurement capacities must be positive")
    identities = tuple(int(value) for value in source_identities)
    if not identities:
        raise ValueError("population measurement requires source identities")
    prefix_counts = coefficient_population_identity_prefix_counts(
        len(identities)
    )
    next_prefix_ordinal = 0
    retained_prefixes = []
    layout_measurements = []
    cumulative_moments = None
    layout_template_cache = TaskBasisDocumentLayoutTemplateCache(
        documents_per_pack
    )
    with torch.inference_mode():
        document_begin = 0
        while document_begin < len(identities):
            document_limit = min(
                document_begin + documents_per_pack,
                prefix_counts[next_prefix_ordinal],
            )
            planned = plan_task_basis_source(
                member.source_case,
                source,
                model_configuration,
                member.source_configuration,
                device,
                identities[document_begin:document_limit],
                layout_template_cache=layout_template_cache,
            )
            # Explicit population diagnostics own synchronization and timing;
            # this observer does not run in training or source preparation.
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            layout_started = perf_counter()
            routed_layout = next(complete_source_layouts(
                (planned,),
                acquisition_partitions(
                    (planned,),
                    value_acquisition_byte_capacity,
                    device,
                ),
            ))
            torch.cuda.synchronize(device)
            layout_measurements.append({
                "source_identities": list(identities[document_begin:document_limit]),
                "lowering_seconds": perf_counter() - layout_started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "layout_sha256": _layout_digest(routed_layout.complete),
            })
            complete_layout = routed_layout.complete
            task_source = TaskBasisSource(member, source, planned)
            layout = complete_layout.prepared.rows
            boundary = task_basis_source_coefficient_row_boundary(
                member.source_case,
                planned,
                layout,
            )
            coordinates = boundary.statistical_coordinates
            pack_moment_parts = []
            for begin, _limit, positions, values in (
                task_basis_source_complete_value_covers(
                    task_source,
                    complete_layout,
                    device,
                    row_covers(
                        routed_layout.row_route,
                        maximum_rows_per_cover,
                    ),
                    None,
                )
            ):
                span_boundary = boundary._replace(
                    statistical_coordinates=coordinates._replace(
                        statistical_class_ids=(
                            coordinates.statistical_class_ids.index_select(
                                0,
                                positions,
                            )
                        ),
                        resolution_band_ids=(
                            coordinates.resolution_band_ids.index_select(
                                0,
                                positions,
                            )
                        ),
                    ),
                    scale_covariant_factors=(
                        boundary.scale_covariant_factors.index_select(
                            0,
                            positions,
                        )
                    ),
                )
                pack_moment_parts.append(
                    _coefficient_population_span_moments(
                        values,
                        layout.valid_counts.index_select(0, positions),
                        span_boundary,
                        layout.document_ids.index_select(0, positions),
                    )
                )
            pack_moments = _combine_coefficient_population_moments(
                pack_moment_parts
            )
            cumulative_moments = (
                pack_moments
                if cumulative_moments is None
                else _combine_coefficient_population_moments((
                    cumulative_moments,
                    pack_moments,
                ))
            )
            document_begin = document_limit
            match document_limit == prefix_counts[next_prefix_ordinal]:
                case True:
                    retained_prefixes.append(PopulationIdentityPrefix(
                        source_identity_count=document_limit,
                        entries=_retain_coefficient_population_entries(
                            cumulative_moments
                        ),
                    ))
                    next_prefix_ordinal += 1
                case False:
                    pass
    return RetainedSourceCoefficientPopulation(
        member.name,
        identities,
        tuple(retained_prefixes),
        tuple(layout_measurements),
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
        "identity_prefix_law": IDENTITY_PREFIX_LAW,
        "members": [
            {
                "source_member": population.source_member,
                "source_identities": list(population.source_identities),
                "layout_measurements": list(population.layout_measurements),
                "identity_prefixes": [
                    {
                        "source_identity_count": prefix.source_identity_count,
                        "entries": [
                            entry._asdict() for entry in prefix.entries
                        ],
                    }
                    for prefix in population.identity_prefixes
                ],
            }
            for population in populations
        ],
    }


__all__ = [
    "coefficient_population_identity_prefix_counts",
    "coefficient_population_measurement_receipt",
    "DeviceCoefficientPopulationMoments",
    "IDENTITY_PREFIX_LAW",
    "measure_task_basis_source_coefficient_population",
    "POPULATION_MEASUREMENT_FORMAT",
    "RetainedCoefficientPopulationEntry",
    "PopulationIdentityPrefix",
    "RetainedSourceCoefficientPopulation",
]
