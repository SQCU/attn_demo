"""Complete-row coefficient populations by source-declared resolution band.

This is a data-evidence reduction, not a model input or normalization rule.
Each selected source declares the coefficient address coordinate that denotes
its current resolution bands.  The one source integration boundary below
selects that declaration with structural pattern matching.  Shared moment
reduction then sees only complete coefficient rows, live scalar counts, and
integer band coordinates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
import math
from typing import NamedTuple

import torch

from codec.task_basis_source_operations import analyze_task_basis_source
from src.data.audio_chirplet_analysis import (
    AudioCompleteFrameRowChunk,
    audio_complete_frame_row_chunks,
)
from src.data.audio_chirplet_autoencoding import (
    AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW,
    AnalyzedAudioChirpletSource,
    audio_chirplet_coefficient_row_boundary,
    audio_chirplet_row_statistical_coordinates,
    sample_audio_chirplet_source,
)
from src.data.audio_chirplet_types import AudioChirpletConfig
from src.data.basis_rows import PackedBasisRows
from src.data.haar_coefficient_types import HaarCoefficientRelation
from src.data.haar_task_basis import HaarTaskBasisConfig
from src.data.haar_task_basis import haar_coefficient_row_boundary
from src.data.finite_product_chirplet_documents import (
    finite_product_chirplet_coefficient_row_boundary,
)
from src.data.motion_chirplet_source_documents import (
    AnalyzedMotionChirpletSource,
    MotionChirpletConfig,
)
from src.data.pulse_echo_source_documents import (
    AnalyzedPulseEchoSource,
    PulseEchoConfig,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceCase,
    TaskBasisSourceMember,
)


RECEIPT_FORMAT = "coefficient_resolution_band_population_v2_sparse_class_band"


class SourceResolutionBandRows(NamedTuple):
    """Complete raw rows and their exact source-declared band coordinate."""

    coordinate_law: str
    rows: PackedBasisRows
    statistical_class_coordinates: torch.Tensor
    band_coordinates: torch.Tensor


class DeviceResolutionBandMoments(NamedTuple):
    """Compact sufficient statistics retained on the analysis device."""

    statistical_class_coordinates: torch.Tensor
    band_coordinates: torch.Tensor
    complete_row_counts: torch.Tensor
    live_scalar_counts: torch.Tensor
    live_scalar_sums: torch.Tensor
    live_scalar_squared_sums: torch.Tensor


class DeviceSourceBandPopulation(NamedTuple):
    """One configured source member's complete evaluation population."""

    source_member: str
    coordinate_law: str
    source_identities: tuple[int, ...]
    moments: DeviceResolutionBandMoments


class RetainedResolutionBand(NamedTuple):
    statistical_class_id: int
    coordinate: int
    complete_row_count: int
    live_scalar_count: int
    mean: float
    population_standard_deviation: float


class RetainedSourceBandPopulation(NamedTuple):
    source_member: str
    coordinate_law: str
    source_identities: tuple[int, ...]
    bands: tuple[RetainedResolutionBand, ...]


class FigureBandRow(NamedTuple):
    source_ordinal: int
    source_member: str
    coordinate_law: str
    band: RetainedResolutionBand


def source_resolution_band_rows(
    source_case: TaskBasisSourceCase,
    analyzed: object,
) -> SourceResolutionBandRows:
    """Select the source-declared resolution coordinate exactly once."""

    match source_case, analyzed:
        case (
            AudioChirpletConfig(),
            AnalyzedAudioChirpletSource(complete=complete),
        ):
            rows = complete.complete_rows
            boundary = audio_chirplet_coefficient_row_boundary(rows)
            return SourceResolutionBandRows(
                coordinate_law=boundary.coordinate_law,
                rows=rows,
                statistical_class_coordinates=(
                    boundary.statistical_coordinates.statistical_class_ids
                ),
                band_coordinates=(
                    boundary.statistical_coordinates.resolution_band_ids
                ),
            )
        case HaarTaskBasisConfig(), HaarCoefficientRelation(rows=rows):
            boundary = haar_coefficient_row_boundary(rows)
            return SourceResolutionBandRows(
                coordinate_law=boundary.coordinate_law,
                rows=rows,
                statistical_class_coordinates=(
                    boundary.statistical_coordinates.statistical_class_ids
                ),
                band_coordinates=(
                    boundary.statistical_coordinates.resolution_band_ids
                ),
            )
        case (
            MotionChirpletConfig(),
            AnalyzedMotionChirpletSource(complete=complete),
        ):
            rows = complete.complete_rows
            boundary = finite_product_chirplet_coefficient_row_boundary(rows)
            return SourceResolutionBandRows(
                coordinate_law=boundary.coordinate_law,
                rows=rows,
                statistical_class_coordinates=(
                    boundary.statistical_coordinates.statistical_class_ids
                ),
                band_coordinates=(
                    boundary.statistical_coordinates.resolution_band_ids
                ),
            )
        case (
            PulseEchoConfig(),
            AnalyzedPulseEchoSource(complete=complete),
        ):
            rows = complete.complete_rows
            boundary = finite_product_chirplet_coefficient_row_boundary(rows)
            return SourceResolutionBandRows(
                coordinate_law=boundary.coordinate_law,
                rows=rows,
                statistical_class_coordinates=(
                    boundary.statistical_coordinates.statistical_class_ids
                ),
                band_coordinates=(
                    boundary.statistical_coordinates.resolution_band_ids
                ),
            )
        case unsupported:
            raise TypeError(
                "unsupported source-declared resolution-band relation "
                f"{unsupported!r}"
            )


def device_resolution_band_moments(
    relation: SourceResolutionBandRows,
) -> DeviceResolutionBandMoments:
    """Reduce complete raw live scalars without leaving the device."""

    population_coordinates, inverse = torch.unique(
        torch.stack(
            (
                relation.statistical_class_coordinates,
                relation.band_coordinates,
            ),
            dim=1,
        ),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    statistical_class_coordinates = population_coordinates[:, 0]
    band_coordinates = population_coordinates[:, 1]
    band_count = band_coordinates.shape[0]
    values = relation.rows.values
    lane_ordinals = torch.arange(
        values.shape[1],
        dtype=torch.int64,
        device=values.device,
    )
    live_lanes = lane_ordinals[None, :].lt(
        relation.rows.valid_counts[:, None]
    )
    live_values = torch.where(live_lanes, values, 0.0)
    row_sums = live_values.sum(1, dtype=torch.float64)
    row_squared_sums = live_values.square().sum(1, dtype=torch.float64)
    complete_row_counts = torch.bincount(inverse, minlength=band_count)
    live_scalar_counts = torch.zeros(
        band_count,
        dtype=torch.int64,
        device=values.device,
    ).index_add(0, inverse, relation.rows.valid_counts.to(torch.int64))
    live_scalar_sums = torch.zeros(
        band_count,
        dtype=torch.float64,
        device=values.device,
    ).index_add(0, inverse, row_sums)
    live_scalar_squared_sums = torch.zeros_like(live_scalar_sums).index_add(
        0,
        inverse,
        row_squared_sums,
    )
    return DeviceResolutionBandMoments(
        statistical_class_coordinates,
        band_coordinates,
        complete_row_counts,
        live_scalar_counts,
        live_scalar_sums,
        live_scalar_squared_sums,
    )


def device_audio_resolution_band_chunk_moments(
    chunk: AudioCompleteFrameRowChunk,
) -> DeviceResolutionBandMoments:
    """Immediately reduce one source-owned family/rate row chunk."""

    values = chunk.values
    lane_ordinals = torch.arange(
        values.shape[1],
        dtype=torch.int64,
        device=values.device,
    )
    valid_counts = chunk.runtime_scalar_counts.index_select(
        0,
        chunk.document_ids,
    )
    live_lanes = lane_ordinals[None, :].lt(valid_counts[:, None])
    live_values = torch.where(live_lanes, values, 0.0)
    coordinates = audio_chirplet_row_statistical_coordinates(
        torch.full(
            (1,),
            chunk.window_family,
            dtype=torch.int64,
            device=values.device,
        )
    )
    return DeviceResolutionBandMoments(
        statistical_class_coordinates=coordinates.statistical_class_ids,
        band_coordinates=coordinates.resolution_band_ids,
        complete_row_counts=torch.full(
            (1,),
            values.shape[0],
            dtype=torch.int64,
            device=values.device,
        ),
        live_scalar_counts=valid_counts.sum(dtype=torch.int64).reshape(1),
        live_scalar_sums=live_values.sum(dtype=torch.float64).reshape(1),
        live_scalar_squared_sums=(
            live_values.square().sum(dtype=torch.float64).reshape(1)
        ),
    )


def combine_device_resolution_band_moments(
    populations: Sequence[DeviceResolutionBandMoments],
) -> DeviceResolutionBandMoments:
    """Combine identity-local sufficient statistics on their source device."""

    coordinates = torch.cat(
        tuple(
            torch.stack(
                (
                    population.statistical_class_coordinates,
                    population.band_coordinates,
                ),
                dim=1,
            )
            for population in populations
        )
    )
    population_coordinates, inverse = torch.unique(
        coordinates,
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    statistical_class_coordinates = population_coordinates[:, 0]
    band_coordinates = population_coordinates[:, 1]
    band_count = band_coordinates.shape[0]
    first = populations[0]
    complete_row_counts = torch.zeros(
        band_count,
        dtype=torch.int64,
        device=first.band_coordinates.device,
    )
    live_scalar_counts = torch.zeros_like(complete_row_counts)
    live_scalar_sums = torch.zeros(
        band_count,
        dtype=torch.float64,
        device=first.band_coordinates.device,
    )
    live_scalar_squared_sums = torch.zeros_like(live_scalar_sums)
    population_offsets = []
    preceding = 0
    for population in populations:
        count = population.band_coordinates.shape[0]
        population_offsets.append(inverse[preceding : preceding + count])
        preceding += count
    for population, destinations in zip(
        populations,
        population_offsets,
        strict=True,
    ):
        complete_row_counts.index_add_(
            0,
            destinations,
            population.complete_row_counts,
        )
        live_scalar_counts.index_add_(
            0,
            destinations,
            population.live_scalar_counts,
        )
        live_scalar_sums.index_add_(
            0,
            destinations,
            population.live_scalar_sums,
        )
        live_scalar_squared_sums.index_add_(
            0,
            destinations,
            population.live_scalar_squared_sums,
        )
    return DeviceResolutionBandMoments(
        statistical_class_coordinates,
        band_coordinates,
        complete_row_counts,
        live_scalar_counts,
        live_scalar_sums,
        live_scalar_squared_sums,
    )


def measure_source_resolution_band_population(
    member: TaskBasisSourceMember,
    source: object,
    model_configuration: Mapping[str, object],
    device: torch.device,
    source_identities: Sequence[int],
) -> DeviceSourceBandPopulation:
    """Analyze each configured evaluation identity and retain device moments."""

    match member.source_case:
        case AudioChirpletConfig() as chirplet:
            audio_identity_moments = []
            for source_identity in source_identities:
                clips = sample_audio_chirplet_source(
                    source,
                    member.source_configuration,
                    device,
                    (int(source_identity),),
                )
                audio_identity_moments.append(
                    combine_device_resolution_band_moments(
                        tuple(
                            map(
                                device_audio_resolution_band_chunk_moments,
                                audio_complete_frame_row_chunks(clips, chirplet),
                            )
                        )
                    )
                )
            return DeviceSourceBandPopulation(
                member.name,
                AUDIO_CHIRPLET_POPULATION_COORDINATE_LAW,
                tuple(int(value) for value in source_identities),
                combine_device_resolution_band_moments(audio_identity_moments),
            )
        case _:
            pass

    identity_moments = []
    coordinate_laws = []
    for source_identity in source_identities:
        analyzed = analyze_task_basis_source(
            member.source_case,
            source,
            model_configuration,
            member.source_configuration,
            device,
            (int(source_identity),),
        )
        relation = source_resolution_band_rows(member.source_case, analyzed)
        coordinate_laws.append(relation.coordinate_law)
        identity_moments.append(device_resolution_band_moments(relation))
    return DeviceSourceBandPopulation(
        member.name,
        coordinate_laws[0],
        tuple(int(value) for value in source_identities),
        combine_device_resolution_band_moments(identity_moments),
    )


def retain_source_band_population(
    population: DeviceSourceBandPopulation,
) -> RetainedSourceBandPopulation:
    """Move only compact sufficient statistics to host storage."""

    moments = population.moments
    scalar_counts = moments.live_scalar_counts.to(torch.float64)
    means = moments.live_scalar_sums / scalar_counts
    variances = (
        moments.live_scalar_squared_sums / scalar_counts - means.square()
    ).clamp_min(0.0)
    class_coordinates = (
        moments.statistical_class_coordinates.to("cpu").tolist()
    )
    coordinates = moments.band_coordinates.to("cpu").tolist()
    row_counts = moments.complete_row_counts.to("cpu").tolist()
    retained_scalar_counts = moments.live_scalar_counts.to("cpu").tolist()
    retained_means = means.to("cpu").tolist()
    standard_deviations = variances.sqrt().to("cpu").tolist()
    return RetainedSourceBandPopulation(
        population.source_member,
        population.coordinate_law,
        population.source_identities,
        tuple(
            RetainedResolutionBand(
                int(statistical_class_id),
                int(coordinate),
                int(row_count),
                int(scalar_count),
                float(mean),
                float(standard_deviation),
            )
            for (
                statistical_class_id,
                coordinate,
                row_count,
                scalar_count,
                mean,
                standard_deviation,
            ) in zip(
                class_coordinates,
                coordinates,
                row_counts,
                retained_scalar_counts,
                retained_means,
                standard_deviations,
                strict=True,
            )
        ),
    )


def source_band_population_receipt(
    configuration_reference: str,
    device: torch.device,
    populations: Sequence[RetainedSourceBandPopulation],
    figure_reference: str,
    source_revision: str,
    retention_invocation_sha256: str,
) -> dict[str, object]:
    """Serialize one compact relation; no population-sized rows are retained."""

    return {
        "format": RECEIPT_FORMAT,
        "configuration": configuration_reference,
        "device": str(device),
        "source_revision": source_revision,
        "retention_invocation_sha256": retention_invocation_sha256,
        "input_relation": "complete_raw_coefficient_rows",
        "scalar_relation": "source_declared_live_value_prefix",
        "members": [
            {
                "source_member": population.source_member,
                "coordinate_law": population.coordinate_law,
                "source_identities": list(population.source_identities),
                "bands": [
                    {
                        "statistical_class_id": band.statistical_class_id,
                        "coordinate": band.coordinate,
                        "complete_row_count": band.complete_row_count,
                        "live_scalar_count": band.live_scalar_count,
                        "mean": band.mean,
                        "population_standard_deviation": (
                            band.population_standard_deviation
                        ),
                    }
                    for band in population.bands
                ],
            }
            for population in populations
        ],
        "figure": figure_reference,
    }


def _figure_band_rows(
    populations: Sequence[RetainedSourceBandPopulation],
) -> tuple[FigureBandRow, ...]:
    rows = []
    for source_ordinal, population in enumerate(populations):
        for band in population.bands:
            rows.append(
                FigureBandRow(
                    source_ordinal,
                    population.source_member,
                    population.coordinate_law,
                    band,
                )
            )
    return tuple(rows)


def source_band_population_svg(
    populations: Sequence[RetainedSourceBandPopulation],
) -> str:
    """Render a fixed-size view from retained compact statistics only."""

    width = 1280
    height = 860
    left = 430.0
    right = 1220.0
    top = 108.0
    bottom = 54.0
    rows = _figure_band_rows(populations)
    row_pitch = (height - top - bottom) / max(len(rows), 1)
    logarithmic_standard_deviations = tuple(
        math.log10(max(row.band.population_standard_deviation, 1.0e-30))
        for row in rows
    )
    minimum_logarithm = min(logarithmic_standard_deviations)
    maximum_logarithm = max(logarithmic_standard_deviations)
    logarithm_span = max(maximum_logarithm - minimum_logarithm, 1.0e-12)
    colors = ("#4fb3ff", "#ff7ab6", "#ffd166", "#68d391")
    fragments = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="#111827"/>',
        (
            '<text x="42" y="42" fill="#f8fafc" font-size="25" '
            'font-family="sans-serif">Complete raw coefficient populations '
            'by source-declared resolution band</text>'
        ),
        (
            '<text x="42" y="72" fill="#b7c2d0" font-size="14" '
            'font-family="sans-serif">bar length = log10 population standard '
            'deviation; labels retain exact mean, standard deviation, live '
            'scalar count, and complete row count</text>'
        ),
        (
            f'<line x1="{left:.1f}" y1="{top - 18:.1f}" x2="{right:.1f}" '
            f'y2="{top - 18:.1f}" stroke="#526174" stroke-width="1"/>'
        ),
    ]
    preceding_source_ordinal = -1
    for ordinal, (row, log_std) in enumerate(
        zip(rows, logarithmic_standard_deviations, strict=True)
    ):
        y = top + (ordinal + 0.5) * row_pitch
        bar_limit = left + (
            (log_std - minimum_logarithm) / logarithm_span * (right - left)
        )
        color = colors[row.source_ordinal % len(colors)]
        match row.source_ordinal == preceding_source_ordinal:
            case True:
                source_label = ""
            case False:
                source_label = escape(row.source_member)
                preceding_source_ordinal = row.source_ordinal
        band_label = escape(
            f"class {row.band.statistical_class_id}; "
            f"{row.coordinate_law} = {row.band.coordinate}"
        )
        metric_label = escape(
            f"mean {row.band.mean:.7g}   std "
            f"{row.band.population_standard_deviation:.7g}   "
            f"n {row.band.live_scalar_count:,} scalars / "
            f"{row.band.complete_row_count:,} rows"
        )
        fragments.extend(
            (
                (
                    f'<text x="42" y="{y - 8:.1f}" fill="{color}" '
                    f'font-size="16" font-family="sans-serif">'
                    f"{source_label}</text>"
                ),
                (
                    f'<text x="42" y="{y + 12:.1f}" fill="#dce5ef" '
                    f'font-size="13" font-family="monospace">'
                    f"{band_label}</text>"
                ),
                (
                    f'<rect x="{left:.1f}" y="{y - 8:.1f}" '
                    f'width="{max(bar_limit - left, 2.0):.1f}" height="15" '
                    f'rx="3" fill="{color}" opacity="0.82"/>'
                ),
                (
                    f'<text x="{left + 8:.1f}" y="{y + 25:.1f}" '
                    f'fill="#e5edf6" font-size="12" '
                    f'font-family="monospace">{metric_label}</text>'
                ),
            )
        )
    fragments.extend(
        (
            (
                f'<text x="{left:.1f}" y="{height - 20}" fill="#9aa9ba" '
                f'font-size="12" font-family="sans-serif">'
                f"10^{minimum_logarithm:.3g}</text>"
            ),
            (
                f'<text x="{right:.1f}" y="{height - 20}" fill="#9aa9ba" '
                f'font-size="12" text-anchor="end" font-family="sans-serif">'
                f"10^{maximum_logarithm:.3g}</text>"
            ),
            "</svg>",
        )
    )
    return "".join(fragments)


__all__ = [
    "DeviceResolutionBandMoments",
    "DeviceSourceBandPopulation",
    "RECEIPT_FORMAT",
    "RetainedResolutionBand",
    "RetainedSourceBandPopulation",
    "combine_device_resolution_band_moments",
    "device_audio_resolution_band_chunk_moments",
    "device_resolution_band_moments",
    "measure_source_resolution_band_population",
    "retain_source_band_population",
    "source_band_population_receipt",
    "source_band_population_svg",
    "source_resolution_band_rows",
]
