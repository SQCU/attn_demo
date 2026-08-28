"""Sparse population preconditioning for explicit coefficient row classes.

The source configuration declares only observed ``(statistical class,
resolution band)`` rows and one measured population standard deviation for
each row.  Complete coefficient rows carry the two declared coordinates, and
binding lowers those coordinates to a foreign key into the sparse population
relation.  Neither graph refinement stage nor any model-visible source tag is
used to construct this relation.

Document-local support RMS is deliberately absent.  It belongs to
epsilon-ZTC significance and cannot supply the population ``c_in``/``c_out``
operand defined here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Literal, NamedTuple

import torch


CoefficientPopulationPreconditioningLaw = Literal[
    "edm_population_standard_deviation_by_statistical_class_and_resolution_band_v1"
]
COEFFICIENT_POPULATION_PRECONDITIONING_LAW = (
    "edm_population_standard_deviation_by_"
    "statistical_class_and_resolution_band_v1"
)
CoefficientRowPopulationCoordinateLaw = Literal[
    "basis_round_address_column_0",
    "window_family_address_column_0",
    "declared_finite_product_analysis_band",
]


class CoefficientPopulationSigmaEntry(NamedTuple):
    """One observed statistical class and resolution-band population."""

    statistical_class_id: int
    resolution_band_id: int
    population_standard_deviation: float


class CoefficientPopulationPreconditioning(NamedTuple):
    """Configuration-owned sparse population sigma relation."""

    law: CoefficientPopulationPreconditioningLaw
    entries: tuple[CoefficientPopulationSigmaEntry, ...]


class PackedCoefficientPopulationSigma(NamedTuple):
    """Device columns for the sparse configured population relation."""

    statistical_class_ids: torch.Tensor
    resolution_band_ids: torch.Tensor
    population_standard_deviations: torch.Tensor


class PackedCoefficientRowStatisticalCoordinates(NamedTuple):
    """Source-declared statistical coordinates for complete coefficient rows."""

    statistical_class_ids: torch.Tensor
    resolution_band_ids: torch.Tensor


class PackedCoefficientRowBoundary(NamedTuple):
    """Source-declared affine operands aligned with complete coefficient rows."""

    coordinate_law: CoefficientRowPopulationCoordinateLaw
    projection_family_ids: torch.Tensor
    statistical_coordinates: PackedCoefficientRowStatisticalCoordinates


class PackedCoefficientPreconditioning(NamedTuple):
    """One exact complete-row foreign-key binding to a population relation."""

    population: PackedCoefficientPopulationSigma
    complete_row_coordinates: PackedCoefficientRowStatisticalCoordinates
    complete_row_sigma_positions: torch.Tensor


def _population_sigma_entry(
    values: object,
) -> CoefficientPopulationSigmaEntry:
    match values:
        case {
            "statistical_class_id": int() as statistical_class_id,
            "resolution_band_id": int() as resolution_band_id,
            "population_standard_deviation": (
                int() | float() as population_standard_deviation
            ),
        }:
            sigma = float(population_standard_deviation)
            match (sigma > 0.0, math.isfinite(sigma)):
                case (True, True):
                    return CoefficientPopulationSigmaEntry(
                        statistical_class_id=statistical_class_id,
                        resolution_band_id=resolution_band_id,
                        population_standard_deviation=sigma,
                    )
                case _:
                    raise ValueError(
                        "coefficient population standard deviation must be "
                        f"positive, received {sigma!r}"
                    )
        case unsupported:
            raise TypeError(
                "unsupported coefficient population sigma entry "
                f"{unsupported!r}"
            )


def coefficient_population_preconditioning_from_mapping(
    values: Mapping[str, object],
) -> CoefficientPopulationPreconditioning:
    """Parse one exact sparse population relation without implicit entries."""

    match values:
        case {
            "law": (
                "edm_population_standard_deviation_by_statistical_class_and_resolution_band_v1"
            ),
            "entries": list() as entry_values,
        }:
            entries = tuple(
                _population_sigma_entry(entry) for entry in entry_values
            )
        case unsupported:
            raise TypeError(
                "unsupported coefficient population preconditioning "
                f"{unsupported!r}"
            )

    match entries:
        case ():
            raise ValueError(
                "coefficient population preconditioning requires at least "
                "one observed relation row"
            )
        case _:
            pass

    keys = tuple(
        (entry.statistical_class_id, entry.resolution_band_id)
        for entry in entries
    )
    match len(keys) == len(set(keys)):
        case True:
            return CoefficientPopulationPreconditioning(
                law=(
                    "edm_population_standard_deviation_by_statistical_class_and_resolution_band_v1"
                ),
                entries=entries,
            )
        case False:
            raise ValueError(
                "coefficient population preconditioning contains duplicate "
                f"statistical-class/resolution-band rows: {keys!r}"
            )


def pack_coefficient_population_sigma(
    preconditioning: CoefficientPopulationPreconditioning,
    reference_values: torch.Tensor,
) -> PackedCoefficientPopulationSigma:
    """Lower configured entry order verbatim onto the coefficient device."""

    return PackedCoefficientPopulationSigma(
        statistical_class_ids=torch.tensor(
            tuple(
                entry.statistical_class_id
                for entry in preconditioning.entries
            ),
            dtype=torch.int64,
            device=reference_values.device,
        ),
        resolution_band_ids=torch.tensor(
            tuple(entry.resolution_band_id for entry in preconditioning.entries),
            dtype=torch.int64,
            device=reference_values.device,
        ),
        population_standard_deviations=torch.tensor(
            tuple(
                entry.population_standard_deviation
                for entry in preconditioning.entries
            ),
            dtype=torch.float64,
            device=reference_values.device,
        ),
    )


def bind_coefficient_population_preconditioning(
    population: PackedCoefficientPopulationSigma,
    complete_row_coordinates: PackedCoefficientRowStatisticalCoordinates,
) -> PackedCoefficientPreconditioning:
    """Bind every complete row to exactly one sparse population table row.

    Missing and duplicate matches are rejected at this source-side lowering
    boundary.  There is no identity sigma, nearest band, source-name branch,
    graph-stage inference, or other fallback.
    """

    match (
        population.statistical_class_ids.ndim,
        population.resolution_band_ids.ndim,
        population.population_standard_deviations.ndim,
        complete_row_coordinates.statistical_class_ids.ndim,
        complete_row_coordinates.resolution_band_ids.ndim,
    ):
        case (1, 1, 1, 1, 1):
            pass
        case unsupported:
            raise ValueError(
                "coefficient population and complete-row relation columns "
                f"must be rank one, received ranks {unsupported!r}"
            )

    match (
        population.statistical_class_ids.shape
        == population.resolution_band_ids.shape
        == population.population_standard_deviations.shape
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "coefficient population relation columns must have identical "
                "shape"
            )

    match population.statistical_class_ids.shape[0] > 0:
        case True:
            pass
        case False:
            raise ValueError(
                "coefficient population relation must contain at least one "
                "observed row"
            )

    match (
        complete_row_coordinates.statistical_class_ids.shape
        == complete_row_coordinates.resolution_band_ids.shape
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "complete-row statistical class and resolution-band columns "
                "must have identical shape"
            )

    matches = complete_row_coordinates.statistical_class_ids[:, None].eq(
        population.statistical_class_ids[None, :]
    ) & complete_row_coordinates.resolution_band_ids[:, None].eq(
        population.resolution_band_ids[None, :]
    )
    match_counts = matches.sum(1)
    match match_counts.eq(1).all().item():
        case True:
            sigma_positions = matches.to(torch.int64).argmax(1)
        case False:
            missing = torch.nonzero(match_counts.eq(0)).flatten().tolist()
            duplicated = torch.nonzero(match_counts.gt(1)).flatten().tolist()
            raise ValueError(
                "complete coefficient rows do not have exactly one population "
                "sigma relation; "
                f"missing row positions={missing!r}, "
                f"duplicate row positions={duplicated!r}"
            )

    return PackedCoefficientPreconditioning(
        population=population,
        complete_row_coordinates=complete_row_coordinates,
        complete_row_sigma_positions=sigma_positions,
    )


def bind_configured_coefficient_preconditioning(
    configuration: CoefficientPopulationPreconditioning,
    boundary: PackedCoefficientRowBoundary,
    reference_values: torch.Tensor,
) -> PackedCoefficientPreconditioning:
    """Lower and bind one configured sparse sigma relation on its row device."""

    return bind_coefficient_population_preconditioning(
        pack_coefficient_population_sigma(configuration, reference_values),
        boundary.statistical_coordinates,
    )


def selected_coefficient_sigma_positions(
    preconditioning: PackedCoefficientPreconditioning,
    complete_row_positions: torch.Tensor,
) -> torch.Tensor:
    """Transport source selection through the complete-row foreign key."""

    return preconditioning.complete_row_sigma_positions.index_select(
        0,
        complete_row_positions,
    )


def coefficient_population_sigmas(
    population: PackedCoefficientPopulationSigma,
    sigma_positions: torch.Tensor,
    reference_values: torch.Tensor,
) -> torch.Tensor:
    """Gather population sigmas in the coefficient value dtype and device."""

    return population.population_standard_deviations.index_select(
        0,
        sigma_positions,
    ).to(device=reference_values.device, dtype=reference_values.dtype)


def precondition_coefficient_values(
    values: torch.Tensor,
    population_sigmas: torch.Tensor,
) -> torch.Tensor:
    """Apply the no-noise EDM ``c_in = 1 / sigma`` boundary transform."""

    return values / population_sigmas[:, None]


def restore_coefficient_values(
    normalized_values: torch.Tensor,
    population_sigmas: torch.Tensor,
) -> torch.Tensor:
    """Apply the exact matching ``c_out = sigma`` boundary transform."""

    return normalized_values * population_sigmas[:, None]


__all__: Sequence[str] = (
    "COEFFICIENT_POPULATION_PRECONDITIONING_LAW",
    "CoefficientPopulationPreconditioning",
    "CoefficientPopulationPreconditioningLaw",
    "CoefficientPopulationSigmaEntry",
    "CoefficientRowPopulationCoordinateLaw",
    "PackedCoefficientPopulationSigma",
    "PackedCoefficientPreconditioning",
    "PackedCoefficientRowBoundary",
    "PackedCoefficientRowStatisticalCoordinates",
    "bind_coefficient_population_preconditioning",
    "bind_configured_coefficient_preconditioning",
    "coefficient_population_preconditioning_from_mapping",
    "coefficient_population_sigmas",
    "pack_coefficient_population_sigma",
    "precondition_coefficient_values",
    "restore_coefficient_values",
    "selected_coefficient_sigma_positions",
)
