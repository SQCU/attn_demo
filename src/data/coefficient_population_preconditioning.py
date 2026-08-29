"""Sparse population preconditioning for explicit coefficient row classes.

The source configuration declares only observed ``(statistical class,
resolution band)`` rows and one measured population root-mean-square for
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

from .coefficient_population_online import (
    OnlineCoefficientPopulationState,
    OnlineStagePopulationState,
)
from typing import Literal, NamedTuple

import torch


CoefficientPopulationPreconditioningLaw = Literal[
    "edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1"
]
COEFFICIENT_POPULATION_PRECONDITIONING_LAW = (
    "edm_population_root_mean_square_by_"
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
    population_root_mean_square: float


class CoefficientPopulationPreconditioning(NamedTuple):
    """One declared population-conditioning law.

    ``online_state`` carries the run-lived mergeable second-moment
    accumulator for the online law; it is stream state, never a
    configuration constant, and is None only under the legacy configured
    law (which is retained solely to read old contracts).
    """

    law: str
    entries: tuple
    online_state: object


class PackedCoefficientPopulationSigma(NamedTuple):
    """Device columns for the sparse configured population relation."""

    statistical_class_ids: torch.Tensor
    resolution_band_ids: torch.Tensor
    population_root_mean_squares: torch.Tensor


class PackedCoefficientRowStatisticalCoordinates(NamedTuple):
    """Source-declared statistical coordinates for complete coefficient rows."""

    statistical_class_ids: torch.Tensor
    resolution_band_ids: torch.Tensor


class PackedCoefficientRowBoundary(NamedTuple):
    """Source-declared population coordinates for complete coefficient rows."""

    coordinate_law: CoefficientRowPopulationCoordinateLaw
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
            "population_root_mean_square": (
                int() | float() as population_root_mean_square
            ),
        }:
            sigma = float(population_root_mean_square)
            match (sigma > 0.0, math.isfinite(sigma)):
                case (True, True):
                    return CoefficientPopulationSigmaEntry(
                        statistical_class_id=statistical_class_id,
                        resolution_band_id=resolution_band_id,
                        population_root_mean_square=sigma,
                    )
                case _:
                    raise ValueError(
                        "coefficient population root mean square must be "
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
        case {"law": "online_population_root_mean_square_by_refinement_stage_v1"}:
            # Per-orbit law: the declared lattice symmetries act transitively
            # only within a refinement stage, so EDM normalization is
            # licensed per stage — the schedule's own quotient, never a
            # configured band table. Frozen entries cannot exist.
            return CoefficientPopulationPreconditioning(
                law="online_population_root_mean_square_by_refinement_stage_v1",
                entries=(),
                online_state=OnlineStagePopulationState(),
            )
        case {"law": "online_population_root_mean_square_v1"}:
            # Frozenness abolished: no configured entries exist or may
            # exist. The accumulator is born here, seeded exactly by the
            # first bound document (Parseval), and merged forever.
            return CoefficientPopulationPreconditioning(
                law="online_population_root_mean_square_v1",
                entries=(),
                online_state=OnlineCoefficientPopulationState(),
            )
        case {
            "law": (
                "edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1"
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
                    "edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1"
                ),
                entries=entries,
                online_state=None,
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
        population_root_mean_squares=torch.tensor(
            tuple(
                entry.population_root_mean_square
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
        population.population_root_mean_squares.ndim,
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
        == population.population_root_mean_squares.shape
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
    live_scalar_counts: torch.Tensor,
    refinement_stages: torch.Tensor,
) -> PackedCoefficientPreconditioning:
    """Bind the declared conditioning law on the coefficient row device.

    Under the online law the accumulator first observes this document's
    live scalars (so the very first bind is exact by Parseval — one sample
    is already a population) and the bound sigma is the running population
    RMS of every scalar the run has seen. Under the legacy configured law
    the frozen entries are lowered verbatim; that path exists only to read
    contracts recorded before frozenness was abolished.
    """

    match configuration.law:
        case "online_population_root_mean_square_by_refinement_stage_v1":
            configuration.online_state.observe_rows_(
                reference_values,
                live_scalar_counts,
                refinement_stages,
            )
            sigmas = configuration.online_state.stage_root_mean_squares()
            stage_count = len(sigmas)
            return PackedCoefficientPreconditioning(
                population=PackedCoefficientPopulationSigma(
                    statistical_class_ids=torch.zeros(
                        stage_count,
                        dtype=torch.int64,
                        device=reference_values.device,
                    ),
                    resolution_band_ids=torch.arange(
                        stage_count,
                        dtype=torch.int64,
                        device=reference_values.device,
                    ),
                    population_root_mean_squares=torch.tensor(
                        sigmas,
                        dtype=torch.float64,
                        device=reference_values.device,
                    ),
                ),
                complete_row_coordinates=boundary.statistical_coordinates,
                complete_row_sigma_positions=refinement_stages.to(
                    torch.int64
                ).clamp_(0, stage_count - 1),
            )
        case "online_population_root_mean_square_v1":
            configuration.online_state.observe_rows_(
                reference_values,
                live_scalar_counts,
            )
            sigma = configuration.online_state.population_root_mean_square()
            # The online population relation is the trivial one-row
            # relation: Parseval makes the stream-global second moment the
            # exact conditioning operand, so every complete row keys to the
            # single accumulator row. Declared boundary coordinates are
            # carried through verbatim for provenance, never joined on —
            # banded sigma tables are the abolished want.
            row_count = (
                boundary.statistical_coordinates.statistical_class_ids.shape[0]
            )
            return PackedCoefficientPreconditioning(
                population=PackedCoefficientPopulationSigma(
                    statistical_class_ids=torch.zeros(
                        1,
                        dtype=torch.int64,
                        device=reference_values.device,
                    ),
                    resolution_band_ids=torch.zeros(
                        1,
                        dtype=torch.int64,
                        device=reference_values.device,
                    ),
                    population_root_mean_squares=torch.tensor(
                        (sigma,),
                        dtype=torch.float64,
                        device=reference_values.device,
                    ),
                ),
                complete_row_coordinates=boundary.statistical_coordinates,
                complete_row_sigma_positions=torch.zeros(
                    row_count,
                    dtype=torch.int64,
                    device=reference_values.device,
                ),
            )
        case _:
            return bind_coefficient_population_preconditioning(
                pack_coefficient_population_sigma(
                    configuration, reference_values
                ),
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

    return population.population_root_mean_squares.index_select(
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
