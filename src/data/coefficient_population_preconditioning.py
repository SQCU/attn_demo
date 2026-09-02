"""Population preconditioning for explicit coefficient row classes.

Finite sources may declare observed ``(statistical class, resolution band)``
rows. Open-resolution sources instead declare one finite Chebyshev log-scale
function for each statistical class. Complete coefficient rows carry the two
declared coordinates and an analytic scale-covariant factor; binding lowers
either law to the same compact realized population relation and row foreign
key. Neither graph refinement stage nor any model-visible source tag is used.

Document-local support RMS is deliberately absent.  It belongs to
epsilon-ZTC significance and cannot supply the population ``c_in``/``c_out``
operand defined here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Literal, NamedTuple

import torch

from codec.literal_numeric import literal_integer, literal_real

from src.data.product_refinement import lexicographic_relation_order


CoefficientPopulationPreconditioningLaw = Literal[
    "edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1",
    "edm_scale_covariant_dyadic_chebyshev_log_population_root_mean_square_by_statistical_class_v1",
]
COEFFICIENT_POPULATION_PRECONDITIONING_LAW = (
    "edm_population_root_mean_square_by_"
    "statistical_class_and_resolution_band_v1"
)
SCALE_COVARIANT_POPULATION_PRECONDITIONING_LAW = (
    "edm_scale_covariant_dyadic_chebyshev_log_population_root_mean_square_by_"
    "statistical_class_v1"
)
class CoefficientPopulationSigmaEntry(NamedTuple):
    """One observed statistical class and resolution-band population."""

    statistical_class_id: int
    resolution_band_id: int
    population_root_mean_square: float


class CoefficientPopulationScaleFunctionEntry(NamedTuple):
    """One complete-domain population law for a statistical class."""

    statistical_class_id: int
    log_scale_covariant_population_root_mean_square_chebyshev_coefficients: tuple[
        float, ...
    ]


class CoefficientPopulationPreconditioning(NamedTuple):
    """One fixed source-population conditioning relation."""

    law: CoefficientPopulationPreconditioningLaw
    entries: tuple[
        CoefficientPopulationSigmaEntry | CoefficientPopulationScaleFunctionEntry,
        ...,
    ]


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
    """Source-declared population coordinates and covariant row measure.

    ``scale_covariant_factors`` maps raw discrete coefficients to the
    source-declared scale-covariant population coordinates. A complete-domain
    functional law consumes it while the finite sparse-table law remains in
    its already-measured raw coefficient coordinates.
    """

    statistical_coordinates: PackedCoefficientRowStatisticalCoordinates
    scale_covariant_factors: torch.Tensor


class PackedCoefficientPreconditioning(NamedTuple):
    """One exact complete-row foreign-key binding to a population relation."""

    population: PackedCoefficientPopulationSigma
    complete_row_sigma_positions: torch.Tensor


def _population_sigma_entry(
    values: object,
) -> CoefficientPopulationSigmaEntry:
    match values:
        case {
            "statistical_class_id": statistical_class_value,
            "resolution_band_id": resolution_band_value,
            "population_root_mean_square": population_root_mean_square,
            **remaining,
        } if not remaining:
            statistical_class_id = literal_integer(
                statistical_class_value,
                "coefficient statistical class",
            )
            resolution_band_id = literal_integer(
                resolution_band_value,
                "coefficient resolution band",
            )
            sigma = literal_real(
                population_root_mean_square,
                "coefficient population root mean square",
            )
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


def _finite_real_tuple(values: object, name: str) -> tuple[float, ...]:
    match values:
        case list() as items:
            result = tuple(literal_real(item, name) for item in items)
        case unsupported:
            raise TypeError(f"unsupported {name} {unsupported!r}")
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _population_scale_function_entry(
    values: object,
) -> CoefficientPopulationScaleFunctionEntry:
    match values:
        case {
            "statistical_class_id": statistical_class_value,
            "log_scale_covariant_population_root_mean_square_chebyshev_coefficients": (
                coefficient_values
            ),
            **remaining,
        } if not remaining:
            statistical_class_id = literal_integer(
                statistical_class_value,
                "coefficient statistical class",
            )
            coefficients = _finite_real_tuple(
                coefficient_values,
                "log scale-covariant population RMS Chebyshev coefficients",
            )
        case unsupported:
            raise TypeError(
                "unsupported coefficient population scale-function entry "
                f"{unsupported!r}"
            )
    if not coefficients:
        raise ValueError(
            "scale-function entry requires at least one Chebyshev coefficient"
        )
    return CoefficientPopulationScaleFunctionEntry(
        statistical_class_id,
        coefficients,
    )


def coefficient_population_preconditioning_from_mapping(
    values: Mapping[str, object],
) -> CoefficientPopulationPreconditioning:
    """Parse one exact sparse population relation without implicit entries."""

    match values:
        case {
            "law": (
                "edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1"
            ),
            "entries": list() as entry_values,
            **remaining,
        } if not remaining:
            entries = tuple(
                _population_sigma_entry(entry) for entry in entry_values
            )
            law: CoefficientPopulationPreconditioningLaw = (
                "edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1"
            )
            keys = tuple(
                (entry.statistical_class_id, entry.resolution_band_id)
                for entry in entries
            )
        case {
            "law": (
                "edm_scale_covariant_dyadic_chebyshev_log_population_root_mean_square_by_statistical_class_v1"
            ),
            "entries": list() as entry_values,
            **remaining,
        } if not remaining:
            entries = tuple(
                _population_scale_function_entry(entry)
                for entry in entry_values
            )
            law = (
                "edm_scale_covariant_dyadic_chebyshev_log_population_root_mean_square_by_statistical_class_v1"
            )
            keys = tuple(entry.statistical_class_id for entry in entries)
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

    match len(keys) == len(set(keys)):
        case True:
            return CoefficientPopulationPreconditioning(
                law=law,
                entries=entries,
            )
        case False:
            raise ValueError(
                "coefficient population preconditioning contains duplicate "
                f"statistical-class/resolution-band rows: {keys!r}"
            )


def _pack_coefficient_population_sigma(
    preconditioning: CoefficientPopulationPreconditioning,
    device: torch.device,
) -> PackedCoefficientPopulationSigma:
    """Lower configured entry order verbatim onto the coefficient device."""

    return PackedCoefficientPopulationSigma(
        statistical_class_ids=torch.tensor(
            tuple(
                entry.statistical_class_id
                for entry in preconditioning.entries
            ),
            dtype=torch.int64,
            device=device,
        ),
        resolution_band_ids=torch.tensor(
            tuple(entry.resolution_band_id for entry in preconditioning.entries),
            dtype=torch.int64,
            device=device,
        ),
        population_root_mean_squares=torch.tensor(
            tuple(
                entry.population_root_mean_square
                for entry in preconditioning.entries
            ),
            dtype=torch.float64,
            device=device,
        ),
    )


def _chebyshev_log_population_scale(
    bands: torch.Tensor,
    coefficients: tuple[float, ...],
) -> torch.Tensor:
    """Evaluate one bounded-basis log scale by the Clenshaw recurrence."""

    if len(coefficients) > 1 and bool(torch.any(bands < 1)):
        raise ValueError(
            "nonconstant dyadic Chebyshev population functions require "
            "resolution bands >= 1"
        )
    coordinates = torch.exp2(2.0 - bands.to(torch.float64)) - 1.0
    coefficient_values = torch.tensor(
        coefficients,
        dtype=torch.float64,
        device=bands.device,
    )
    following = torch.zeros_like(coordinates)
    second_following = torch.zeros_like(coordinates)
    for index in range(len(coefficients) - 1, 0, -1):
        coefficient = coefficient_values[index]
        current = (
            2.0 * coordinates * following
            - second_following
            + coefficient
        )
        second_following = following
        following = current
    return (
        coordinates * following
        - second_following
        + coefficient_values[0]
    )


def _bind_scale_covariant_coefficient_preconditioning(
    configuration: CoefficientPopulationPreconditioning,
    boundary: PackedCoefficientRowBoundary,
    device: torch.device,
) -> PackedCoefficientPreconditioning:
    """Materialize unique realized sigma rows from one complete-domain law."""

    coordinates = boundary.statistical_coordinates
    factors = boundary.scale_covariant_factors.to(
        dtype=torch.float64,
        device=device,
    )
    match (
        coordinates.statistical_class_ids.shape,
        coordinates.resolution_band_ids.shape,
        factors.shape,
    ):
        case (shape_a, shape_b, shape_c) if shape_a == shape_b == shape_c:
            pass
        case malformed:
            raise ValueError(
                "complete-row statistical coordinates and scale factors must "
                f"have identical shape, received {malformed!r}"
            )
    if not bool((torch.isfinite(factors) & factors.gt(0.0)).all().item()):
        raise ValueError(
            "complete-row scale-covariant factors must be finite and positive"
        )
    distinct_factors, factor_positions = torch.unique(
        factors,
        sorted=True,
        return_inverse=True,
    )
    realized, sigma_positions = torch.unique(
        torch.stack((
            coordinates.statistical_class_ids.to(
                dtype=torch.int64,
                device=device,
            ),
            coordinates.resolution_band_ids.to(
                dtype=torch.int64,
                device=device,
            ),
            factor_positions,
        ), dim=1),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    class_ids = realized[:, 0]
    bands = realized[:, 1]
    realized_factors = distinct_factors.index_select(0, realized[:, 2])
    log_scales = torch.empty_like(realized_factors)
    matched = torch.zeros_like(class_ids, dtype=torch.bool)
    for entry in configuration.entries:
        match entry:
            case CoefficientPopulationScaleFunctionEntry(
                statistical_class_id=class_id,
                log_scale_covariant_population_root_mean_square_chebyshev_coefficients=(
                    coefficients
                ),
            ):
                positions = torch.nonzero(class_ids.eq(class_id)).flatten()
                log_scales.index_copy_(
                    0,
                    positions,
                    _chebyshev_log_population_scale(
                        bands.index_select(0, positions),
                        coefficients,
                    ),
                )
                matched.index_fill_(0, positions, True)
            case malformed:
                raise TypeError(
                    "scale-covariant population law received a sparse-table "
                    f"entry {malformed!r}"
                )
    if not bool(matched.all().item()):
        missing_classes = torch.unique(class_ids[~matched]).to("cpu").tolist()
        raise ValueError(
            "complete coefficient rows lack a population scale function for "
            f"statistical classes {missing_classes!r}"
        )
    sigmas = torch.exp(log_scales) * realized_factors
    if not bool((torch.isfinite(sigmas) & sigmas.gt(0.0)).all().item()):
        raise ValueError(
            "realized coefficient population sigmas must be finite and positive"
        )
    return PackedCoefficientPreconditioning(
        population=PackedCoefficientPopulationSigma(
            statistical_class_ids=class_ids,
            resolution_band_ids=bands,
            population_root_mean_squares=sigmas,
        ),
        complete_row_sigma_positions=sigma_positions,
    )


def bind_configured_coefficient_preconditioning(
    configuration: CoefficientPopulationPreconditioning,
    boundary: PackedCoefficientRowBoundary,
    device: torch.device,
) -> PackedCoefficientPreconditioning:
    """Bind configured corpus RMS to every complete row exactly once.

    Missing and duplicate matches are rejected at this source-side lowering
    boundary.  There is no identity sigma, nearest band, source-name branch,
    graph-stage inference, or other fallback.
    """

    match configuration.law:
        case "edm_scale_covariant_dyadic_chebyshev_log_population_root_mean_square_by_statistical_class_v1":
            return _bind_scale_covariant_coefficient_preconditioning(
                configuration,
                boundary,
                device,
            )
        case "edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1":
            pass
        case unsupported:
            raise ValueError(
                f"unsupported coefficient population law {unsupported!r}"
            )

    population = _pack_coefficient_population_sigma(configuration, device)
    complete_row_coordinates = boundary.statistical_coordinates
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

    population_size = population.statistical_class_ids.shape[0]
    complete_row_size = complete_row_coordinates.statistical_class_ids.shape[0]
    relation_size = population_size + complete_row_size
    relation_keys = torch.stack(
        (
            torch.cat(
                (
                    population.statistical_class_ids,
                    complete_row_coordinates.statistical_class_ids,
                )
            ),
            torch.cat(
                (
                    population.resolution_band_ids,
                    complete_row_coordinates.resolution_band_ids,
                )
            ),
        ),
        dim=1,
    )
    relation_order = lexicographic_relation_order(relation_keys)
    ordered_keys = relation_keys.index_select(0, relation_order)
    ordered_group_starts = torch.ones(
        relation_size,
        dtype=torch.bool,
        device=relation_keys.device,
    )
    ordered_group_starts[1:] = ordered_keys[1:].ne(ordered_keys[:-1]).any(1)
    ordered_group_ids = ordered_group_starts.to(torch.int64).cumsum(0) - 1
    group_ids = torch.empty_like(ordered_group_ids)
    group_ids.scatter_(0, relation_order, ordered_group_ids)

    population_group_ids = group_ids[:population_size]
    complete_row_group_ids = group_ids[population_size:]
    population_counts_by_group = torch.bincount(
        population_group_ids,
        minlength=relation_size,
    )
    match_counts = population_counts_by_group.index_select(
        0,
        complete_row_group_ids,
    )
    match match_counts.eq(1).all().item():
        case True:
            population_positions_by_group = torch.zeros(
                relation_size,
                dtype=torch.int64,
                device=relation_keys.device,
            )
            population_positions_by_group.index_add_(
                0,
                population_group_ids,
                torch.arange(
                    population_size,
                    dtype=torch.int64,
                    device=relation_keys.device,
                ),
            )
            sigma_positions = population_positions_by_group.index_select(
                0,
                complete_row_group_ids,
            )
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
        complete_row_sigma_positions=sigma_positions,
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
    "SCALE_COVARIANT_POPULATION_PRECONDITIONING_LAW",
    "CoefficientPopulationPreconditioning",
    "CoefficientPopulationPreconditioningLaw",
    "CoefficientPopulationScaleFunctionEntry",
    "CoefficientPopulationSigmaEntry",
    "PackedCoefficientPopulationSigma",
    "PackedCoefficientPreconditioning",
    "PackedCoefficientRowBoundary",
    "PackedCoefficientRowStatisticalCoordinates",
    "bind_configured_coefficient_preconditioning",
    "coefficient_population_preconditioning_from_mapping",
    "coefficient_population_sigmas",
    "precondition_coefficient_values",
    "restore_coefficient_values",
)
