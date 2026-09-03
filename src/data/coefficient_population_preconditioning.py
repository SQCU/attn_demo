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


class _SparsePopulationProgram(NamedTuple):
    """Configuration-realized indexed sparse population relation."""

    population_statistical_class_ids: torch.Tensor
    population_resolution_band_ids: torch.Tensor
    population_root_mean_squares: torch.Tensor
    lookup_statistical_class_ids: torch.Tensor
    lookup_class_offsets: torch.Tensor
    lookup_resolution_band_ids: torch.Tensor
    lookup_population_positions: torch.Tensor
    maximum_band_search_steps: int


class _ScaleFunctionPopulationProgram(NamedTuple):
    """Configuration-realized class index and rectangular polynomial."""

    statistical_class_ids: torch.Tensor
    coefficient_rows: torch.Tensor
    maximum_coefficient_count: int


class CoefficientPopulationPreconditioning(NamedTuple):
    """One compiled fixed source-population conditioning relation."""

    law: CoefficientPopulationPreconditioningLaw
    program: _SparsePopulationProgram | _ScaleFunctionPopulationProgram


class PackedCoefficientPopulationSigma(NamedTuple):
    """Device columns for configured or directly realized population rows."""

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


def _compile_sparse_population_program(
    entries: tuple[CoefficientPopulationSigmaEntry, ...],
) -> _SparsePopulationProgram:
    """Compile config order plus a class-segmented band search on the CPU."""

    indexed = tuple(enumerate(entries))
    ordered = tuple(
        sorted(
            indexed,
            key=lambda item: (
                item[1].statistical_class_id,
                item[1].resolution_band_id,
            ),
        )
    )
    class_ids = tuple(
        sorted({entry.statistical_class_id for entry in entries})
    )
    class_counts = {
        class_id: sum(
            entry.statistical_class_id == class_id for entry in entries
        )
        for class_id in class_ids
    }
    class_offsets = [0]
    for class_id in class_ids:
        class_offsets.append(class_offsets[-1] + class_counts[class_id])
    maximum_band_count = max(class_counts.values())
    return _SparsePopulationProgram(
        population_statistical_class_ids=torch.tensor(
            tuple(entry.statistical_class_id for entry in entries),
            dtype=torch.int64,
        ),
        population_resolution_band_ids=torch.tensor(
            tuple(entry.resolution_band_id for entry in entries),
            dtype=torch.int64,
        ),
        population_root_mean_squares=torch.tensor(
            tuple(entry.population_root_mean_square for entry in entries),
            dtype=torch.float64,
        ),
        lookup_statistical_class_ids=torch.tensor(class_ids, dtype=torch.int64),
        lookup_class_offsets=torch.tensor(class_offsets, dtype=torch.int64),
        lookup_resolution_band_ids=torch.tensor(
            tuple(entry.resolution_band_id for _, entry in ordered),
            dtype=torch.int64,
        ),
        lookup_population_positions=torch.tensor(
            tuple(position for position, _ in ordered),
            dtype=torch.int64,
        ),
        maximum_band_search_steps=max(1, maximum_band_count.bit_length()),
    )


def _compile_scale_function_population_program(
    entries: tuple[CoefficientPopulationScaleFunctionEntry, ...],
) -> _ScaleFunctionPopulationProgram:
    """Compile class order and zero-padded Chebyshev rows on the CPU."""

    ordered = tuple(sorted(entries, key=lambda entry: entry.statistical_class_id))
    width = max(
        len(
            entry.log_scale_covariant_population_root_mean_square_chebyshev_coefficients
        )
        for entry in ordered
    )
    return _ScaleFunctionPopulationProgram(
        statistical_class_ids=torch.tensor(
            tuple(entry.statistical_class_id for entry in ordered),
            dtype=torch.int64,
        ),
        coefficient_rows=torch.tensor(
            tuple(
                entry.log_scale_covariant_population_root_mean_square_chebyshev_coefficients
                + (0.0,) * (
                    width
                    - len(
                        entry.log_scale_covariant_population_root_mean_square_chebyshev_coefficients
                    )
                )
                for entry in ordered
            ),
            dtype=torch.float64,
        ),
        maximum_coefficient_count=width,
    )


def coefficient_population_preconditioning_from_mapping(
    values: Mapping[str, object],
) -> CoefficientPopulationPreconditioning:
    """Compile one declared population law without implicit entries."""

    match values:
        case {
            "law": (
                "edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1"
            ),
            "entries": list() as entry_values,
            **remaining,
        } if not remaining:
            entries: tuple[
                CoefficientPopulationSigmaEntry
                | CoefficientPopulationScaleFunctionEntry,
                ...,
            ] = tuple(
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
            pass
        case False:
            raise ValueError(
                "coefficient population preconditioning contains duplicate "
                f"statistical-class/resolution-band rows: {keys!r}"
            )

    match law, entries:
        case (
            "edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1",
            tuple() as sparse_entries,
        ):
            program = _compile_sparse_population_program(sparse_entries)
        case (
            "edm_scale_covariant_dyadic_chebyshev_log_population_root_mean_square_by_statistical_class_v1",
            tuple() as scale_entries,
        ):
            program = _compile_scale_function_population_program(scale_entries)
    return CoefficientPopulationPreconditioning(
        law=law,
        program=program,
    )


def _bind_scale_covariant_coefficient_preconditioning(
    program: _ScaleFunctionPopulationProgram,
    boundary: PackedCoefficientRowBoundary,
    device: torch.device,
) -> PackedCoefficientPreconditioning:
    """Evaluate one indexed rectangular Chebyshev program over every row."""

    coordinates = boundary.statistical_coordinates
    class_ids = coordinates.statistical_class_ids.to(
        dtype=torch.int64,
        device=device,
    )
    bands = coordinates.resolution_band_ids.to(
        dtype=torch.int64,
        device=device,
    )
    factors = boundary.scale_covariant_factors.to(
        dtype=torch.float64,
        device=device,
    )
    program_class_ids = program.statistical_class_ids.to(device=device)
    coefficient_rows = program.coefficient_rows.to(device=device)
    class_positions = torch.searchsorted(program_class_ids, class_ids)
    coordinates_1d = torch.exp2(2.0 - bands.to(torch.float64)) - 1.0
    following = torch.zeros_like(coordinates_1d)
    second_following = torch.zeros_like(coordinates_1d)
    for coefficient_position in range(
        program.maximum_coefficient_count - 1,
        0,
        -1,
    ):
        coefficients = coefficient_rows[
            :, coefficient_position
        ].index_select(0, class_positions)
        current = (
            2.0 * coordinates_1d * following
            - second_following
            + coefficients
        )
        second_following = following
        following = current
    log_scales = (
        coordinates_1d * following
        - second_following
        + coefficient_rows[:, 0].index_select(0, class_positions)
    )
    sigmas = torch.exp(log_scales) * factors
    return PackedCoefficientPreconditioning(
        population=PackedCoefficientPopulationSigma(
            statistical_class_ids=class_ids,
            resolution_band_ids=bands,
            population_root_mean_squares=sigmas,
        ),
        complete_row_sigma_positions=torch.arange(
            class_ids.shape[0],
            dtype=torch.int64,
            device=device,
        ),
    )


def _bind_sparse_coefficient_preconditioning(
    program: _SparsePopulationProgram,
    coordinates: PackedCoefficientRowStatisticalCoordinates,
    device: torch.device,
) -> PackedCoefficientPreconditioning:
    """Bind rows through one class search and one segmented band search."""

    row_classes = coordinates.statistical_class_ids.to(
        dtype=torch.int64,
        device=device,
    )
    row_bands = coordinates.resolution_band_ids.to(
        dtype=torch.int64,
        device=device,
    )
    lookup_class_ids = program.lookup_statistical_class_ids.to(device=device)
    class_offsets = program.lookup_class_offsets.to(device=device)
    lookup_bands = program.lookup_resolution_band_ids.to(device=device)
    lookup_population_positions = program.lookup_population_positions.to(
        device=device
    )
    class_positions = torch.searchsorted(lookup_class_ids, row_classes)
    lower = class_offsets.index_select(0, class_positions)
    upper = class_offsets.index_select(0, class_positions + 1)
    for _ in range(program.maximum_band_search_steps):
        middle = torch.div(lower + upper, 2, rounding_mode="floor")
        middle_bands = lookup_bands.index_select(
            0,
            middle.clamp_max(lookup_bands.shape[0] - 1),
        )
        advance = middle_bands.lt(row_bands) & lower.lt(upper)
        lower = torch.where(advance, middle + 1, lower)
        upper = torch.where(advance, upper, middle)
    population = PackedCoefficientPopulationSigma(
        statistical_class_ids=(
            program.population_statistical_class_ids.to(device=device)
        ),
        resolution_band_ids=(
            program.population_resolution_band_ids.to(device=device)
        ),
        population_root_mean_squares=(
            program.population_root_mean_squares.to(device=device)
        ),
    )
    return PackedCoefficientPreconditioning(
        population=population,
        complete_row_sigma_positions=(
            lookup_population_positions.index_select(0, lower)
        ),
    )


def bind_configured_coefficient_preconditioning(
    configuration: CoefficientPopulationPreconditioning,
    boundary: PackedCoefficientRowBoundary,
    device: torch.device,
) -> PackedCoefficientPreconditioning:
    """Bind a construction-validated population program to its row coordinates.

    Configuration realization owns unique program keys and source boundary
    construction owns the program's exact coordinate domain and covariant
    factors. Binding therefore performs only indexed algebra: there is no
    draw-time match validation, identity sigma, nearest band, source-name
    branch, graph-stage inference, or other fallback.
    """

    match configuration.law, configuration.program:
        case (
            "edm_scale_covariant_dyadic_chebyshev_log_population_root_mean_square_by_statistical_class_v1",
            _ScaleFunctionPopulationProgram() as program,
        ):
            return _bind_scale_covariant_coefficient_preconditioning(
                program,
                boundary,
                device,
            )
        case (
            "edm_population_root_mean_square_by_statistical_class_and_resolution_band_v1",
            _SparsePopulationProgram() as program,
        ):
            return _bind_sparse_coefficient_preconditioning(
                program,
                boundary.statistical_coordinates,
                device,
            )
        case unsupported:
            raise ValueError(
                f"unsupported coefficient population program {unsupported!r}"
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
