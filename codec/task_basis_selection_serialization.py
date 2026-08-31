"""Literal serialized coordinates for task-basis row-budget selection."""

from __future__ import annotations

from collections.abc import Mapping

from codec.literal_numeric import literal_integer
from src.data.task_basis_types import (
    CoefficientRowSelectionPreparation,
    UniformIntegerCoefficientRowBudgetDistribution,
)


def complete_coefficient_row_pdf_producer_from_value(
    value: object,
    scope: str,
) -> str:
    """Interpret one explicitly admitted complete-row PDF producer name."""

    match value:
        case (
            "uniform_complete_coefficient_rows_v1"
            | "opus_rate_telescope_complete_coefficient_rows_v1"
        ) as producer:
            return producer
        case unsupported:
            raise TypeError(
                f"unsupported {scope} complete coefficient-row PDF producer "
                f"{unsupported!r}"
            )


def complete_coefficient_row_pdf_producer_descriptor(producer: str) -> str:
    """Return the path-safe descriptor for one admitted PDF producer."""

    match producer:
        case "uniform_complete_coefficient_rows_v1":
            return "uniform_complete_coefficient_rows"
        case "opus_rate_telescope_complete_coefficient_rows_v1":
            return "opus_rate_telescope_complete_coefficient_rows"
        case unsupported:
            raise TypeError(
                "unsupported complete coefficient-row PDF producer "
                f"{unsupported!r}"
            )


def coefficient_row_budget_from_value(
    value: object,
    scope: str,
) -> int | UniformIntegerCoefficientRowBudgetDistribution:
    """Interpret one configuration value for the document budget law."""

    match value:
        case bool():
            pass
        case int() as fixed:
            return fixed
        case {
            "case": "uniform_integer_coefficient_row_budget_v1",
            "minimum": minimum_value,
            "maximum": maximum_value,
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    minimum = literal_integer(
                        minimum_value,
                        f"{scope} minimum coefficient row budget",
                    )
                    maximum = literal_integer(
                        maximum_value,
                        f"{scope} maximum coefficient row budget",
                    )
                    match minimum <= maximum:
                        case True:
                            return UniformIntegerCoefficientRowBudgetDistribution(
                                minimum,
                                maximum,
                            )
                        case False:
                            raise ValueError(
                                f"{scope} coefficient row budget distribution "
                                f"has minimum {minimum} above maximum {maximum}"
                            )
                case unsupported:
                    raise TypeError(
                        f"{scope} coefficient row budget distribution has "
                        f"unsupported fields {unsupported!r}"
                    )
        case _:
            pass
    raise TypeError(f"unsupported {scope} coefficient row budget {value!r}")


def coefficient_row_budget_mapping(
    budget: int | UniformIntegerCoefficientRowBudgetDistribution,
) -> dict[str, object]:
    """Preserve the fixed scalar schema and name variable policy literally."""

    match budget:
        case int() as fixed:
            return {"coefficient_row_budget": fixed}
        case UniformIntegerCoefficientRowBudgetDistribution(
            minimum=minimum,
            maximum=maximum,
        ):
            return {
                "coefficient_row_budget_distribution": {
                    "case": "uniform_integer_coefficient_row_budget_v1",
                    "minimum": minimum,
                    "maximum": maximum,
                }
            }


def coefficient_row_budget_from_mapping(
    values: Mapping[str, object],
    scope: str,
) -> int | UniformIntegerCoefficientRowBudgetDistribution:
    """Read either the retained fixed schema or the variable distribution."""

    match values:
        case {
            "coefficient_row_budget": fixed_value,
        } if "coefficient_row_budget_distribution" not in values:
            return literal_integer(fixed_value, f"{scope} coefficient row budget")
        case {
            "coefficient_row_budget_distribution": {
                "case": "uniform_integer_coefficient_row_budget_v1",
                "minimum": minimum_value,
                "maximum": maximum_value,
                **distribution_remaining,
            },
        } if "coefficient_row_budget" not in values:
            match tuple(distribution_remaining):
                case ():
                    return coefficient_row_budget_from_value(
                        {
                            "case": "uniform_integer_coefficient_row_budget_v1",
                            "minimum": minimum_value,
                            "maximum": maximum_value,
                        },
                        scope,
                    )
                case unsupported:
                    raise TypeError(
                        f"{scope} coefficient row budget distribution has "
                        f"unsupported fields {unsupported!r}"
                    )
        case malformed:
            raise TypeError(
                f"{scope} must carry exactly one fixed coefficient row budget "
                f"or distribution: {malformed!r}"
            )


def coefficient_row_budget_descriptor(
    budget: int | UniformIntegerCoefficientRowBudgetDistribution,
) -> str:
    """Return one path-safe literal budget policy descriptor."""

    match budget:
        case int() as fixed:
            return f"budget_{fixed:d}"
        case UniformIntegerCoefficientRowBudgetDistribution(
            minimum=minimum,
            maximum=maximum,
        ):
            return f"budget_uniform_integer_{minimum:d}_to_{maximum:d}"


def task_basis_selection_coordinate_mapping(
    selection: CoefficientRowSelectionPreparation,
) -> dict[str, object]:
    """Serialize the complete PDF, budget policy, and replay state once."""

    return {
        "complete_coefficient_pdf": (
            selection.complete_coefficient_pdf_producer
        ),
        **coefficient_row_budget_mapping(selection.coefficient_row_budget),
        "selection_replay_seed": selection.replay_seed,
    }


__all__ = [
    "complete_coefficient_row_pdf_producer_descriptor",
    "complete_coefficient_row_pdf_producer_from_value",
    "coefficient_row_budget_descriptor",
    "coefficient_row_budget_from_mapping",
    "coefficient_row_budget_from_value",
    "coefficient_row_budget_mapping",
    "task_basis_selection_coordinate_mapping",
]
