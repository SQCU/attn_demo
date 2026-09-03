"""Literal serialized coordinates for task-basis row-budget selection."""

from __future__ import annotations

from collections.abc import Mapping

from codec.literal_numeric import literal_integer
from src.data.header import (
    Budget,
    FrozenEpsilonPDF,
    PDF,
    Selection,
    CurrentEpsilonPDF,
    LogLinearPDF,
    PriorPDF,
    UniformPDF,
    UniformIntegerCoefficientRowBudgetDistribution,
    canonical_json_sha256,
    coefficient_row_budget_interval,
    dataset_discovery_config_from_mapping,
    dataset_discovery_config_mapping,
    frozen_epsilon_ztc_model_artifact_reference_from_mapping,
    frozen_epsilon_ztc_model_artifact_reference_mapping,
)


def pdf_from_value(
    value: object,
    scope: str,
) -> PDF:
    """Interpret one explicitly admitted complete-row PDF policy."""

    match value:
        case "uniform_pdf_v1":
            return UniformPDF()
        case "log_linear_pdf_v1":
            return LogLinearPDF()
        case "prior_pdf_v1":
            return PriorPDF()
        case "current_epsilon_pdf_v1":
            return CurrentEpsilonPDF()
        case {
            "case": "frozen_epsilon_pdf_v1",
            "model_artifact": Mapping() as model_artifact,
            "discovery": Mapping() as discovery,
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    discovery_config = dataset_discovery_config_from_mapping(
                        discovery
                    )
                    match dict(discovery) == dataset_discovery_config_mapping(
                        discovery_config
                    ):
                        case True:
                            pass
                        case False:
                            raise TypeError(
                                f"unsupported {scope} frozen-online discovery "
                                f"configuration {discovery!r}"
                            )
                    return FrozenEpsilonPDF(
                        frozen_epsilon_ztc_model_artifact_reference_from_mapping(
                            model_artifact
                        ),
                        discovery_config,
                    )
                case unsupported:
                    raise TypeError(
                        f"unsupported {scope} frozen epsilon PDF fields "
                        f"{unsupported!r}"
                    )
        case unsupported:
            raise TypeError(
                f"unsupported {scope} PDF policy "
                f"{unsupported!r}"
            )


def pdf_mapping(
    pdf: PDF,
) -> object:
    """Serialize every PDF policy with all equality-bearing operands."""

    match pdf:
        case UniformPDF():
            return "uniform_pdf_v1"
        case LogLinearPDF():
            return "log_linear_pdf_v1"
        case PriorPDF():
            return "prior_pdf_v1"
        case CurrentEpsilonPDF():
            return "current_epsilon_pdf_v1"
        case FrozenEpsilonPDF(
            model_artifact,
            discovery,
        ):
            return {
                "case": "frozen_epsilon_pdf_v1",
                "model_artifact": (
                    frozen_epsilon_ztc_model_artifact_reference_mapping(
                        model_artifact
                    )
                ),
                "discovery": dataset_discovery_config_mapping(discovery),
            }
        case unsupported:
            raise TypeError(
                "unsupported PDF policy "
                f"{unsupported!r}"
            )


def pdf_descriptor(
    pdf: PDF,
) -> str:
    """Return the path-safe descriptor for one admitted PDF policy."""

    match pdf:
        case UniformPDF():
            return "uniform_pdf"
        case LogLinearPDF():
            return "log_linear_pdf"
        case PriorPDF():
            return "prior_pdf"
        case CurrentEpsilonPDF():
            return "current_epsilon_pdf"
        case FrozenEpsilonPDF(
            model_artifact,
            _,
        ):
            identity = canonical_json_sha256(
                frozen_epsilon_ztc_model_artifact_reference_mapping(
                    model_artifact
                )
            )
            return (
                f"frozen_epsilon_pdf_{identity}"
            )
        case unsupported:
            raise TypeError(
                "unsupported PDF policy "
                f"{unsupported!r}"
            )


def budget_from_value(
    value: object,
    scope: str,
) -> Budget:
    """Interpret one configuration value for the document budget law."""

    match value:
        case bool():
            pass
        case int() as fixed:
            coefficient_row_budget_interval(fixed)
            return fixed
        case {
            "case": "uniform_integer_budget_v1",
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
                    distribution = UniformIntegerCoefficientRowBudgetDistribution(
                        minimum,
                        maximum,
                    )
                    coefficient_row_budget_interval(distribution)
                    return distribution
                case unsupported:
                    raise TypeError(
                        f"{scope} coefficient row budget distribution has "
                        f"unsupported fields {unsupported!r}"
                    )
        case _:
            pass
    raise TypeError(f"unsupported {scope} coefficient row budget {value!r}")


def budget_mapping(
    budget: Budget,
) -> object:
    """Serialize a fixed scalar or variable budget policy."""

    coefficient_row_budget_interval(budget)
    match budget:
        case int() as fixed:
            return fixed
        case UniformIntegerCoefficientRowBudgetDistribution(
            minimum=minimum,
            maximum=maximum,
        ):
            return {
                "case": "uniform_integer_budget_v1",
                "minimum": minimum,
                "maximum": maximum,
            }


def budget_from_mapping(
    values: Mapping[str, object],
    scope: str,
) -> Budget:
    """Read the sole budget field from one selection mapping."""

    match values:
        case {"budget": value}:
            return budget_from_value(value, scope)
        case malformed:
            raise TypeError(
                f"{scope} must carry exactly one budget: {malformed!r}"
            )


def budget_descriptor(
    budget: Budget,
) -> str:
    """Return one path-safe literal budget policy descriptor."""

    coefficient_row_budget_interval(budget)
    match budget:
        case int() as fixed:
            return f"budget_{fixed:d}"
        case UniformIntegerCoefficientRowBudgetDistribution(
            minimum=minimum,
            maximum=maximum,
        ):
            return f"budget_uniform_integer_{minimum:d}_to_{maximum:d}"


def task_basis_selection_coordinate_mapping(
    selection: Selection,
    selection_replay_seed: int,
) -> dict[str, object]:
    """Serialize the complete PDF, budget policy, and replay state once."""

    return {
        "pdf": pdf_mapping(selection.pdf),
        "budget": budget_mapping(selection.budget),
        "selection_replay_seed": selection_replay_seed,
    }


__all__ = [
    "budget_descriptor",
    "budget_from_mapping",
    "budget_from_value",
    "budget_mapping",
    "pdf_descriptor",
    "pdf_from_value",
    "pdf_mapping",
    "task_basis_selection_coordinate_mapping",
]
