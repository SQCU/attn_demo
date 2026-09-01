"""Literal serialized coordinates for task-basis row-budget selection."""

from __future__ import annotations

from collections.abc import Mapping

from codec.literal_numeric import literal_integer
from src.data.header import (
    CoefficientRowSelectionPreparation,
    CompleteCoefficientRowPDFProducer,
    CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer,
    FineToCoarseLogLinearCompleteCoefficientRowPDFProducer,
    FrozenCatalogEpsilonZTCCompleteCoefficientRowPDFProducer,
    FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer,
    OpusRateTelescopeCompleteCoefficientRowPDFProducer,
    UniformCompleteCoefficientRowPDFProducer,
    UniformIntegerCoefficientRowBudgetDistribution,
    canonical_json_sha256,
    coefficient_row_budget_interval,
    dataset_discovery_config_from_mapping,
    dataset_discovery_config_mapping,
    frozen_epsilon_ztc_catalog_reference_from_mapping,
    frozen_epsilon_ztc_catalog_reference_mapping,
    frozen_epsilon_ztc_model_artifact_reference_from_mapping,
    frozen_epsilon_ztc_model_artifact_reference_mapping,
)


def complete_coefficient_row_pdf_producer_from_value(
    value: object,
    scope: str,
) -> CompleteCoefficientRowPDFProducer:
    """Interpret one explicitly admitted complete-row PDF producer product."""

    match value:
        case "uniform_complete_coefficient_rows_v1":
            return UniformCompleteCoefficientRowPDFProducer()
        case "fine_to_coarse_log_linear_complete_coefficient_rows_v1":
            return FineToCoarseLogLinearCompleteCoefficientRowPDFProducer()
        case "opus_rate_telescope_complete_coefficient_rows_v1":
            return OpusRateTelescopeCompleteCoefficientRowPDFProducer()
        case "current_full_frontier_epsilon_ztc_complete_coefficient_rows_v1":
            return CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer()
        case {
            "case": "frozen_online_epsilon_ztc_complete_coefficient_rows_v1",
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
                    return FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer(
                        frozen_epsilon_ztc_model_artifact_reference_from_mapping(
                            model_artifact
                        ),
                        discovery_config,
                    )
                case unsupported:
                    raise TypeError(
                        f"unsupported {scope} frozen-online PDF producer "
                        f"fields {unsupported!r}"
                    )
        case {
            "case": "frozen_catalog_epsilon_ztc_complete_coefficient_rows_v1",
            "catalog_reference": Mapping() as catalog_reference,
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
                                f"unsupported {scope} frozen-catalog discovery "
                                f"configuration {discovery!r}"
                            )
                    return (
                        FrozenCatalogEpsilonZTCCompleteCoefficientRowPDFProducer(
                            frozen_epsilon_ztc_catalog_reference_from_mapping(
                                catalog_reference
                            ),
                            discovery_config,
                        )
                    )
                case unsupported:
                    raise TypeError(
                        f"unsupported {scope} frozen-catalog PDF producer "
                        f"fields {unsupported!r}"
                    )
        case unsupported:
            raise TypeError(
                f"unsupported {scope} complete coefficient-row PDF producer "
                f"{unsupported!r}"
            )


def complete_coefficient_row_pdf_producer_mapping(
    producer: CompleteCoefficientRowPDFProducer,
) -> object:
    """Serialize every producer case with all equality-bearing operands."""

    match producer:
        case UniformCompleteCoefficientRowPDFProducer():
            return "uniform_complete_coefficient_rows_v1"
        case FineToCoarseLogLinearCompleteCoefficientRowPDFProducer():
            return "fine_to_coarse_log_linear_complete_coefficient_rows_v1"
        case OpusRateTelescopeCompleteCoefficientRowPDFProducer():
            return "opus_rate_telescope_complete_coefficient_rows_v1"
        case CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer():
            return "current_full_frontier_epsilon_ztc_complete_coefficient_rows_v1"
        case FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer(
            model_artifact,
            discovery,
        ):
            return {
                "case": "frozen_online_epsilon_ztc_complete_coefficient_rows_v1",
                "model_artifact": (
                    frozen_epsilon_ztc_model_artifact_reference_mapping(
                        model_artifact
                    )
                ),
                "discovery": dataset_discovery_config_mapping(discovery),
            }
        case FrozenCatalogEpsilonZTCCompleteCoefficientRowPDFProducer(
            catalog_reference,
            discovery,
        ):
            return {
                "case": (
                    "frozen_catalog_epsilon_ztc_complete_coefficient_rows_v1"
                ),
                "catalog_reference": (
                    frozen_epsilon_ztc_catalog_reference_mapping(
                        catalog_reference
                    )
                ),
                "discovery": dataset_discovery_config_mapping(discovery),
            }
        case unsupported:
            raise TypeError(
                "unsupported complete coefficient-row PDF producer "
                f"{unsupported!r}"
            )


def complete_coefficient_row_pdf_producer_descriptor(
    producer: CompleteCoefficientRowPDFProducer,
) -> str:
    """Return the path-safe descriptor for one admitted PDF producer."""

    match producer:
        case UniformCompleteCoefficientRowPDFProducer():
            return "uniform_complete_coefficient_rows"
        case FineToCoarseLogLinearCompleteCoefficientRowPDFProducer():
            return "fine_to_coarse_log_linear_complete_coefficient_rows"
        case OpusRateTelescopeCompleteCoefficientRowPDFProducer():
            return "opus_rate_telescope_complete_coefficient_rows"
        case CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer():
            return "current_full_frontier_epsilon_ztc_complete_coefficient_rows"
        case FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer():
            identity = canonical_json_sha256(
                complete_coefficient_row_pdf_producer_mapping(producer)
            )
            return (
                "frozen_online_epsilon_ztc_complete_coefficient_rows_"
                f"{identity}"
            )
        case FrozenCatalogEpsilonZTCCompleteCoefficientRowPDFProducer():
            identity = canonical_json_sha256(
                complete_coefficient_row_pdf_producer_mapping(producer)
            )
            return (
                "frozen_catalog_epsilon_ztc_complete_coefficient_rows_"
                f"{identity}"
            )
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
            coefficient_row_budget_interval(fixed)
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


def coefficient_row_budget_mapping(
    budget: int | UniformIntegerCoefficientRowBudgetDistribution,
) -> dict[str, object]:
    """Preserve the fixed scalar schema and name variable policy literally."""

    coefficient_row_budget_interval(budget)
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
            fixed = literal_integer(
                fixed_value,
                f"{scope} coefficient row budget",
            )
            coefficient_row_budget_interval(fixed)
            return fixed
        case {
            "coefficient_row_budget_distribution": Mapping() as distribution,
        } if "coefficient_row_budget" not in values:
            return coefficient_row_budget_from_value(distribution, scope)
        case malformed:
            raise TypeError(
                f"{scope} must carry exactly one fixed coefficient row budget "
                f"or distribution: {malformed!r}"
            )


def coefficient_row_budget_descriptor(
    budget: int | UniformIntegerCoefficientRowBudgetDistribution,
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
    selection: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
) -> dict[str, object]:
    """Serialize the complete PDF, budget policy, and replay state once."""

    return {
        "complete_coefficient_pdf": (
            complete_coefficient_row_pdf_producer_mapping(
                selection.complete_coefficient_pdf_producer
            )
        ),
        **coefficient_row_budget_mapping(selection.coefficient_row_budget),
        "selection_replay_seed": selection_replay_seed,
    }


__all__ = [
    "complete_coefficient_row_pdf_producer_descriptor",
    "complete_coefficient_row_pdf_producer_from_value",
    "complete_coefficient_row_pdf_producer_mapping",
    "coefficient_row_budget_descriptor",
    "coefficient_row_budget_from_mapping",
    "coefficient_row_budget_from_value",
    "coefficient_row_budget_mapping",
    "task_basis_selection_coordinate_mapping",
]
