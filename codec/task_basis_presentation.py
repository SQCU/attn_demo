"""Shared configuration reductions for task-basis evidence selection."""

from __future__ import annotations

from collections.abc import Mapping

from codec.literal_numeric import literal_integer
from codec.task_basis_selection_serialization import (
    complete_coefficient_row_pdf_producer_from_value,
    coefficient_row_budget_from_value,
)
from src.data.task_basis_types import (
    CoefficientRowSelectionPreparation,
)


def coefficient_row_selection_preparation(
    values: object,
    *,
    replay_seed: int,
) -> CoefficientRowSelectionPreparation:
    match values:
        case {
            "complete_coefficient_pdf": str() as pdf_producer,
            "coefficient_row_budget": budget,
            **remaining,
        }:
            if remaining:
                raise TypeError(
                    "coefficient-row selection has fields beyond its "
                    f"PDF and budget: {remaining!r}"
                )
            return CoefficientRowSelectionPreparation(
                complete_coefficient_pdf_producer=(
                    complete_coefficient_row_pdf_producer_from_value(
                        pdf_producer,
                        "configuration",
                    )
                ),
                coefficient_row_budget=coefficient_row_budget_from_value(
                    budget,
                    "configuration",
                ),
                replay_seed=replay_seed,
            )
        case malformed:
            raise TypeError(
                f"unsupported coefficient-row selection {malformed!r}"
            )


def task_basis_member_presentation(
    presentation: Mapping[str, object],
    member_name: str,
) -> Mapping[str, object]:
    match presentation:
        case {"members": Mapping() as members}:
            common = dict(presentation)
            common.pop("members")
            match members[member_name]:
                case Mapping() as member:
                    return common | dict(member)
                case malformed:
                    raise TypeError(
                        f"unsupported presentation member {member_name!r}: "
                        f"{malformed!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported presentation configuration {malformed!r}"
            )


def task_basis_member_configuration(
    values: object,
    member_name: str,
    scope: str,
) -> Mapping[str, object]:
    """Select one explicitly named member from a configured member relation."""

    match values:
        case {"members": Mapping() as members}:
            match members[member_name]:
                case Mapping() as member:
                    return member
                case malformed:
                    raise TypeError(
                        f"unsupported {scope} member {member_name!r}: "
                        f"{malformed!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported {scope} configuration {malformed!r}"
            )


def task_basis_presentation_source_identities(
    presentation: Mapping[str, object],
    selection: CoefficientRowSelectionPreparation,
) -> tuple[int, ...]:
    matching_cases = []
    for values in presentation["cases"]:
        match values:
            case {
                "selection": Mapping() as selection_values,
                "source_identities": list() as source_identities,
            }:
                retained = coefficient_row_selection_preparation(
                    selection_values,
                    replay_seed=selection.replay_seed,
                )
                match retained == selection:
                    case True:
                        matching_cases.append(
                            tuple(
                                literal_integer(
                                    value,
                                    "presentation source identity",
                                )
                                for value in source_identities
                            )
                        )
                    case False:
                        pass
            case malformed:
                raise TypeError(
                    f"unsupported presentation case {malformed!r}"
                )
    match matching_cases:
        case [identities] if len(set(identities)) == len(identities):
            return identities
        case malformed:
            raise ValueError(
                "presentation selection must match exactly one case with "
                f"unique source identities: {malformed!r}"
            )


def task_basis_training_trajectory_selection(
    presentation: Mapping[str, object],
) -> CoefficientRowSelectionPreparation:
    match presentation:
        case {
            "training_trajectory_selection": Mapping() as values,
            "training_trajectory_replay_seed": replay_seed_value,
        }:
            return coefficient_row_selection_preparation(
                values,
                replay_seed=literal_integer(
                    replay_seed_value,
                    "training trajectory replay seed",
                ),
            )
        case malformed:
            raise TypeError(
                "task-basis presentation has no training trajectory selection: "
                f"{malformed!r}"
            )


def task_basis_selection_for_step(
    training: Mapping[str, object],
    step: int,
) -> CoefficientRowSelectionPreparation:
    """Bind named-PDF preparation and operational replay for one step."""

    match training:
        case {
            "coefficient_selection": Mapping() as values,
            "coefficient_selection_replay_seed": replay_seed,
        }:
            return coefficient_row_selection_preparation(
                values,
                replay_seed=(
                    literal_integer(
                        replay_seed,
                        "coefficient selection replay seed",
                    )
                    + step
                ),
            )
        case malformed:
            raise TypeError(
                f"training coefficient selection is absent: {malformed!r}"
            )


__all__ = [
    "task_basis_member_configuration",
    "task_basis_member_presentation",
    "task_basis_presentation_source_identities",
    "task_basis_selection_for_step",
    "task_basis_training_trajectory_selection",
    "coefficient_row_selection_preparation",
]
