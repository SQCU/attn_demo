"""Shared configuration reductions for task-basis evidence selection."""

from __future__ import annotations

from collections.abc import Mapping

from codec.literal_numeric import literal_integer
from codec.task_basis_selection_serialization import (
    budget_from_value,
    pdf_from_value,
)
from src.data.header import (
    Selection,
)


def selection_from_value(
    values: object,
) -> Selection:
    match values:
        case {
            "pdf": pdf,
            "budget": budget,
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    return Selection(
                        pdf=pdf_from_value(pdf, "configuration"),
                        budget=budget_from_value(
                            budget,
                            "configuration",
                        ),
                    )
                case unsupported:
                    raise TypeError(
                        "coefficient-row selection has fields beyond its "
                        f"PDF and budget: {unsupported!r}"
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
        case {"members": Mapping()}:
            common = dict(presentation)
            common.pop("members")
            return common | dict(
                task_basis_member_configuration(
                    presentation,
                    member_name,
                    "presentation",
                )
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
                    match scope, member:
                        case (
                            "evaluation",
                            {
                                "selection_replay_seed": _,
                                "selections": list(),
                                **remaining,
                            },
                        ) if not remaining:
                            return member
                        case (
                            "evaluation population",
                            {
                                "source_identities": list(),
                                **remaining,
                            },
                        ) if not remaining:
                            return member
                        case ("presentation", Mapping()):
                            return member
                        case _:
                            raise TypeError(
                                f"unsupported {scope} member {member_name!r}: "
                                f"{member!r}"
                            )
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
    selection: Selection,
) -> tuple[int, ...]:
    matching_cases = []
    for values in presentation["cases"]:
        match values:
            case {
                "selection": Mapping() as selection_values,
                "source_identities": list() as source_identities,
                **remaining,
            } if not remaining:
                retained = selection_from_value(
                    selection_values,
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


def task_basis_selection_for_step(
    training: Mapping[str, object],
    step: int,
) -> tuple[Selection, int]:
    """Return the policy configuration and separate operational replay seed."""

    match training:
        case {
            "coefficient_selection": Mapping() as values,
            "coefficient_selection_replay_seed": replay_seed,
        }:
            return (
                selection_from_value(values),
                literal_integer(
                    replay_seed,
                    "coefficient selection replay seed",
                )
                + step,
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
    "selection_from_value",
]
