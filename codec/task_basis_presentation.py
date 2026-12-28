"""Shared configuration reductions for task-basis evidence selection."""

from __future__ import annotations

from collections.abc import Mapping

from src.literal_numeric import literal_integer
from codec.task_basis_selection_serialization import (
    budget_from_value,
    pdf_from_value,
)
from src.data.header import Selection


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
        case {"members": Mapping(), **common}:
            member = task_basis_member(presentation, member_name)
            overlap = common.keys() & member.keys()
            if overlap:
                raise ValueError(
                    f"presentation member {member_name!r} overlaps common "
                    f"keys: {sorted(overlap)!r}"
                )
            return dict(common) | dict(member)
        case malformed:
            raise TypeError(
                f"unsupported presentation configuration {malformed!r}"
            )


def task_basis_member(
    values: object,
    member_name: str,
) -> Mapping[str, object]:
    """Select one named mapping without interpreting its consumer schema."""

    match values:
        case {"members": Mapping() as members}:
            match members[member_name]:
                case Mapping() as member:
                    return member
                case malformed:
                    raise TypeError(
                        f"unsupported configured member {member_name!r}: "
                        f"{malformed!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported member configuration {malformed!r}"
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
    "task_basis_member",
    "task_basis_member_presentation",
    "task_basis_presentation_source_identities",
    "task_basis_selection_for_step",
    "selection_from_value",
]
