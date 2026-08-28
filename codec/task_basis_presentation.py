"""Shared configuration reductions for task-basis evidence selection."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from codec.literal_numeric import literal_integer, literal_real
from src.data.basis_rows import BasisRejectionPolicy


def basis_rejection_policy_from_mapping(
    values: object,
) -> BasisRejectionPolicy:
    match values:
        case {
            "name": str() as name,
            "critical_epsilon": critical_epsilon,
            "child_logit_tail_mass": tail_mass,
        }:
            return BasisRejectionPolicy(
                name,
                literal_real(critical_epsilon, "critical epsilon"),
                literal_real(tail_mass, "child-logit tail mass"),
            )
        case malformed:
            raise TypeError(f"unsupported evaluation policy {malformed!r}")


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
    policy: BasisRejectionPolicy,
) -> tuple[int, ...]:
    identities = []
    for values in presentation["cases"]:
        match values:
            case {
                "policy": Mapping() as policy_values,
                "source_identities": list() as source_identities,
            }:
                retained = basis_rejection_policy_from_mapping(policy_values)
                match retained == policy:
                    case True:
                        identities.extend(
                            literal_integer(value, "presentation source identity")
                            for value in source_identities
                        )
                    case False:
                        pass
            case malformed:
                raise TypeError(
                    f"unsupported presentation case {malformed!r}"
                )
    return tuple(identities)


def task_basis_training_trajectory_policy(
    presentation: Mapping[str, object],
) -> BasisRejectionPolicy:
    match presentation:
        case {"training_trajectory_policy": Mapping() as values}:
            return basis_rejection_policy_from_mapping(values)
        case malformed:
            raise TypeError(
                "task-basis presentation has no training trajectory policy: "
                f"{malformed!r}"
            )


def task_basis_policy_for_step(
    training: Mapping[str, object],
    step: int,
) -> BasisRejectionPolicy:
    """Realize the one deterministic training-policy coordinate."""

    match training:
        case {"policy_distribution": Mapping() as values}:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(
                literal_integer(values["sampling_seed"], "policy sampling seed")
                + step
            )
            critical_epsilon = torch.exp(
                torch.randn((), generator=generator)
                * literal_real(
                    values["critical_epsilon_log_std"],
                    "critical-epsilon log standard deviation",
                )
                + literal_real(
                    values["critical_epsilon_log_mean"],
                    "critical-epsilon log mean",
                )
            ).clamp(
                literal_real(
                    values["critical_epsilon_minimum"],
                    "critical-epsilon minimum",
                ),
                literal_real(
                    values["critical_epsilon_maximum"],
                    "critical-epsilon maximum",
                ),
            )
            tail_minimum = literal_real(
                values["child_logit_tail_mass_minimum"],
                "child-logit tail-mass minimum",
            )
            tail_maximum = literal_real(
                values["child_logit_tail_mass_maximum"],
                "child-logit tail-mass maximum",
            )
            tail_mass = tail_minimum + float(
                torch.rand((), generator=generator)
            ) * (tail_maximum - tail_minimum)
            return BasisRejectionPolicy(
                str(values["name"]),
                float(critical_epsilon),
                tail_mass,
            )
        case malformed:
            raise TypeError(
                f"training policy distribution is absent: {malformed!r}"
            )


__all__ = [
    "basis_rejection_policy_from_mapping",
    "task_basis_member_configuration",
    "task_basis_member_presentation",
    "task_basis_presentation_source_identities",
    "task_basis_policy_for_step",
    "task_basis_training_trajectory_policy",
]
