"""Content-addressed authority for one production-autoembedding observation."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json

from codec.sit_configuration_io import merge_configuration
from codec.task_basis_presentation import task_basis_policy_for_step
from src.data import production_autoembedding_schema as auto_schema
from src.data.task_basis_cover_schedule import (
    initial_task_basis_cover_cursors,
)
from src.data.task_basis_source_case import (
    task_basis_source_members_from_mapping,
)


def _dataset_service_member_overlay(value: object) -> dict[str, object]:
    match value:
        case {
            "source": {
                "discovery": {
                    "seed_endpoints": list() as source_endpoints,
                    **discovery_extra,
                },
                "rate_authority": {
                    "donor_discovery": {
                        "seed_endpoints": list() as donor_endpoints,
                        **donor_extra,
                    },
                    **rate_extra,
                },
                **source_extra,
            },
            **member_extra,
        }:
            extras = (
                tuple(discovery_extra),
                tuple(donor_extra),
                tuple(rate_extra),
                tuple(source_extra),
                tuple(member_extra),
            )
        case malformed:
            raise TypeError(
                "dataset-service deployment member is malformed: "
                f"{malformed!r}"
            )
    endpoint_types = tuple(
        type(endpoint) is str
        for endpoint in (*source_endpoints, *donor_endpoints)
    )
    match extras, all(endpoint_types):
        case ((), (), (), (), ()), True:
            return {
                "source": {
                    "discovery": {
                        "seed_endpoints": list(source_endpoints),
                    },
                    "rate_authority": {
                        "donor_discovery": {
                            "seed_endpoints": list(donor_endpoints),
                        }
                    },
                }
            }
        case malformed:
            raise ValueError(
                "dataset-service deployment may alter only endpoint leaves: "
                f"{malformed!r}"
            )


def dataset_service_runtime_configuration(
    configuration: Mapping[str, object],
    deployment: Mapping[str, object],
) -> dict[str, object]:
    """Apply only source and donor discovery endpoints to a training contract."""

    match deployment:
        case {
            "task_basis_source_members": Mapping() as members,
            **extra,
        }:
            pass
        case malformed:
            raise TypeError(
                f"dataset-service deployment is malformed: {malformed!r}"
            )
    match tuple(extra):
        case ():
            pass
        case malformed:
            raise ValueError(
                "dataset-service deployment has non-service authority: "
                f"{malformed!r}"
            )
    configured_members = configuration["task_basis_source_members"]
    runtime = dict(configuration)
    for member_name, member_overlay in members.items():
        match member_name in configured_members:
            case True:
                runtime = merge_configuration(
                    runtime,
                    {
                        "task_basis_source_members": {
                            member_name: _dataset_service_member_overlay(
                                member_overlay
                            )
                        }
                    },
                )
            case False:
                raise KeyError(
                    "dataset-service deployment names an absent member: "
                    f"{member_name!r}"
                )
    return runtime


def production_autoembedding_contract(
    configuration: Mapping[str, object],
    deployment_reference: str,
    deployment: Mapping[str, object],
) -> dict[str, object]:
    """Derive update-one coordinates; no evaluator literals may replace them."""

    match configuration:
        case {
            "production_autoembedding": {
                "runtime_deployment": str() as retained_deployment,
                "input_relation": "training_policy_selected_coefficient_rows",
                "training_update": 1,
                "density": {
                    "name": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_NAME,
                },
            },
            "training": Mapping() as training,
            "population": {"training": Mapping() as population},
        }:
            pass
        case malformed:
            raise TypeError(
                "production-autoembedding configuration is malformed: "
                f"{malformed!r}"
            )
    match retained_deployment == deployment_reference:
        case True:
            pass
        case False:
            raise ValueError(
                "production-autoembedding deployment reference shifted: "
                f"{retained_deployment!r} != {deployment_reference!r}"
            )
    dataset_service_runtime_configuration(configuration, deployment)
    members = task_basis_source_members_from_mapping(configuration)
    cursors = initial_task_basis_cover_cursors(population, members)
    match members, cursors:
        case (_first, _second, _third, _fourth), (
            _first_cursor,
            _second_cursor,
            _third_cursor,
            _fourth_cursor,
        ):
            pass
        case malformed:
            raise ValueError(
                "production autoembedding requires four update-one members: "
                f"{malformed!r}"
            )
    retained_members = []
    for member_ordinal, (member, member_cursors) in enumerate(
        zip(members, cursors, strict=True)
    ):
        match member_cursors.cursors:
            case (cursor,):
                pass
            case malformed:
                raise ValueError(
                    "production autoembedding requires one update-one document "
                    f"for {member.name!r}: {malformed!r}"
                )
        match (
            member_cursors.member_ordinal == member_ordinal,
            member_cursors.member_name == member.name,
            cursor.visit_ordinal,
            cursor.cover_ordinal,
        ):
            case True, True, 0, 0:
                retained_members.append(
                    {
                        "member_ordinal": member_ordinal,
                        "member_name": member.name,
                        "source_identity": cursor.source_identity,
                    }
                )
            case malformed:
                raise ValueError(
                    "production autoembedding update-one cursor shifted: "
                    f"{malformed!r}"
                )
    policy = task_basis_policy_for_step(training, 0)
    return {
        "input_relation": "training_policy_selected_coefficient_rows",
        "training_update": 1,
        "members": retained_members,
        "policy": {
            "name": policy.name,
            "critical_epsilon": policy.critical_epsilon,
            "child_logit_tail_mass": policy.child_logit_tail_mass,
        },
        "density": {
            "name": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_NAME,
            "coefficient_normalization": "coefficient_row_l2_rms_v1",
            "bin_count": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_BIN_COUNT,
            "minimum": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_MINIMUM,
            "maximum": auto_schema.PRODUCTION_AUTOEMBEDDING_DENSITY_MAXIMUM,
        },
        "runtime_deployment": {
            "reference": deployment_reference,
            "configuration": dict(deployment),
        },
    }


def production_autoembedding_contract_sha256(
    contract: Mapping[str, object],
) -> str:
    payload = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "dataset_service_runtime_configuration",
    "production_autoembedding_contract",
    "production_autoembedding_contract_sha256",
]
