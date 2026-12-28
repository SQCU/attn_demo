#!/usr/bin/env python3
"""Measure complete-row population RMS through the shared source boundary."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.coefficient_resolution_band_population import (  # noqa: E402
    coefficient_population_measurement_receipt,
    measure_task_basis_source_coefficient_population,
)
from codec.sit_configuration_io import load_configuration  # noqa: E402
from src.literal_numeric import literal_integer  # noqa: E402
from codec.task_basis_source_operations import (  # noqa: E402
    open_task_basis_source,
)
from src.artifact_publication import write_json_atomic  # noqa: E402
from src.data.task_basis_source_case import (  # noqa: E402
    TaskBasisSourceMember,
    task_basis_source_members_from_mapping,
)
from src.data.dataset_service import DecodedTensorCache  # noqa: E402


def _measurement_source_identities(values: object) -> tuple[int, ...]:
    """Realize one explicit list or contiguous measurement-only interval."""

    match values:
        case {"source_identities": list() as identities, **remaining} \
                if not remaining:
            return tuple(
                literal_integer(identity, "source identity")
                for identity in identities
            )
        case {
            "source_identity_interval": {
                "first_source_identity": first_value,
                "source_identity_count": count_value,
                **interval_remaining,
            },
            **remaining,
        } if not interval_remaining and not remaining:
            first = literal_integer(first_value, "first source identity")
            count = literal_integer(count_value, "source identity count")
            if count <= 0:
                raise ValueError(
                    f"source identity count must be positive, received {count}"
                )
            return tuple(range(first, first + count))
        case malformed:
            raise TypeError(
                "unsupported coefficient population measurement identities "
                f"{malformed!r}"
            )


def _measurement_members(
    configuration: Mapping[str, object],
) -> tuple[tuple[TaskBasisSourceMember, tuple[int, ...]], ...]:
    match configuration:
        case {
            "population": {
                "evaluation": {
                    "members": Mapping() as population_members,
                },
            },
        }:
            pass
        case malformed:
            raise TypeError(
                f"unsupported coefficient population configuration {malformed!r}"
            )
    return tuple(
        (
            member,
            _measurement_source_identities(population_members[member.name]),
        )
        for member in task_basis_source_members_from_mapping(configuration)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--documents-per-pack", type=int, default=16)
    parser.add_argument("--maximum-rows-per-cover", type=int, default=262144)
    parser.add_argument("--repository-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"population measurement already exists: {output}")
    configuration = load_configuration(arguments.configuration).values
    device = torch.device(arguments.device)
    decoded_cache = DecodedTensorCache(literal_integer(
        configuration["execution"]
        ["task_basis_document_continuation"]
        ["decoded_cache_byte_capacity"],
        "decoded tensor cache byte capacity",
    ))
    populations = []
    for member, source_identities in _measurement_members(configuration):
        source = open_task_basis_source(
            member.source_case,
            dataset_configuration=member.dataset_configuration,
            source_configuration=member.source_configuration,
            device=device,
            decoded_cache=decoded_cache,
        )
        population = measure_task_basis_source_coefficient_population(
            member,
            source,
            configuration["model"],
            device,
            source_identities,
            documents_per_pack=arguments.documents_per_pack,
            maximum_rows_per_cover=arguments.maximum_rows_per_cover,
            value_acquisition_byte_capacity=literal_integer(
                configuration["execution"]
                ["task_basis_document_continuation"]
                ["value_acquisition_byte_capacity"],
                "value acquisition byte capacity",
            ),
        )
        populations.append(population)
        final_prefix = population.identity_prefixes[-1]
        print(
            f"member={member.name} documents={len(source_identities)} "
            f"prefixes={len(population.identity_prefixes)} "
            f"classes={len(final_prefix.entries)}",
            flush=True,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        output,
        coefficient_population_measurement_receipt(
            str(arguments.configuration),
            arguments.repository_revision,
            device,
            populations,
        ),
        indent=2,
    )
    print(output)


match __name__:
    case "__main__":
        main()
    case _:
        pass
