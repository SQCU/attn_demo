"""Retain complete-row coefficient statistics for every configured source."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.coefficient_resolution_band_population import (
    measure_source_resolution_band_population,
    retain_source_band_population,
    source_band_population_receipt,
    source_band_population_svg,
)
from codec.repository_paths import repository_reference
from codec.sit_configuration_io import load_configuration
from codec.task_basis_source_operations import open_task_basis_source
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_members_from_mapping,
)
from tools.direct_style import write_json_atomic, write_text_atomic
from tools.retention_context import require_retention_invocation


RECEIPT_FILENAME = "coefficient_resolution_band_population.json"
FIGURE_FILENAME = "coefficient_resolution_band_population.svg"


def _evaluation_source_identities(
    configuration: Mapping[str, object],
    member: TaskBasisSourceMember,
) -> tuple[int, ...]:
    match configuration:
        case {
            "population": {
                "evaluation": {
                    "members": Mapping() as population_members,
                },
            },
        }:
            match population_members[member.name]:
                case {"source_identities": list() as identities}:
                    return tuple(int(value) for value in identities)
                case malformed:
                    raise TypeError(
                        "unsupported evaluation population for source member "
                        f"{member.name!r}: {malformed!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported resolved evaluation population {malformed!r}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()

    retention = require_retention_invocation()
    configuration = load_configuration(arguments.configuration)
    device = torch.device(arguments.device)
    members = task_basis_source_members_from_mapping(configuration)
    retained = []
    with torch.inference_mode():
        for member in members:
            source = open_task_basis_source(
                member.source_case,
                model_configuration=configuration["model"],
                dataset_configuration=member.dataset_configuration,
                source_configuration=member.source_configuration,
                device=device,
            )
            retained.append(
                retain_source_band_population(
                    measure_source_resolution_band_population(
                        member,
                        source,
                        configuration["model"],
                        device,
                        _evaluation_source_identities(configuration, member),
                    )
                )
            )

    populations = tuple(retained)
    output_directory = arguments.output_directory
    figure_path = output_directory / FIGURE_FILENAME
    receipt_path = output_directory / RECEIPT_FILENAME
    write_text_atomic(figure_path, source_band_population_svg(populations))
    write_json_atomic(
        receipt_path,
        source_band_population_receipt(
            repository_reference(arguments.configuration),
            device,
            populations,
            repository_reference(figure_path),
            retention.source_revision,
            retention.invocation_sha256,
        ),
        indent=2,
    )


match __name__:
    case "__main__":
        main()
    case _:
        pass
