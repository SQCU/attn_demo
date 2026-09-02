#!/usr/bin/env python3
"""Derive one finite dyadic scale function from a population receipt."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec import coefficient_resolution_band_population as population  # noqa: E402
from src.artifact_publication import write_json_atomic  # noqa: E402
from src.literal_json import literal_json_loads  # noqa: E402


DERIVATION_FORMAT = "attn_demo_dyadic_chebyshev_log_population_scale_function_v1"


def _fit_class(
    entries: list[Mapping[str, object]],
    degree: int,
) -> dict[str, object]:
    ordered = sorted(entries, key=lambda entry: int(entry["resolution_band_id"]))
    class_id = int(ordered[0]["statistical_class_id"])
    bands = torch.tensor(
        tuple(int(entry["resolution_band_id"]) for entry in ordered),
        dtype=torch.float64,
    )
    observed = torch.tensor(
        tuple(
            float(entry["scale_covariant_population_root_mean_square"])
            for entry in ordered
        ),
        dtype=torch.float64,
    )
    fit_degree = 0 if len(ordered) == 1 else degree
    if fit_degree < 0 or len(ordered) <= fit_degree:
        raise ValueError(
            f"class {class_id} has {len(ordered)} bands, insufficient for "
            f"degree {fit_degree}"
        )
    if fit_degree and bool(torch.any(bands < 1.0)):
        raise ValueError(
            "nonconstant dyadic Chebyshev functions require resolution bands >= 1"
        )
    coordinates = torch.exp2(2.0 - bands) - 1.0
    columns = [torch.ones_like(coordinates)]
    if fit_degree:
        columns.append(coordinates)
    for _ in range(2, fit_degree + 1):
        columns.append(2.0 * coordinates * columns[-1] - columns[-2])
    design = torch.stack(columns, dim=1)
    coefficients = torch.linalg.lstsq(
        design,
        torch.log(observed),
    ).solution
    fitted = torch.exp(design @ coefficients)
    relative_error = fitted / observed - 1.0
    return {
        "statistical_class_id": class_id,
        "log_scale_covariant_population_root_mean_square_chebyshev_coefficients": (
            coefficients.tolist()
        ),
        "observed_resolution_band_ids": bands.to(torch.int64).tolist(),
        "observed_scale_covariant_population_root_mean_squares": (
            observed.tolist()
        ),
        "fitted_scale_covariant_population_root_mean_squares": fitted.tolist(),
        "relative_errors": relative_error.tolist(),
        "maximum_absolute_relative_error": float(relative_error.abs().max()),
        "root_mean_square_log_error": float(
            torch.sqrt(torch.mean(torch.log(fitted / observed).square()))
        ),
    }


def _derive(
    receipt: object,
    degree: int,
) -> dict[str, object]:
    match receipt:
        case {
            "format": population.POPULATION_MEASUREMENT_FORMAT,
            "configuration": str(),
            "repository_revision": str() as measured_revision,
            "device": str(),
            "input_relation": "complete_raw_coefficient_rows",
            "scale_covariant_relation": (
                "raw_coefficient_divided_by_source_declared_scale_factor"
            ),
            "scalar_relation": "source_declared_live_value_prefix",
            "identity_prefix_law": population.IDENTITY_PREFIX_LAW,
            "members": list() as members,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(f"unsupported population receipt {malformed!r}")
    derived_members = []
    for member in members:
        match member:
            case {
                "source_member": str() as source_member,
                "source_identities": list() as source_identities,
                "identity_prefixes": list() as identity_prefixes,
                **remaining,
            } if not remaining and source_identities and identity_prefixes:
                pass
            case malformed:
                raise TypeError(f"unsupported population member {malformed!r}")
        expected_prefix_counts = list(
            population.coefficient_population_identity_prefix_counts(
                len(source_identities)
            )
        )
        observed_prefix_counts = []
        for prefix in identity_prefixes:
            match prefix:
                case {
                    "source_identity_count": int() as source_identity_count,
                    "entries": list(),
                    **remaining,
                } if not remaining:
                    observed_prefix_counts.append(source_identity_count)
                case malformed:
                    raise TypeError(
                        f"unsupported population identity prefix {malformed!r}"
                    )
        if observed_prefix_counts != expected_prefix_counts:
            raise ValueError(
                f"population member {source_member!r} has identity prefixes "
                f"{observed_prefix_counts}, expected {expected_prefix_counts}"
            )
        match identity_prefixes[-1]:
            case {
                "source_identity_count": final_identity_count,
                "entries": list() as entries,
                **remaining,
            } if (
                not remaining
                and final_identity_count == len(source_identities)
            ):
                pass
            case malformed:
                raise TypeError(
                    f"unsupported final population identity prefix {malformed!r}"
                )
        grouped: dict[int, list[Mapping[str, object]]] = {}
        for entry in entries:
            match entry:
                case Mapping():
                    class_id = int(entry["statistical_class_id"])
                    grouped.setdefault(class_id, []).append(entry)
                case malformed:
                    raise TypeError(f"unsupported population entry {malformed!r}")
        derived_members.append({
            "source_member": source_member,
            "source_identity_count": len(source_identities),
            "entries": [
                _fit_class(
                    grouped[class_id],
                    degree,
                )
                for class_id in sorted(grouped)
            ],
        })
    return {
        "format": DERIVATION_FORMAT,
        "measured_repository_revision": measured_revision,
        "function": (
            "exp(sum(coefficient[k] * T_k(2 ** (2 - "
            "resolution_band_id) - 1))) multiplied by source-declared "
            "scale-covariant factor"
        ),
        "requested_non_singleton_degree": degree,
        "members": derived_members,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population-receipt", type=Path, required=True)
    parser.add_argument("--non-singleton-degree", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"scale-function derivation already exists: {output}")
    receipt = literal_json_loads(arguments.population_receipt.read_bytes())
    write_json_atomic(
        output,
        _derive(receipt, arguments.non_singleton_degree),
        indent=2,
    )
    print(output)


match __name__:
    case "__main__":
        main()
    case _:
        pass
