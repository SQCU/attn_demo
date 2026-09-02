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
            "format": "attn_demo_complete_coefficient_population_rms_v2",
            "repository_revision": str() as measured_revision,
            "members": list() as members,
            **remaining,
        } if set(remaining).issuperset({
            "configuration",
            "device",
            "input_relation",
            "scale_covariant_relation",
            "scalar_relation",
        }):
            pass
        case malformed:
            raise TypeError(f"unsupported population receipt {malformed!r}")
    derived_members = []
    for member in members:
        match member:
            case {
                "source_member": str() as source_member,
                "entries": list() as entries,
                **remaining,
            } if set(remaining).issuperset({"source_identities"}):
                pass
            case malformed:
                raise TypeError(f"unsupported population member {malformed!r}")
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
