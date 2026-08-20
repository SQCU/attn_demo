"""Autoencoder-free residual-energy decomposition for the chirp gauge.

This is the audio-instance rent audit required by
`docs/refinement-poset-codec-schema.md`: for each procedural family it
reports round-trip exactness, identity-gauge versus oracle-gauge detail
energy, the Parseval residual of the identity gauge, and epsilon-truncation
curves under both gauges.  The decoder is never called.
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_sources = _load(
    "audio_synthetic_sources",
    "src/data/audio_synthetic_sources.py",
)
_lifting = _load("chirp_gauged_lifting", "src/data/chirp_gauged_lifting.py")
FAMILY_NAMES = _sources.FAMILY_NAMES
synthesize_family = _sources.synthesize_family
analyze_chirp_gauged = _lifting.analyze_chirp_gauged
critical_field = _lifting.critical_field
synthesize_chirp_gauged = _lifting.synthesize_chirp_gauged
transport_gauge_track = _lifting.transport_gauge_track
truncate_by_epsilon = _lifting.truncate_by_epsilon


def evaluate_document(
    samples: torch.Tensor,
    oracle_omega: torch.Tensor,
    scale_count: int,
    log_epsilons: list[float],
) -> dict:
    identity = analyze_chirp_gauged(samples, scale_count)
    tracks = transport_gauge_track(oracle_omega, scale_count)
    gauged = analyze_chirp_gauged(samples, scale_count, tracks)
    total_energy = float((samples * samples).sum().item())
    result: dict = {"signal_energy": total_energy}
    for name, pyramid in (("identity", identity), ("oracle", gauged)):
        reconstructed = synthesize_chirp_gauged(pyramid)
        round_trip = float((reconstructed - samples).abs().max().item())
        detail_energy = [
            float((detail * detail).sum().item())
            for detail in pyramid.details
        ]
        coefficient_energy = sum(detail_energy) + float(
            (pyramid.approximation * pyramid.approximation).sum().item()
        )
        entry = {
            "round_trip_max_abs": round_trip,
            "detail_energy_per_scale": detail_energy,
            "total_detail_energy": sum(detail_energy),
            "parseval_residual": abs(coefficient_energy - total_energy),
        }
        rms = math.sqrt(total_energy / samples.shape[0])
        if rms > 0.0:
            document_rms = torch.tensor(rms, dtype=samples.dtype)
            taus = critical_field(pyramid, document_rms)
            curve = []
            for log_epsilon in log_epsilons:
                truncated, retained = truncate_by_epsilon(
                    pyramid,
                    taus,
                    log_epsilon,
                )
                decoded = synthesize_chirp_gauged(truncated)
                mse = float(
                    ((decoded - samples) ** 2).mean().item()
                )
                curve.append(
                    {
                        "log_epsilon": log_epsilon,
                        "retained_details": retained,
                        "normalized_mse": mse * samples.shape[0] / total_energy,
                    }
                )
            entry["truncation_curve"] = curve
        result[name] = entry
    return result


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    # SEARCHED defaults: pilot-scale document geometry and sweep density.
    parser.add_argument("--sample-count", type=int, default=4096)
    parser.add_argument("--scale-count", type=int, default=6)
    parser.add_argument("--documents-per-family", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "figures"
        / "training_evidence"
        / "chirp_gauge_audio_pilot"
        / "receipt.json",
    )
    arguments = parser.parse_args()

    # SEARCHED: nine historical anchors reused as the log-epsilon grid.
    log_epsilons = [
        math.log(value)
        for value in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
    ]
    generator = torch.Generator().manual_seed(arguments.seed)
    families: dict = {}
    for family in FAMILY_NAMES:
        documents = []
        for _ in range(arguments.documents_per_family):
            document = synthesize_family(
                family,
                arguments.sample_count,
                generator,
            )
            documents.append(
                evaluate_document(
                    document.samples,
                    document.oracle_omega,
                    arguments.scale_count,
                    log_epsilons,
                )
            )
        families[family] = documents
        mean_identity = sum(
            entry["identity"]["total_detail_energy"] for entry in documents
        ) / len(documents)
        mean_oracle = sum(
            entry["oracle"]["total_detail_energy"] for entry in documents
        ) / len(documents)
        worst_round_trip = max(
            max(
                entry["identity"]["round_trip_max_abs"],
                entry["oracle"]["round_trip_max_abs"],
            )
            for entry in documents
        )
        ratio = mean_oracle / mean_identity if mean_identity > 0 else 0.0
        print(
            f"{family:>10}: identity detail {mean_identity:12.4f}"
            f"  oracle detail {mean_oracle:12.4f}"
            f"  ratio {ratio:8.5f}"
            f"  worst round-trip {worst_round_trip:.3e}"
        )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(
            {
                "sample_count": arguments.sample_count,
                "scale_count": arguments.scale_count,
                "documents_per_family": arguments.documents_per_family,
                "seed": arguments.seed,
                "log_epsilons": log_epsilons,
                "families": families,
            },
            indent=2,
        )
    )
    print(f"receipt: {arguments.output}")


if __name__ == "__main__":
    main()
