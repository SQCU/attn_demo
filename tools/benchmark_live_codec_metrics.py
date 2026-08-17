"""Compare exhaustive and intermittent terminal codec metric latency."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.export_metrics import strict_export_statistics_ragged  # noqa: E402
from codec.sit_continuous_experiment import (  # noqa: E402
    load_configuration,
)
from codec.sit_reference_oracle import target_coefficients  # noqa: E402
from src.data import open_spectral_autoencoding_data_module  # noqa: E402
from src.data.export import export_array  # noqa: E402


def _metric_arguments(evaluation: dict[str, object]) -> dict[str, object]:
    configured_fields = evaluation["geometry_field_names"]
    configured_nulls = evaluation["geometry_null_names"]
    return {
        "histogram_bins": int(evaluation["histogram_bins"]),
        "geometry_views": int(evaluation["geometry_views"]),
        "geometry_side": int(evaluation["geometry_side"]),
        "geometry_workers": int(evaluation["geometry_workers"]),
        "geometry_directions": int(evaluation["geometry_directions"]),
        "geometry_level_fractions": tuple(
            float(value)
            for value in evaluation["geometry_level_fractions"]
        ),
        "geometry_texture_radii": tuple(
            int(value) for value in evaluation["geometry_texture_radii"]
        ),
        "geometry_field_names": (
            None
            if configured_fields is None
            else tuple(str(value) for value in configured_fields)
        ),
        "geometry_null_names": (
            None
            if configured_nulls is None
            else tuple(str(value) for value in configured_nulls)
        ),
        "geometry_eps": float(evaluation["geometry_epsilon"]),
        "covariance_views": int(evaluation["covariance_views"]),
        "covariance_lag_radius": int(evaluation["covariance_lag_radius"]),
        "eps": float(evaluation["image_metric_epsilon"]),
        "rounding_digits": int(evaluation["rounding_digits"]),
        "color_support_acceptance_margin": float(
            evaluation["color_support_acceptance_margin"]
        ),
    }


def _measure(
    targets: tuple[np.ndarray, ...],
    reconstructions: tuple[tuple[np.ndarray, ...], ...],
    evaluation: dict[str, object],
) -> tuple[float, dict[str, object]]:
    started = time.perf_counter()
    report = strict_export_statistics_ragged(
        targets,
        reconstructions,
        sample_keys=tuple(range(len(targets))),
        rate_values=tuple(range(len(reconstructions))),
        **_metric_arguments(evaluation),
    )
    return time.perf_counter() - started, report


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sample-key", type=int, action="append", required=True)
    parser.add_argument("--rates", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    configuration = load_configuration(arguments.config)
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=configuration["model"],
        data_configuration=configuration["data"],
        device=torch.device("cpu"),
        model_dtype=torch.float32,
    )
    prepared = data_module.prepare(tuple(arguments.sample_key))
    coefficients = target_coefficients(prepared)
    targets = tuple(
        export_array(document.bricks, document.layout)
        for document in (
            coefficients.document(index)
            for index in range(coefficients.document_count)
        )
    )
    fractions = np.linspace(0.25, 1.0, arguments.rates)
    reconstructions = tuple(
        tuple(
            np.clip(
                target.mean(axis=(-2, -1), keepdims=True)
                + fraction
                * (target - target.mean(axis=(-2, -1), keepdims=True)),
                0.0,
                1.0,
            ).astype(np.float32)
            for target in targets
        )
        for fraction in fractions
    )

    exhaustive = dict(configuration["evaluation"])
    live = dict(exhaustive)
    live.update(dict(exhaustive["profiles"]["live"]))
    live_views = min(int(live["geometry_views"]), len(targets))
    live_rates = min(
        int(live["intermittent"]["last_complete_scales"]),
        len(reconstructions),
    )
    live_targets = targets[:live_views]
    live_reconstructions = tuple(
        tuple(rate[:live_views])
        for rate in reconstructions[-live_rates:]
    )

    exhaustive_seconds, exhaustive_report = _measure(
        targets,
        reconstructions,
        exhaustive,
    )
    live_seconds, live_report = _measure(
        live_targets,
        live_reconstructions,
        live,
    )
    report = {
        "format": "sit_terminal_metric_profile_benchmark_v1",
        "config": str(arguments.config),
        "exhaustive": {
            "seconds": exhaustive_seconds,
            "views": len(targets),
            "rates": len(reconstructions),
            "metric_configuration": exhaustive_report["configuration"],
        },
        "live": {
            "seconds": live_seconds,
            "views": len(live_targets),
            "rates": len(live_reconstructions),
            "metric_configuration": live_report["configuration"],
        },
        "latency_reduction": exhaustive_seconds / live_seconds,
    }
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    output = arguments.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
