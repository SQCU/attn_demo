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

from codec.terminal_statistical_program import (  # noqa: E402
    evaluate_statistical_relation,
)
from codec.sit_continuous_experiment import (  # noqa: E402
    load_configuration,
)
from codec.sit_reference_oracle import target_coefficients  # noqa: E402
from src.data import open_spectral_autoencoding_data_module  # noqa: E402
from src.data.export import export_array  # noqa: E402


def _measure(
    targets: tuple[np.ndarray, ...],
    reconstructions: tuple[tuple[np.ndarray, ...], ...],
    evaluation: dict[str, object],
) -> tuple[float, dict[str, object]]:
    started = time.perf_counter()
    evaluation = evaluate_statistical_relation(
        targets,
        reconstructions,
        sample_keys=tuple(range(len(targets))),
        rate_values=tuple(range(len(reconstructions))),
        configuration=evaluation,
    )
    return time.perf_counter() - started, evaluation.report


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
