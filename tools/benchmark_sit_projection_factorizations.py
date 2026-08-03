"""Measure the deployed SIT coefficient projection operators on real framing."""

from argparse import ArgumentParser
import json
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_configuration import (  # noqa: E402
    continuous_sit_config_from_mapping,
    scale_token_counts,
)
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    load_configuration,
)
from de_fault_transformer.factorized_projection import (  # noqa: E402
    SharedBasisInputProjectionBank,
    SharedBasisOutputProjectionBank,
)
from src.data import (  # noqa: E402
    open_source,
    prepare_batch,
    prepare_spectral_autoencoding,
    serialization_from_data_configuration,
)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _measure(configuration_path: Path, benchmark: dict[str, object]):
    configuration = load_configuration(configuration_path)
    model_values = configuration["model"]
    data = configuration["data"]
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = DTYPES[str(model_values["dtype"])]
    documents = int(benchmark["physical_documents"])
    source = open_source(
        str(data["source"]),
        config=data["config"],
        device=device,
    )
    sample_start = int(configuration["training"]["sample_key_start"])
    task = prepare_spectral_autoencoding(
        prepare_batch(
            source,
            tuple(sample_start + index for index in range(documents)),
        ),
        serialization=serialization_from_data_configuration(data),
        tokens_per_scale=scale_token_counts(model_values),
        cells_per_patch=tuple(
            int(value) for value in model_values["cells_per_patch"]
        ),
        model_dtype=dtype,
    )
    patches = task.model_input
    model_config = continuous_sit_config_from_mapping(
        model_values,
        patches.patch_dimensions,
    )
    projection_config = model_config.projection_factorization
    encoder = SharedBasisInputProjectionBank(
        model_config.patch_dimensions,
        model_config.hidden_dim,
        projection_config,
        device=device,
        dtype=dtype,
    ).train()
    decoder = SharedBasisOutputProjectionBank(
        model_config.hidden_dim,
        model_config.patch_dimensions,
        projection_config,
        device=device,
        dtype=dtype,
    ).train()
    rows_per_scale = tuple(values.shape[0] for values in patches.scale_values)
    encoder.preflight(rows_per_scale)
    decoder.preflight(rows_per_scale)
    scale_values = tuple(
        values.detach().requires_grad_(True) for values in patches.scale_values
    )
    hidden = torch.randn(
        patches.framing.positions.shape[0],
        model_config.hidden_dim,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )

    def iteration() -> None:
        encoder.zero_grad(set_to_none=True)
        decoder.zero_grad(set_to_none=True)
        for values in scale_values:
            values.grad = None
        hidden.grad = None
        embedded = encoder(scale_values)
        decoded = decoder(hidden, patches.framing.scale_sequence_indices)
        objective = torch.stack(tuple(
            values.float().square().mean()
            for values in (*embedded, *decoded)
        )).sum()
        objective.backward()

    for _ in range(int(benchmark["warmup_iterations"])):
        iteration()
    torch.cuda.synchronize(device)

    milliseconds = []
    wall_seconds = []
    for _ in range(int(benchmark["measurement_iterations"])):
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        wall_started = time.perf_counter()
        started.record()
        iteration()
        finished.record()
        finished.synchronize()
        wall_seconds.append(time.perf_counter() - wall_started)
        milliseconds.append(started.elapsed_time(finished))

    refresh_milliseconds = []
    for _ in range(int(benchmark["refresh_measurement_iterations"])):
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record()
        encoder.refresh_low_precision_training_state_()
        decoder.refresh_low_precision_training_state_()
        finished.record()
        finished.synchronize()
        refresh_milliseconds.append(started.elapsed_time(finished))

    parameters = tuple(encoder.parameters()) + tuple(decoder.parameters())
    median_seconds = statistics.median(milliseconds) / 1000.0
    refresh_seconds = statistics.median(refresh_milliseconds) / 1000.0
    return {
        "configuration": str(configuration_path),
        "name": str(configuration["name"]),
        "projection_factorization": dict(
            model_values["projection_factorization"]
        ),
        "documents": documents,
        "rows_per_scale": rows_per_scale,
        "patch_dimensions": model_config.patch_dimensions,
        "parameter_count": sum(parameter.numel() for parameter in parameters),
        "trainable_storage_bytes": sum(
            parameter.numel() * parameter.element_size()
            for parameter in parameters
        ),
        "device_milliseconds": {
            "p20": _percentile(milliseconds, 0.2),
            "median": statistics.median(milliseconds),
            "p80": _percentile(milliseconds, 0.8),
        },
        "wall_milliseconds_median": statistics.median(wall_seconds) * 1000.0,
        "projection_documents_per_second": documents / median_seconds,
        "refresh_milliseconds_median": statistics.median(
            refresh_milliseconds
        ),
        "amortized_projection_documents_per_second": {
            str(accumulations): (
                documents * accumulations
                / (median_seconds * accumulations + refresh_seconds)
            )
            for accumulations in benchmark["gradient_accumulations"]
        },
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args()
    benchmark_path = arguments.config.expanduser().resolve()
    benchmark = json.loads(benchmark_path.read_text())
    measurements = [
        _measure(ROOT / path, benchmark)
        for path in benchmark["configurations"]
    ]
    output = ROOT / str(benchmark["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(measurements, indent=2) + "\n")
    print(json.dumps(measurements, indent=2))


if __name__ == "__main__":
    main()
