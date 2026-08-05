"""Compare direct gather and reference spectral Morton patch preparation."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_experiment import load_configuration  # noqa: E402
from src.data import open_spectral_autoencoding_data_module  # noqa: E402
from src.data.spectral_patches import (  # noqa: E402
    prepare_spectral_morton_chunks,
    prepare_spectral_morton_chunks_reference,
)


def _measure(function, coefficients, tokens, cells, iterations, device):
    for _ in range(2):
        function(
            coefficients,
            maximum_tokens_per_scale=tokens,
            cells_per_patch=cells,
        )
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    result = None
    for _ in range(iterations):
        result = function(
            coefficients,
            maximum_tokens_per_scale=tokens,
            cells_per_patch=cells,
        )
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    return result, seconds


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--experiment-config", type=Path, required=True)
    parser.add_argument("--data-config", required=True)
    parser.add_argument("--microbatch", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--sample-key-start", type=int, required=True)
    parser.add_argument("--device", required=True)
    arguments = parser.parse_args()
    configuration = load_configuration(arguments.experiment_config)
    device = torch.device(arguments.device)
    torch.cuda.set_device(device)
    model = configuration["model"]
    module = open_spectral_autoencoding_data_module(
        model_configuration=model,
        data_configuration={
            **configuration["data"],
            "configuration": arguments.data_config,
        },
        device=device,
        model_dtype=getattr(torch, str(model["dtype"])),
    )
    keys = tuple(
        arguments.sample_key_start + index
        for index in range(arguments.microbatch)
    )
    coefficients = module.source(keys)
    direct, direct_seconds = _measure(
        prepare_spectral_morton_chunks,
        coefficients,
        module.tokens_per_scale,
        module.cells_per_patch,
        arguments.iterations,
        device,
    )
    reference, reference_seconds = _measure(
        prepare_spectral_morton_chunks_reference,
        coefficients,
        module.tokens_per_scale,
        module.cells_per_patch,
        arguments.iterations,
        device,
    )
    differences = []
    for candidate, expected in zip(
        direct.scale_values,
        reference.scale_values,
    ):
        difference = candidate.float() - expected.float()
        differences.append(
            {
                "maximum_absolute": float(difference.abs().max()),
                "rms": float(difference.square().mean().sqrt()),
            }
        )
    print(
        json.dumps(
            {
                "documents": arguments.microbatch,
                "iterations": arguments.iterations,
                "direct_seconds": direct_seconds,
                "reference_seconds": reference_seconds,
                "direct_images_per_second": (
                    arguments.microbatch
                    * arguments.iterations
                    / direct_seconds
                ),
                "reference_images_per_second": (
                    arguments.microbatch
                    * arguments.iterations
                    / reference_seconds
                ),
                "speedup": reference_seconds / direct_seconds,
                "coefficient_difference": differences,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
