"""Measure committed coefficient data preparation implementations."""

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


def _open(configuration, data_configuration, device):
    model = configuration["model"]
    return open_spectral_autoencoding_data_module(
        model_configuration=model,
        data_configuration={
            **configuration["data"],
            "configuration": data_configuration,
        },
        device=device,
        model_dtype=getattr(torch, str(model["dtype"])),
    )


def _measure(module, keys, warmup, iterations, device):
    for index in range(warmup):
        module.prepare(tuple(key + index * len(keys) for key in keys))
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    for index in range(iterations):
        module.prepare(
            tuple(
                key + (warmup + index) * len(keys)
                for key in keys
            )
        )
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    return {
        "seconds": seconds,
        "images": iterations * len(keys),
        "images_per_second": iterations * len(keys) / seconds,
    }


def main():
    parser = ArgumentParser()
    parser.add_argument("--experiment-config", type=Path, required=True)
    parser.add_argument("--candidate-data-config", required=True)
    parser.add_argument("--reference-data-config")
    parser.add_argument("--microbatch", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--sample-key-start", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    configuration = load_configuration(arguments.experiment_config)
    device = torch.device(arguments.device)
    torch.cuda.set_device(device)
    keys = tuple(
        arguments.sample_key_start + index
        for index in range(arguments.microbatch)
    )
    candidate = _open(
        configuration,
        arguments.candidate_data_config,
        device,
    )
    candidate_example = candidate.prepare(keys)
    report = {
        "candidate": _measure(
            candidate,
            keys,
            arguments.warmup,
            arguments.iterations,
            device,
        )
    }
    report["candidate"]["data_configuration"] = (
        arguments.candidate_data_config
    )
    if arguments.reference_data_config is not None:
        reference = _open(
            configuration,
            arguments.reference_data_config,
            device,
        )
        reference_example = reference.prepare(keys)
        report["reference"] = _measure(
            reference,
            keys,
            arguments.warmup,
            arguments.iterations,
            device,
        )
        report["reference"]["data_configuration"] = (
            arguments.reference_data_config
        )
        candidate_rows = candidate_example[0][0]
        reference_rows = reference_example[0][0]
        scale_differences = []
        for candidate_scale, reference_scale in zip(
            candidate_rows,
            reference_rows,
        ):
            difference = (
                candidate_scale.float() - reference_scale.float()
            )
            scale_differences.append(
                {
                    "maximum_absolute": float(difference.abs().max()),
                    "rms": float(difference.square().mean().sqrt()),
                    "reference_rms": float(
                        reference_scale.float().square().mean().sqrt()
                    ),
                }
            )
        report["coefficient_difference"] = scale_differences
        report["candidate_over_reference_throughput"] = (
            report["candidate"]["images_per_second"]
            / report["reference"]["images_per_second"]
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
