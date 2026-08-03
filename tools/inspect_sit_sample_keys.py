"""Report coefficient and spectral-patch geometry for selected SIT samples."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_configuration import scale_token_counts  # noqa: E402
from codec.sit_continuous_experiment import load_configuration  # noqa: E402
from src.data import (  # noqa: E402
    open_source,
    prepare_batch,
    prepare_spectral_autoencoding,
    serialization_from_data_configuration,
)


def _moments(values: torch.Tensor) -> dict[str, float]:
    samples = values.detach().float()
    return {
        "mean": float(samples.mean()),
        "rms": float(samples.square().mean().sqrt()),
        "maximum_absolute": float(samples.abs().max()),
        "energy": float(samples.square().sum()),
    }


def inspect(
    configuration_path: Path,
    sample_keys: tuple[int, ...],
    *,
    device_name: str,
) -> dict[str, object]:
    configuration = load_configuration(configuration_path)
    device = torch.device(device_name)
    source = open_source(
        str(configuration["data"]["source"]),
        config=configuration["data"]["config"],
        device=device,
    )
    task = prepare_spectral_autoencoding(
        prepare_batch(source, sample_keys),
        serialization=serialization_from_data_configuration(
            configuration["data"]
        ),
        tokens_per_scale=scale_token_counts(configuration["model"]),
        cells_per_patch=(
            None
            if "cells_per_patch" not in configuration["model"]
            else tuple(
                int(value)
                for value in configuration["model"]["cells_per_patch"]
            )
        ),
        model_dtype=torch.float32,
    )
    coefficients = task.target
    patches = task.model_input
    rows = []
    scale_counts = patches.framing.tokens_per_scale
    scale_offsets = tuple(
        sum(scale_counts[:scale])
        for scale in range(len(scale_counts))
    )
    for document_index, sample_key in enumerate(sample_keys):
        document = coefficients.document(document_index)
        scale_rows = []
        for scale, values in enumerate(patches.scale_values):
            scale_document_offsets = (
                patches.framing.scale_document_offsets[scale]
            )
            start = int(scale_document_offsets[document_index])
            stop = int(scale_document_offsets[document_index + 1])
            scale_rows.append(
                {
                    "scale": scale,
                    "sequence_start": scale_offsets[scale],
                    "positions": stop - start,
                    "maximum_positions": scale_counts[scale],
                    **_moments(values[start:stop]),
                }
            )
        rows.append(
            {
                "sample_key": sample_key,
                "layout": {
                    "height": document.layout.height,
                    "width": document.layout.width,
                    "levels": document.layout.levels,
                    "channels": document.layout.channels,
                },
                "coefficients": _moments(document.bricks),
                "scales": scale_rows,
            }
        )
    return {
        "configuration": str(configuration_path),
        "sample_count": len(sample_keys),
        "samples": rows,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sample-key", type=int, action="append", required=True)
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    print(
        json.dumps(
            inspect(
                arguments.config,
                tuple(arguments.sample_key),
                device_name=arguments.device,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
