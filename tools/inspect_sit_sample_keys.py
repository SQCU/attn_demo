"""Report coefficient and spectral-patch geometry for selected SIT samples."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from typing import cast

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_configuration import (  # noqa: E402
    continuous_sit_config_from_mapping,
)
from codec.sit_continuous_experiment import load_configuration  # noqa: E402
from src.data import (  # noqa: E402
    CoefficientBatch,
    EpsilonSuccessorTargets,
    open_spectral_autoencoding_data_module,
)


def _moments(values: torch.Tensor) -> dict[str, float | int | None]:
    samples = values.detach().float()
    if samples.numel() == 0:
        return {
            "scalar_count": 0,
            "mean": None,
            "rms": None,
            "maximum_absolute": None,
            "energy": 0.0,
        }
    return {
        "scalar_count": samples.numel(),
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
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=configuration["model"],
        data_configuration=configuration["data"],
        device=device,
        model_dtype=torch.float32,
    )
    encoder_tensors, training_context = data_module.prepare(sample_keys)
    model_config = continuous_sit_config_from_mapping(
        configuration["model"],
        (
            encoder_tensors.values.shape[-1],
            encoder_tensors.values.shape[-1],
        ),
    )
    coefficients = cast(CoefficientBatch, training_context["target"])
    scale_document_offsets = cast(
        tuple[torch.Tensor, ...],
        training_context["scale_document_offsets"],
    )
    scale_counts = cast(
        tuple[int, ...],
        training_context["tokens_per_scale"],
    )
    rows = []
    scale_offsets = tuple(
        sum(scale_counts[:scale])
        for scale in range(len(scale_counts))
    )
    for document_index, sample_key in enumerate(sample_keys):
        document = coefficients.document(document_index)
        scale_rows = []
        for scale, values in enumerate(scale_values):
            offsets = scale_document_offsets[scale]
            start = int(offsets[document_index])
            stop = int(offsets[document_index + 1])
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
    epsilon_successor_targets = cast(
        EpsilonSuccessorTargets | None,
        training_context["epsilon_successor_targets"],
    )
    return {
        "configuration": str(configuration_path),
        "sample_count": len(sample_keys),
        "completed_scale_counts": training_context[
            "completed_scale_counts"
        ],
        "epsilon_successor": (
            None
            if epsilon_successor_targets is None
            else {
                "teacher_configured": (
                    model_config.epsilon_successor is not None
                ),
                "student_configured": (
                    model_config.epsilon_successor is not None
                    and model_config.epsilon_successor.student is not None
                ),
                "decoder_configured": (
                    model_config.epsilon_successor is not None
                ),
                "event_rows": epsilon_successor_targets.mask_ids.shape[0],
                "epsilon_count": epsilon_successor_targets.mask_ids.shape[1],
                "rate_count": epsilon_successor_targets.rate_count,
                "event_rows_by_rate": [
                    int(
                        epsilon_successor_targets.rate_ids.eq(rate).sum()
                    )
                    for rate in range(
                        epsilon_successor_targets.rate_count
                    )
                ],
                "valid_events": int(
                    epsilon_successor_targets.validity.sum()
                ),
                "live_child_fraction": [
                    float(
                        (
                            (
                                epsilon_successor_targets.mask_ids
                                >> child
                            )
                            & 1
                        )[epsilon_successor_targets.validity].float().mean()
                    )
                    for child in range(4)
                ],
            }
        ),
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
