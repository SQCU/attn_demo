"""Materialize deterministic dragon fields as coefficient-only archive parts."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_experiment import load_configuration  # noqa: E402
from src.data.configuration import (  # noqa: E402
    load_data_source_configuration,
)
from src.data.image_serialization import (  # noqa: E402
    CELL_MAJOR_COEFFICIENT_ARCHIVE_FORMAT,
)
from src.data.source import open_source  # noqa: E402
from src.data.spectral_autoencoding import (  # noqa: E402
    serialization_from_model_configuration,
)
from src.terminal_host import terminal_host_array  # noqa: E402


def _part_records(
    producer,
    keys: tuple[int, ...],
    *,
    microbatch: int,
    storage_dtype: torch.dtype,
):
    records = []
    for start in range(0, len(keys), microbatch):
        selected = keys[start : start + microbatch]
        batch = producer(selected)
        for document_index, sample_key in enumerate(selected):
            document = batch.document(document_index)
            records.append(
                (
                    sample_key,
                    terminal_host_array(
                        document.bricks.flatten(), dtype=storage_dtype
                    ),
                    (
                        document.layout.channels,
                        document.layout.height,
                        document.layout.width,
                        document.layout.levels,
                    ),
                    terminal_host_array(
                        document.source_parameters, dtype=torch.float32
                    ),
                )
            )
    return tuple(records)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--experiment-config", type=Path, required=True)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--sample-key-start", type=int, required=True)
    parser.add_argument("--sample-count", type=int, required=True)
    parser.add_argument("--documents-per-part", type=int, required=True)
    parser.add_argument("--microbatch", type=int, required=True)
    parser.add_argument("--storage-dtype", required=True)
    parser.add_argument("--device", required=True)
    arguments = parser.parse_args()
    configuration = load_configuration(arguments.experiment_config)
    serialization = serialization_from_model_configuration(
        configuration["model"]
    )
    source_configuration = load_data_source_configuration(
        arguments.source_config
    )
    device = torch.device(arguments.device)
    torch.cuda.set_device(device)
    producer = open_source(
        str(source_configuration["source"]),
        config=source_configuration["config"],
        device=device,
        serialization=serialization,
    )
    destination = arguments.destination
    if not destination.is_absolute():
        destination = ROOT / destination
    destination.mkdir(parents=True, exist_ok=True)
    storage_dtype = getattr(torch, arguments.storage_dtype)
    all_keys = tuple(
        arguments.sample_key_start + index
        for index in range(arguments.sample_count)
    )
    for part, start in enumerate(
        range(0, len(all_keys), arguments.documents_per_part)
    ):
        keys = all_keys[start : start + arguments.documents_per_part]
        records = _part_records(
            producer,
            keys,
            microbatch=arguments.microbatch,
            storage_dtype=storage_dtype,
        )
        offsets = [0]
        for _, values, _, _ in records:
            offsets.append(offsets[-1] + values.size)
        path = destination / f"part_{part:05d}.npz"
        np.savez(
            path,
            coefficient_value=np.concatenate(
                tuple(values for _, values, _, _ in records)
            ),
            coefficient_offset=np.asarray(offsets, dtype=np.int64),
            sample_key=np.asarray(
                tuple(key for key, _, _, _ in records),
                dtype=np.int64,
            ),
            pshape=np.asarray(
                tuple(shape for _, _, shape, _ in records),
                dtype=np.int32,
            ),
            source_parameters=np.stack(
                tuple(parameters for _, _, _, parameters in records)
            ),
            transform=np.asarray(serialization.transform),
            ordering=np.asarray(serialization.ordering),
            scalar_order=np.asarray(CELL_MAJOR_COEFFICIENT_ARCHIVE_FORMAT),
            cells_per_brick=np.asarray(
                serialization.cells_per_brick,
                dtype=np.int32,
            ),
            build_configuration=np.asarray(
                json.dumps(
                    {
                        "experiment_config": str(arguments.experiment_config),
                        "source_config": arguments.source_config,
                        "sample_key_start": arguments.sample_key_start,
                        "sample_count": arguments.sample_count,
                        "storage_dtype": arguments.storage_dtype,
                    },
                    sort_keys=True,
                )
            ),
        )
        print(path, len(records), offsets[-1], flush=True)


if __name__ == "__main__":
    main()
