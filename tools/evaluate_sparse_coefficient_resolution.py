"""Measure the public sparse-coefficient-to-codec-operand boundary."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.terminal_host import terminal_host_scalar  # noqa: E402

from codec.sit_continuous_experiment import load_configuration  # noqa: E402
from src.data import (  # noqa: E402
    acquire_sparse_coefficient_program,
    allocate_sparse_coefficient_token_workspace,
    open_sparse_multilod_autoencoding_data_module,
    prepare_sparse_multilod_ground_truth_batch,
    release_sparse_coefficient_program,
    retire_sparse_coefficient_program,
    stage_sparse_coefficient_program,
)


def evaluate(
    configuration_path: Path,
    *,
    document_count: int,
    warmup_calls: int,
    measured_calls: int,
    device_index: int,
) -> dict[str, object]:
    """Resolve one real resident coefficient publication repeatedly."""

    configuration = load_configuration(configuration_path)
    model = configuration["model"]
    training = configuration["training"]
    device = torch.device("cuda", device_index)
    torch.cuda.set_device(device)
    data_module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model,
        data_configuration=configuration["data"],
        device=device,
        policy_document_capacity=document_count,
    )
    scale_count = int(
        training["resolution_curriculum"][
            "initial_completed_scale_count"
        ]
    )
    data_module, staged = acquire_sparse_coefficient_program(
        data_module, document_count
    )
    torch.arange(document_count, out=staged.sample_ids)
    data_module, staged = stage_sparse_coefficient_program(
        data_module, staged, scale_count
    )
    data_module, coefficients = retire_sparse_coefficient_program(
        data_module, staged
    )
    workspace = allocate_sparse_coefficient_token_workspace(
        coefficients.values,
        row_capacity=coefficients.values.shape[0],
        document_capacity=document_count,
        scale_capacity=scale_count,
        metadata_descriptor_width=int(
            model["metadata_rvq"]["descriptor_width"]
        ),
    )

    for _ in range(warmup_calls):
        prepare_sparse_multilod_ground_truth_batch(
            data_module, coefficients, workspace
        )
    torch.cuda.synchronize(device)
    started = torch.cuda.Event(enable_timing=True)
    finished = torch.cuda.Event(enable_timing=True)
    started.record()
    for _ in range(measured_calls):
        prepared = prepare_sparse_multilod_ground_truth_batch(
            data_module, coefficients, workspace
        )
    finished.record()
    finished.synchronize()

    milliseconds = started.elapsed_time(finished) / measured_calls
    logical_rows = int(terminal_host_scalar(coefficients.logical_row_count))
    result = {
        "configuration": str(configuration_path),
        "documents_per_call": document_count,
        "scales": scale_count,
        "logical_coefficient_rows": logical_rows,
        "coefficient_rows_per_document": logical_rows / document_count,
        "workspace_row_capacity": coefficients.values.shape[0],
        "metadata_rows": prepared.metadata_rvq_rows.values.shape[0],
        "milliseconds_per_call": milliseconds,
        "images_per_second": document_count * 1000.0 / milliseconds,
        "target_images_per_second": 1_000_000.0,
        "target_fraction": (
            document_count * 1000.0 / milliseconds / 1_000_000.0
        ),
    }
    data_module = release_sparse_coefficient_program(
        data_module, staged, torch.cuda.current_stream(device)
    )
    return result


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--configuration",
        type=Path,
        default=(
            ROOT
            / "configs"
            / "sit_continuous_sparse_multilod_sm120_linear_metadata_30s.json"
        ),
    )
    parser.add_argument("--documents", type=int, default=4096)
    parser.add_argument("--warmup-calls", type=int, default=16)
    parser.add_argument("--measured-calls", type=int, default=128)
    parser.add_argument("--device", type=int, default=0)
    arguments = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                arguments.configuration,
                document_count=arguments.documents,
                warmup_calls=arguments.warmup_calls,
                measured_calls=arguments.measured_calls,
                device_index=arguments.device,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
