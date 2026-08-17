"""Measure compiled, CUDA-graph steady-state SIT encoder throughput."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.terminal_host import terminal_host_values  # noqa: E402

from codec.compiled_execution import compile_codec_model  # noqa: E402
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    load_configuration,
)
from codec.sit_reference_oracle import build_reference_codec  # noqa: E402
from src.data import open_spectral_autoencoding_data_module  # noqa: E402


def _measure(
    configuration_path: Path,
    *,
    documents: int,
    warmup_iterations: int,
    measurement_iterations: int,
) -> dict[str, object]:
    configuration = load_configuration(configuration_path)
    model_values = configuration["model"]
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = DTYPES[str(model_values["dtype"])]
    source = open_spectral_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=device,
        model_dtype=dtype,
    )
    key_start = int(configuration["training"]["sample_key_start"])
    preparation_started = time.perf_counter()
    encoder_tensors, training_context = source.prepare(tuple(
        key_start + index for index in range(documents)
    ))
    preparation_seconds = time.perf_counter() - preparation_started
    scale_values = encoder_tensors[0]
    patch_dimensions = tuple(
        int(values.shape[-1]) for values in scale_values
    )
    model = build_reference_codec(
        model_values,
        patch_dimensions,
        device=device,
        dtype=dtype,
    ).eval()
    compile_started = time.perf_counter()
    compile_codec_model(model, configuration)

    with torch.inference_mode():
        metadata_started = torch.cuda.Event(enable_timing=True)
        metadata_finished = torch.cuda.Event(enable_timing=True)
        for _ in range(warmup_iterations):
            metadata_tokens = model.encoder.tokenize_metadata(encoder_tensors)
        torch.cuda.synchronize(device)
        metadata_started.record()
        for _ in range(measurement_iterations):
            metadata_tokens = model.encoder.tokenize_metadata(encoder_tensors)
        metadata_finished.record()
        metadata_finished.synchronize()
        metadata_milliseconds = metadata_started.elapsed_time(
            metadata_finished
        ) / measurement_iterations
        metadata_layout = model.encoder.prepare_tokenized_metadata_layout(
            encoder_tensors,
            metadata_tokens,
        )
        execution_layout = model.encoder.prepare_execution_layout(
            encoder_tensors,
            metadata_layout,
        )
        model.encoder.forward_with_prepared_execution(
            encoder_tensors,
            metadata_tokens,
            execution_layout,
        )
        torch.cuda.synchronize(device)
        compilation_and_first_call_seconds = time.perf_counter() - compile_started
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            model.encoder.forward_with_prepared_execution(
                encoder_tensors,
                metadata_tokens,
                execution_layout,
            )
        for _ in range(warmup_iterations):
            graph.replay()
        torch.cuda.synchronize(device)
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record()
        for _ in range(measurement_iterations):
            graph.replay()
        finished.record()
        finished.synchronize()
    milliseconds = started.elapsed_time(finished) / measurement_iterations
    seconds = milliseconds / 1000.0
    content_offsets = encoder_tensors[1]
    live_rows = int(content_offsets[-1].item())
    document_rows = tuple(
        int(value) for value in terminal_host_values(content_offsets.diff())
    )
    return {
        "format": "sit_compiled_encoder_throughput_v1",
        "configuration": str(configuration_path),
        "commit": None,
        "device": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "torch": torch.__version__,
        "documents": documents,
        "rows_per_scale": [int(values.shape[0]) for values in scale_values],
        "live_coefficient_rows": live_rows,
        "minimum_document_rows": min(document_rows),
        "maximum_document_rows": max(document_rows),
        "mean_document_rows": sum(document_rows) / len(document_rows),
        "patch_dimensions": list(patch_dimensions),
        "parameter_count": sum(
            parameter.numel() for parameter in model.encoder.parameters()
        ),
        "data_preparation_seconds": preparation_seconds,
        "literal_metadata_tokenization_milliseconds": metadata_milliseconds,
        "compilation_and_first_call_seconds": (
            compilation_and_first_call_seconds
        ),
        "steady_state_encoder_milliseconds": milliseconds,
        "steady_state_documents_per_second": documents / seconds,
        "steady_state_coefficient_rows_per_second": live_rows / seconds,
        "target_coefficient_count": int(
            training_context["target"].bricks.numel()
        ),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--documents", type=int, required=True)
    parser.add_argument("--warmup-iterations", type=int, default=30)
    parser.add_argument("--measurement-iterations", type=int, default=200)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = _measure(
        arguments.config.expanduser().resolve(),
        documents=arguments.documents,
        warmup_iterations=arguments.warmup_iterations,
        measurement_iterations=arguments.measurement_iterations,
    )
    result["commit"] = subprocess.check_output(
        ("git", "rev-parse", "HEAD"),
        cwd=ROOT,
        text=True,
    ).strip()
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        output = arguments.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
