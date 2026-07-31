"""Compiled-only SM120 throughput benchmark for strict MPSAE serving.

Coefficient preparation and terminal JPEG exchange measurements happen before
the timed region. Encoding measures configuration-truncated absolute Morton
prefixes to categorical IDs. Decoding measures categorical IDs plus complete
public geometry to coefficient documents. No raster value enters either
compiled program.
"""

from argparse import ArgumentParser
from collections.abc import Callable
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import NamedTuple

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.mpsae import Codec  # noqa: E402
from codec.mpsae_configuration import mpsae_config_from_mapping  # noqa: E402
from src.data import (  # noqa: E402
    CoefficientBatch,
    CoefficientGeometry,
    EncoderCoefficientStream,
    open_source,
    pack_encoder_morton_prefixes,
    prepare_batch,
    prefix_token_schedule,
    token_coefficient_pair_count,
)
from src.data.export import encode_jpeg  # noqa: E402


DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


class Measurement(NamedTuple):
    report: dict[str, object]
    output: object


def _synchronize(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def _mark_step(enabled: bool) -> None:
    if enabled:
        torch.compiler.cudagraph_mark_step_begin()


def _measure_compiled(
    function: Callable[[], object],
    *,
    warmup_iterations: int,
    timed_iterations: int,
    samples: int,
    mark_steps: bool,
    device: torch.device,
) -> Measurement:
    with torch.inference_mode():
        compilation_started = time.perf_counter()
        _mark_step(mark_steps)
        output = function()
        _synchronize(device)
        first_invocation_seconds = time.perf_counter() - compilation_started

        for _ in range(warmup_iterations - 1):
            _mark_step(mark_steps)
            output = function()
        _synchronize(device)

        resident_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        wall_observations = []
        device_observations = []
        for _ in range(samples):
            started = torch.cuda.Event(enable_timing=True)
            finished = torch.cuda.Event(enable_timing=True)
            wall_started = time.perf_counter()
            started.record()
            for _ in range(timed_iterations):
                _mark_step(mark_steps)
                output = function()
            finished.record()
            _synchronize(device)
            wall_observations.append(
                (time.perf_counter() - wall_started) / timed_iterations
            )
            device_observations.append(
                started.elapsed_time(finished)
                / (1_000.0 * timed_iterations)
            )

    wall_median = statistics.median(wall_observations)
    device_median = statistics.median(device_observations)
    return Measurement(
        report={
            "first_compiled_invocation_seconds": first_invocation_seconds,
            "wall_seconds_per_invocation": wall_median,
            "wall_minimum_seconds_per_invocation": min(
                wall_observations
            ),
            "wall_maximum_seconds_per_invocation": max(
                wall_observations
            ),
            "device_seconds_per_invocation": device_median,
            "device_minimum_seconds_per_invocation": min(
                device_observations
            ),
            "device_maximum_seconds_per_invocation": max(
                device_observations
            ),
            "resident_bytes_before_measurement": resident_bytes,
            "peak_bytes_during_measurement": (
                torch.cuda.max_memory_allocated(device)
            ),
        },
        output=output,
    )


def _cpu_geometry(geometry: CoefficientGeometry) -> CoefficientGeometry:
    return CoefficientGeometry(
        document_offsets=geometry.document_offsets.cpu(),
        document_block_counts=geometry.document_block_counts,
        layouts=geometry.layouts,
        layout_coordinates=geometry.layout_coordinates.cpu(),
    )


def _jpeg_exchange(
    coefficients: CoefficientBatch,
    config: dict[str, object],
) -> dict[str, object]:
    cpu_coefficients = CoefficientBatch(
        bricks=coefficients.bricks.float().cpu(),
        geometry=_cpu_geometry(coefficients.geometry),
        source_parameters=(None,) * coefficients.document_count,
    )
    qualities = tuple(int(value) for value in config["qualities"])
    subsampling = int(config["subsampling"])
    optimize = bool(config["optimize"])
    totals = {quality: 0 for quality in qualities}
    per_document = []
    for document_index in range(cpu_coefficients.document_count):
        document = cpu_coefficients.document(document_index)
        sizes = {}
        for quality in qualities:
            size = len(
                encode_jpeg(
                    document.bricks,
                    document.layout,
                    quality=quality,
                    subsampling=subsampling,
                    optimize=optimize,
                )
            )
            totals[quality] += size
            sizes[str(quality)] = size
        per_document.append(sizes)
    return {
        "encoder": "Pillow JPEG",
        "subsampling": subsampling,
        "optimize": optimize,
        "total_bytes": {
            str(quality): totals[quality] for quality in qualities
        },
        "mean_bytes_per_image": {
            str(quality): totals[quality] / coefficients.document_count
            for quality in qualities
        },
        "per_document_bytes": per_document,
    }


def _model_batch(
    coefficients: CoefficientBatch,
    dtype: torch.dtype,
) -> CoefficientBatch:
    return CoefficientBatch(
        bricks=coefficients.bricks.to(dtype=dtype),
        geometry=coefficients.geometry,
        source_parameters=coefficients.source_parameters,
    )


def _digest(values: torch.Tensor) -> str:
    payload = (
        values.detach()
        .contiguous()
        .view(torch.uint8)
        .cpu()
        .numpy()
        .tobytes()
    )
    return hashlib.sha256(payload).hexdigest()


def _dynamo_counters() -> dict[str, dict[str, int]]:
    return {
        str(group): {
            str(name): int(value)
            for name, value in counters.items()
        }
        for group, counters in torch._dynamo.utils.counters.items()
    }


def _rate_report(
    measurement: dict[str, object],
    *,
    documents: int,
    coefficient_blocks: int,
    tokens: int,
    jpeg_exchange: dict[str, object],
    token_payload_bytes: int,
) -> dict[str, object]:
    result = dict(measurement)
    wall_seconds = float(result["wall_seconds_per_invocation"])
    device_seconds = float(result["device_seconds_per_invocation"])
    result["wall_rate"] = {
        "images_per_second": documents / wall_seconds,
        "coefficient_blocks_per_second": (
            coefficient_blocks / wall_seconds
        ),
        "tokens_per_second": tokens / wall_seconds,
        "token_payload_bytes_per_second": (
            token_payload_bytes / wall_seconds
        ),
        "jpeg_equivalent_bytes_per_second": {
            quality: float(total) / wall_seconds
            for quality, total in jpeg_exchange["total_bytes"].items()
        },
    }
    result["device_rate"] = {
        "images_per_second": documents / device_seconds,
        "coefficient_blocks_per_second": (
            coefficient_blocks / device_seconds
        ),
        "tokens_per_second": tokens / device_seconds,
        "token_payload_bytes_per_second": (
            token_payload_bytes / device_seconds
        ),
        "jpeg_equivalent_bytes_per_second": {
            quality: float(total) / device_seconds
            for quality, total in jpeg_exchange["total_bytes"].items()
        },
    }
    return result


def benchmark(
    benchmark_path: Path,
    *,
    data_path: Path | None,
    device_name: str,
    documents: int,
    sample_key_offset: int,
    output_override: Path | None,
) -> Path:
    benchmark_config = json.loads(benchmark_path.read_text())
    codec_path = ROOT / str(benchmark_config["codec_configuration"])
    codec_config = json.loads(codec_path.read_text())
    data_config = (
        codec_config["data"]
        if data_path is None
        else json.loads(data_path.read_text())
    )
    data_profile = (
        "codec-default"
        if data_path is None
        else data_path.stem
    )
    model_config = codec_config["model"]
    encoder_ffn = model_config["encoder_backbone"]["ffn"]
    decoder_ffn = model_config["decoder_backbone"]["ffn"]
    encoder_expert_profile = (
        f"{encoder_ffn['portable_expert_kernel']}-"
        f"{encoder_ffn['portable_expert_precision']}"
    )
    decoder_expert_profile = (
        f"{decoder_ffn['portable_expert_kernel']}-"
        f"{decoder_ffn['portable_expert_precision']}"
    )
    expert_profile = (
        encoder_expert_profile
        if encoder_expert_profile == decoder_expert_profile
        else f"enc-{encoder_expert_profile}_dec-{decoder_expert_profile}"
    )
    measurement_config = benchmark_config["measurement"]
    compiler_config = benchmark_config["compiler"]
    compiler_profile = str(compiler_config["profile"])
    compiler_options = {
        str(name): value
        for name, value in compiler_config["options"].items()
    }
    runtime_config = benchmark_config["runtime"]
    sampling_config = benchmark_config["sampling"]

    device = torch.device(device_name)
    dtype = DTYPES[str(model_config["dtype"])]
    torch.backends.cuda.matmul.allow_tf32 = bool(
        runtime_config["allow_tf32"]
    )
    torch.set_float32_matmul_precision(
        str(runtime_config["float32_matmul_precision"])
    )
    torch.manual_seed(int(model_config["seed"]))

    source = open_source(
        str(data_config["source"]),
        config=data_config["config"],
        device=device,
    )
    sample_key_start = (
        int(sampling_config["sample_key_start"]) + sample_key_offset
    )
    sample_keys = tuple(
        range(sample_key_start, sample_key_start + documents)
    )
    references = prepare_batch(source, sample_keys)
    jpeg_exchange = _jpeg_exchange(
        references,
        benchmark_config["jpeg_exchange"],
    )
    coefficients = _model_batch(references, dtype)
    codec = Codec(
        mpsae_config_from_mapping(
            model_config,
            coefficients.layouts[0].brick_width,
        ),
        device=device,
        dtype=dtype,
    ).eval()
    encoder_stream = pack_encoder_morton_prefixes(
        coefficients,
        codec.config.encoder_context_maximum_blocks,
        codec.config.encoder_context_fraction,
    )
    token_counts = encoder_stream.explored_block_counts
    schedule = prefix_token_schedule(encoder_stream, token_counts)
    output_geometry = codec.coefficient_stream_geometry(
        coefficients.geometry
    )
    decoder_sparse_pair_count = token_coefficient_pair_count(
        output_geometry,
        token_counts,
    )
    frozen_vq_factors = codec.prepare_frozen_serving_factors()

    def encode_program(
        coefficient_documents: EncoderCoefficientStream,
        orthogonal_basis: torch.Tensor,
        factor_levels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return codec.encode_stream_ids_with_frozen_factors(
            coefficient_documents,
            schedule,
            (orthogonal_basis, factor_levels),
        )

    compiled_encode = torch.compile(
        encode_program,
        backend=str(compiler_config["backend"]),
        options=compiler_options,
        fullgraph=bool(compiler_config["fullgraph"]),
        dynamic=bool(compiler_config["dynamic"]),
    )
    encode_measurement = _measure_compiled(
        lambda: compiled_encode(encoder_stream, *frozen_vq_factors),
        warmup_iterations=int(
            measurement_config["warmup_iterations"]
        ),
        timed_iterations=int(
            measurement_config["timed_iterations"]
        ),
        samples=int(measurement_config["samples"]),
        mark_steps=bool(
            compiler_config["cuda_graph_step_markers"]
        ),
        device=device,
    )
    captured_token_ids, captured_token_offsets = encode_measurement.output
    token_ids = captured_token_ids.clone()
    token_offsets = captured_token_offsets.clone()
    validated_token_ids = codec.validate_token_ids(token_ids)
    header_token_ids = codec.frame_header_tokens(
        torch.tensor(
            token_counts,
            dtype=torch.int64,
            device=device,
        ),
        coefficients.geometry,
    )

    def decode_program(
        ids: torch.Tensor,
        offsets: torch.Tensor,
        orthogonal_basis: torch.Tensor,
        factor_levels: torch.Tensor,
    ) -> torch.Tensor:
        return codec.decode_coefficients_from_validated_ids_with_frozen_factors(
            ids,
            offsets,
            header_token_ids,
            output_geometry,
            (orthogonal_basis, factor_levels),
            sparse_pair_count=decoder_sparse_pair_count,
        )

    compiled_decode = torch.compile(
        decode_program,
        backend=str(compiler_config["backend"]),
        options=compiler_options,
        fullgraph=bool(compiler_config["fullgraph"]),
        dynamic=bool(compiler_config["dynamic"]),
    )
    decode_measurement = _measure_compiled(
        lambda: compiled_decode(
            validated_token_ids,
            token_offsets,
            *frozen_vq_factors,
        ),
        warmup_iterations=int(
            measurement_config["warmup_iterations"]
        ),
        timed_iterations=int(
            measurement_config["timed_iterations"]
        ),
        samples=int(measurement_config["samples"]),
        mark_steps=bool(
            compiler_config["cuda_graph_step_markers"]
        ),
        device=device,
    )
    reconstructed_bricks = decode_measurement.output

    declared_coefficient_blocks = coefficients.bricks.shape[0]
    explored_coefficient_blocks = encoder_stream.bricks.shape[0]
    token_count = token_ids.numel()
    fixed_bits_per_token = math.ceil(codec.intercode.bits_per_token)
    token_payload_bytes = sum(
        (count * fixed_bits_per_token + 7) // 8
        for count in token_counts
    )
    result = {
        "name": benchmark_config["name"],
        "host": platform.node(),
        "git_commit": subprocess.check_output(
            ("git", "rev-parse", "HEAD"),
            cwd=ROOT,
            text=True,
        ).strip(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "compute_capability": list(
            torch.cuda.get_device_capability(device)
        ),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "compiler": {
            "profile": compiler_profile,
            "backend": compiler_config["backend"],
            "fullgraph": compiler_config["fullgraph"],
            "dynamic": compiler_config["dynamic"],
            "options": compiler_options,
            "cuda_graph_step_markers": compiler_config[
                "cuda_graph_step_markers"
            ],
        },
        "codec_configuration": str(codec_path),
        "data_configuration": (
            str(codec_path)
            if data_path is None
            else str(data_path)
        ),
        "data_profile": data_profile,
        "benchmark_configuration": str(benchmark_path),
        "model_seed": model_config["seed"],
        "dtype": str(dtype),
        "expert_arithmetic": {
            "encoder": {
                "kernel": encoder_ffn["portable_expert_kernel"],
                "precision": encoder_ffn["portable_expert_precision"],
            },
            "decoder": {
                "kernel": decoder_ffn["portable_expert_kernel"],
                "precision": decoder_ffn["portable_expert_precision"],
            },
        },
        "parameters": sum(
            parameter.numel() for parameter in codec.parameters()
        ),
        "documents": documents,
        "sample_key_start": sample_key_start,
        "layouts": [
            {
                "height": layout.height,
                "width": layout.width,
                "declared_coefficient_blocks": layout.brick_count,
                "explored_coefficient_blocks": (
                    encoder_stream.explored_block_counts[index]
                ),
            }
            for index, layout in enumerate(coefficients.layouts)
        ],
        "declared_coefficient_blocks": declared_coefficient_blocks,
        "explored_coefficient_blocks": explored_coefficient_blocks,
        "encoder_context_maximum_blocks": (
            codec.config.encoder_context_maximum_blocks
        ),
        "explored_fraction": (
            explored_coefficient_blocks / declared_coefficient_blocks
        ),
        "tokens": token_count,
        "tokens_per_document": list(token_counts),
        "vocabulary_size": codec.intercode.vocabulary_size,
        "information_bits_per_token": codec.intercode.bits_per_token,
        "fixed_width_bits_per_token": fixed_bits_per_token,
        "fixed_width_token_payload_bytes": token_payload_bytes,
        "jpeg_exchange": jpeg_exchange,
        "timed_boundaries": {
            "coefficient_input_residency": "device resident",
            "encode": (
                "packed absolute Morton prefixes to categorical IDs"
            ),
            "bitstream_materialization": (
                "one owned token-ID and framing copy between timed regions"
            ),
            "token_id_validation": "once before the timed decoder region",
            "decode": (
                "prevalidated categorical IDs plus public geometry to "
                "packed coefficient documents"
            ),
            "jpeg_measurement": "offline terminal export only",
        },
        "strict_decoder_inputs": [
            "categorical_token_ids",
            "packed_token_offsets",
            "public_coefficient_geometry",
            "framing_derived_sparse_pair_count",
        ],
        "encode": _rate_report(
            encode_measurement.report,
            documents=documents,
            coefficient_blocks=explored_coefficient_blocks,
            tokens=token_count,
            jpeg_exchange=jpeg_exchange,
            token_payload_bytes=token_payload_bytes,
        ),
        "decode": _rate_report(
            decode_measurement.report,
            documents=documents,
            coefficient_blocks=declared_coefficient_blocks,
            tokens=token_count,
            jpeg_exchange=jpeg_exchange,
            token_payload_bytes=token_payload_bytes,
        ),
        "token_id_sha256": _digest(token_ids),
        "reconstructed_coefficient_sha256": _digest(
            reconstructed_bricks
        ),
        "dynamo_counters": _dynamo_counters(),
    }
    output = (
        output_override
        if output_override is not None
        else (
            ROOT
            / str(benchmark_config["output_directory"])
            / (
                f"{platform.node()}_{device.index}_"
                f"{compiler_profile}_{data_profile}_"
                f"{expert_profile}_"
                f"prefix{codec.config.encoder_context_maximum_blocks}_"
                f"{documents}.json"
            )
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return output


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/mpsae_sm120_bandwidth.json",
    )
    parser.add_argument("--data-configuration", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--documents", type=int, required=True)
    parser.add_argument("--sample-key-offset", type=int, default=0)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    print(
        benchmark(
            arguments.config,
            data_path=arguments.data_configuration,
            device_name=arguments.device,
            documents=arguments.documents,
            sample_key_offset=arguments.sample_key_offset,
            output_override=arguments.output,
        )
    )


if __name__ == "__main__":
    main()
