"""Measure the complete sparse multi-LOD encoder at fixed sparse geometry."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.compiled_execution import compile_codec_model  # noqa: E402
from codec.epsilon_ztc_frontier import sample_sparse_frontier  # noqa: E402
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    build_codec,
    load_configuration,
)
from src.data import (  # noqa: E402
    ScaleSupportCurriculum,
    SparseFrontierSamplingConfig,
    open_sparse_multilod_autoencoding_data_module,
    pack_sparse_coefficient_documents,
)


def _measure(
    configuration_path: Path,
    *,
    documents: int,
    warmup_iterations: int,
    measurement_iterations: int,
    cuda_graph: bool,
    dnn_only: bool,
    profile: bool,
    validate_backward: bool,
    route_estimator_probability: float | None,
) -> dict[str, object]:
    configuration = load_configuration(configuration_path)
    model_values = configuration["model"]
    training = configuration["training"]
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = DTYPES[str(model_values["dtype"])]
    model = build_codec(
        model_values,
        (48, 144),
        device=device,
        dtype=dtype,
    ).eval()
    source = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=torch.device("cpu"),
    )
    active_scale_count = ScaleSupportCurriculum.from_configuration(
        training["resolution_curriculum"]
    ).active_scale_count
    frontier_values = training["frontier_sampling"]
    sampling = SparseFrontierSamplingConfig(
        maximum_scale_count=active_scale_count,
        sampling_temperature=float(frontier_values["sampling_temperature"]),
        category_count=int(frontier_values["category_count"]),
    )
    key_start = int(training["sample_key_start"])
    preparation_started = time.perf_counter()
    keys = tuple(key_start + index for index in range(documents))
    temporary_before = tuple(Path("/tmp").glob(
        "attn_demo_sparse_coefficients_*"
    ))
    source_documents = source.documents(
        keys,
        maximum_scale_count=active_scale_count,
    )
    source_preparation_seconds = time.perf_counter() - preparation_started
    packing_started = time.perf_counter()
    host_batch = pack_sparse_coefficient_documents(
        source_documents,
        pin_memory=True,
    )
    publication_packing_seconds = time.perf_counter() - packing_started
    published_tensors = []
    for packed_scale in host_batch.scales:
        published_tensors.extend((
            packed_scale.values,
            packed_scale.document_ids,
            packed_scale.ordinals,
            packed_scale.valid_counts,
            packed_scale.significant,
            packed_scale.successor_masks,
            packed_scale.document_offsets_tensor,
            packed_scale.document_capacities_tensor,
        ))
    published_tensors.extend(tuple(host_batch.metadata))
    dlpack_borrow_identity = tuple(
        torch.from_dlpack(tensor).data_ptr() == tensor.data_ptr()
        for tensor in published_tensors
    )
    temporary_after = tuple(Path("/tmp").glob(
        "attn_demo_sparse_coefficients_*"
    ))
    resident_started = time.perf_counter()
    resident = host_batch.resident_batch(device)
    torch.cuda.synchronize(device)
    resident_transfer_seconds = time.perf_counter() - resident_started
    frontier_started = time.perf_counter()
    sampled_frontier = sample_sparse_frontier(
        resident,
        model,
        sampling,
        estimator_perplexity=float(sampling.category_count),
    )
    sampled = source.prepare_sampled_batch(sampled_frontier)
    torch.cuda.synchronize(device)
    frontier_preparation_seconds = time.perf_counter() - frontier_started
    preparation_seconds = time.perf_counter() - preparation_started
    coefficient_rows = sampled.coefficient_tokens.row_count
    execution_layout = model.prepare_encoder_execution_layout(sampled)
    compile_started = time.perf_counter()
    compile_codec_model(model, configuration)

    def encode():
        if dnn_only:
            return model.encode_dnn_with_auxiliary(sampled, execution_layout)
        return model.encode_with_auxiliary(
            sampled,
            execution_layout,
            route_estimator_probability=route_estimator_probability,
        )

    if validate_backward:
        backward_encoded = encode()
        backward_latents = (
            backward_encoded.encoded.content_latents
            if dnn_only
            else backward_encoded.encoding.content_latents
        )
        (
            backward_latents.float()
            .square()
            .mean()
            .backward()
        )
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)

    # Packed-weight integrity checks read tensor version counters, which remain
    # available under no_grad but are intentionally absent from inference-mode
    # tensors.
    with torch.no_grad():
        encoded = encode()
        torch.cuda.synchronize(device)
        compilation_and_first_call_seconds = time.perf_counter() - compile_started
        graph = None
        if cuda_graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                encoded = encode()
        for _ in range(warmup_iterations):
            if graph is None:
                encoded = encode()
            else:
                graph.replay()
        torch.cuda.synchronize(device)
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record()
        for _ in range(measurement_iterations):
            if graph is None:
                encoded = encode()
            else:
                graph.replay()
        finished.record()
        finished.synchronize()
        if profile:
            with torch.profiler.profile(
                activities=(
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ),
                record_shapes=False,
                profile_memory=False,
            ) as profiler:
                for _ in range(10):
                    if graph is None:
                        encoded = encode()
                    else:
                        graph.replay()
                torch.cuda.synchronize(device)
            print(profiler.key_averages().table(
                sort_by="self_cuda_time_total",
                row_limit=80,
            ))
    milliseconds = started.elapsed_time(finished) / measurement_iterations
    seconds = milliseconds / 1000.0
    if dnn_only:
        metadata_tokens = encoded.metadata.token_ids.numel()
        route_tokens = encoded.b_program.token_ids.numel()
        route_capacity_rows = None
        route_active_rows = None
    else:
        metadata_tokens = encoded.encoding.metadata_token_ids.numel()
        route_tokens = encoded.encoding.tree_route_code.token_ids.numel()
        route = encoded.on_policy_targets.route
        route_capacity_rows = sum(
            values.shape[0]
            for values in route.scale_successor_masks
        )
        route_active_rows = route_capacity_rows
    return {
        "format": (
            (
                "sit_sparse_encoder_dnn_graph_v1"
                if cuda_graph
                else "sit_sparse_encoder_dnn_eager_v1"
            )
            if dnn_only
            else (
                "sit_sparse_encoder_fixed_geometry_graph_v1"
                if cuda_graph
                else "sit_sparse_encoder_fixed_geometry_eager_v1"
            )
        ),
        "configuration": str(configuration_path),
        "commit": subprocess.check_output(
            ("git", "rev-parse", "HEAD"), cwd=ROOT, text=True
        ).strip(),
        "device": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "torch": torch.__version__,
        "documents": documents,
        "active_scale_count": active_scale_count,
        "live_coefficient_rows": coefficient_rows,
        "metadata_tokens": metadata_tokens,
        "route_tokens": route_tokens,
        "route_capacity_rows": route_capacity_rows,
        "route_active_rows": route_active_rows,
        "data_preparation_seconds": preparation_seconds,
        "source_preparation_seconds": source_preparation_seconds,
        "publication_packing_seconds": publication_packing_seconds,
        "resident_transfer_seconds": resident_transfer_seconds,
        "frontier_preparation_seconds": frontier_preparation_seconds,
        "collector_to_publication_cpu_writes": sum(
            5 for _scale in host_batch.scales
        ),
        "dlpack_borrow_storage_identity_fields": sum(
            dlpack_borrow_identity
        ),
        "dlpack_borrow_storage_identity_total": len(
            dlpack_borrow_identity
        ),
        "temporary_sparse_store_delta": len(
            set(temporary_after) - set(temporary_before)
        ),
        "compilation_and_first_call_seconds": compilation_and_first_call_seconds,
        "steady_state_encoder_milliseconds": milliseconds,
        "steady_state_documents_per_second": documents / seconds,
        "steady_state_coefficient_rows_per_second": coefficient_rows / seconds,
        "encoder_parameter_count": sum(
            parameter.numel() for parameter in model.encoder.parameters()
        ),
        "backward_validated": validate_backward,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--documents", type=int, required=True)
    parser.add_argument("--warmup-iterations", type=int, default=20)
    parser.add_argument("--measurement-iterations", type=int, default=100)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--dnn-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--validate-backward", action="store_true")
    parser.add_argument("--route-estimator-probability", type=float)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = _measure(
        arguments.config.expanduser().resolve(),
        documents=arguments.documents,
        warmup_iterations=arguments.warmup_iterations,
        measurement_iterations=arguments.measurement_iterations,
        cuda_graph=arguments.cuda_graph,
        dnn_only=arguments.dnn_only,
        profile=arguments.profile,
        validate_backward=arguments.validate_backward,
        route_estimator_probability=arguments.route_estimator_probability,
    )
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        output = arguments.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
