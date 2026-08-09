"""Measure complete sparse multi-LOD autoencoder training updates."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import cast


os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True",
)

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
from de_fault_transformer.optimizer import FP32MasterAdamW  # noqa: E402
from de_fault_transformer.train import (  # noqa: E402
    OverlappedGradientAccumulator,
)
from src.data import (  # noqa: E402
    ScaleSupportCurriculum,
    SparseFrontierSamplingConfig,
    estimator_probability_from_perplexity,
    open_sparse_multilod_autoencoding_data_module,
)
from src.dnn.modules import (  # noqa: E402
    SparseMultiLODContinuousSpectralImageTokenizer,
)
from src.losses import (  # noqa: E402
    sparse_frontier_losses,
    sparse_multilod_losses,
)


def _sample_keys(
    configuration: dict[str, object],
    *,
    images_seen: int,
) -> tuple[int, ...]:
    training = configuration["training"]
    physical = int(training["physical_microbatch"])
    first = int(training["sample_key_start"]) + images_seen
    return tuple(first + lane for lane in range(physical))


def _sampling_configuration(
    configuration: dict[str, object],
    active_scale_count: int,
) -> SparseFrontierSamplingConfig:
    values = configuration["training"]["frontier_sampling"]
    return SparseFrontierSamplingConfig(
        maximum_scale_count=active_scale_count,
        sampling_temperature=float(values["sampling_temperature"]),
        category_count=int(values["category_count"]),
    )


def _run_training_update(
    *,
    configuration: dict[str, object],
    data_module,
    model: SparseMultiLODContinuousSpectralImageTokenizer,
    synchronizer: OverlappedGradientAccumulator,
    optimizer: FP32MasterAdamW,
    device: torch.device,
    images_seen: int,
    active_scale_count: int,
    frontier_perplexity_by_scale: tuple[float, ...],
    public_route_perplexity: float,
) -> dict[str, object]:
    training = configuration["training"]
    keys = _sample_keys(configuration, images_seen=images_seen)
    host_batch = data_module.host_batch(
        keys,
        maximum_scale_count=active_scale_count,
        pin_memory=True,
    )
    resident_batch = host_batch.resident_batch(
        device,
        non_blocking=True,
    )
    sampled = sample_sparse_frontier(
        resident_batch,
        model,
        _sampling_configuration(configuration, active_scale_count),
        estimator_perplexity=frontier_perplexity_by_scale,
    )
    frontier = sparse_frontier_losses(sampled.trace)
    prepared = data_module.prepare_sampled_batch(sampled)
    encoder_execution_layout = model.prepare_encoder_execution_layout(
        prepared
    )

    synchronizer.zero()
    synchronizer.begin_microbatch(final=False)
    (float(training["frontier_loss_weight"]) * frontier.nll).backward()
    synchronizer.accumulate()

    route_sampling = training["route_sampling"]
    route_category_count = int(route_sampling["category_count"])
    encoded = model.encode_with_auxiliary(
        prepared,
        encoder_execution_layout,
        route_estimator_probability=estimator_probability_from_perplexity(
            public_route_perplexity,
            category_count=route_category_count,
        ),
        route_sampling_temperature=float(
            route_sampling["sampling_temperature"]
        ),
    )
    decoded = model.decode_on_policy(
        encoded.encoding,
        encoded.on_policy_targets,
    )
    reconstruction = sparse_multilod_losses(
        encoded,
        decoded,
        prepared,
        configuration=configuration["loss"],
        route_weight=float(training["route_loss_weight"]),
        metadata_rvq_weight=model.config.metadata_rvq_fit_loss_weight,
    )
    synchronizer.begin_microbatch(final=True)
    reconstruction.total.backward()
    synchronizer.accumulate()
    synchronizer.finish()
    gradient_norm, finite = synchronizer.norm_and_finiteness()
    finite_value = finite.to(torch.int32)
    optimizer.step(found_inf=1 - finite_value)
    synchronizer.zero()

    return {
        "total_loss": (
            reconstruction.total.detach()
            + float(training["frontier_loss_weight"])
            * frontier.nll.detach()
        ),
        "frontier_nll": frontier.nll.detach(),
        "reconstruction_loss": reconstruction.total.detach(),
        "gradient_norm": gradient_norm.detach(),
        "coefficient_rows": sampled.execution_coefficients.row_count,
        "metadata_tokens": encoded.encoding.metadata_token_ids.numel(),
        "route_tokens": encoded.encoding.tree_route_code.token_ids.numel(),
    }


def benchmark(
    configuration_path: Path,
    *,
    warmup_updates: int,
    measurement_updates: int,
) -> dict[str, object]:
    configuration = load_configuration(configuration_path)
    runtime = configuration["runtime"]
    distributed = configuration["distributed"]
    local_rank = int(
        os.environ.get("LOCAL_RANK", distributed["single_process_local_rank"])
    )
    device = torch.device(str(distributed["device_type"]), local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(
        int(runtime["intraop_threads_by_local_rank"][local_rank])
    )
    torch.manual_seed(int(runtime["torch_seed"]))
    torch.cuda.manual_seed(int(runtime["cuda_seed"]))
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.set_float32_matmul_precision(
        str(runtime["float32_matmul_precision"])
    )

    model_values = configuration["model"]
    dtype = DTYPES[str(model_values["dtype"])]
    model = cast(
        SparseMultiLODContinuousSpectralImageTokenizer,
        build_codec(
            model_values,
            (48, 144),
            device=device,
            dtype=dtype,
        ),
    ).to(device).train()
    data_module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=torch.device(str(runtime["data_preparation_device"])),
    )
    training = configuration["training"]
    curriculum = ScaleSupportCurriculum.from_configuration(
        training["resolution_curriculum"]
    )
    physical = int(training["physical_microbatch"])
    initial_keys = _sample_keys(configuration, images_seen=0)
    corpus = data_module.prepare_corpus_initialization(
        initial_keys,
        maximum_scale_count=curriculum.active_scale_count,
        device=device,
    )
    epsilon_statistics = torch.stack((
        corpus.log_relative_epsilon.float().sum(),
        corpus.log_relative_epsilon.new_tensor(
            corpus.log_relative_epsilon.numel(),
            dtype=torch.float32,
        ),
    ))
    model.initialize_frontier_estimator_from_mask_counts_(
        corpus.successor_mask_counts,
        epsilon_statistics[0] / epsilon_statistics[1].clamp_min(1.0),
    )
    if model.config.metadata_rvq_data_supported_initialization:
        model.initialize_metadata_rvq_from_rows_(
            corpus.metadata_rvq_rows.values
        )
    del corpus, epsilon_statistics

    reduction = distributed["gradient_reduction"]
    synchronizer = OverlappedGradientAccumulator(
        model.parameters(),
        world_size=1,
        reduction_dtype=DTYPES[str(reduction["dtype"])],
        overlap_final_backward={
            "blocking_allreduce": False,
            "final_backward_bucket_allreduce": True,
        }[str(reduction["mode"])],
        bucket_bytes=int(reduction["bucket_megabytes"]) * 1024 * 1024,
    )
    optimizer_values = configuration["optimizer"]
    optimizer = FP32MasterAdamW(
        model,
        synchronizer.gradients(),
        lr=float(optimizer_values["learning_rate"]),
        betas=(
            float(optimizer_values["beta1"]),
            float(optimizer_values["beta2"]),
        ),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    compile_codec_model(model, configuration)

    frontier_category_count = int(
        training["frontier_sampling"]["category_count"]
    )
    frontier_perplexity_by_scale = (
        (float(frontier_category_count),) * curriculum.active_scale_count
    )
    public_route_perplexity = float(
        training["route_sampling"]["category_count"]
    )
    images_seen = 0
    last = None
    for _ in range(warmup_updates):
        last = _run_training_update(
            configuration=configuration,
            data_module=data_module,
            model=model,
            synchronizer=synchronizer,
            optimizer=optimizer,
            device=device,
            images_seen=images_seen,
            active_scale_count=curriculum.active_scale_count,
            frontier_perplexity_by_scale=frontier_perplexity_by_scale,
            public_route_perplexity=public_route_perplexity,
        )
        images_seen += physical

    torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(measurement_updates):
        last = _run_training_update(
            configuration=configuration,
            data_module=data_module,
            model=model,
            synchronizer=synchronizer,
            optimizer=optimizer,
            device=device,
            images_seen=images_seen,
            active_scale_count=curriculum.active_scale_count,
            frontier_perplexity_by_scale=frontier_perplexity_by_scale,
            public_route_perplexity=public_route_perplexity,
        )
        images_seen += physical
    torch.cuda.synchronize(device)
    measurement_seconds = time.perf_counter() - started
    final_scalars = {
        name: float(value)
        for name, value in last.items()
        if isinstance(value, torch.Tensor)
    }
    final_counts = {
        name: int(value)
        for name, value in last.items()
        if isinstance(value, int)
    }
    measured_images = measurement_updates * physical
    return {
        "format": "sit_sparse_autoencoder_training_throughput_v1",
        "configuration": str(configuration_path),
        "commit": subprocess.check_output(
            ("git", "rev-parse", "HEAD"), cwd=ROOT, text=True
        ).strip(),
        "device": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "torch": torch.__version__,
        "active_scale_count": curriculum.active_scale_count,
        "physical_microbatch": physical,
        "warmup_updates": warmup_updates,
        "measurement_updates": measurement_updates,
        "measurement_seconds": measurement_seconds,
        "updates_per_second": measurement_updates / measurement_seconds,
        "images_per_second": measured_images / measurement_seconds,
        "final": {**final_scalars, **final_counts},
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--warmup-updates", type=int, default=5)
    parser.add_argument("--measurement-updates", type=int, default=20)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = benchmark(
        arguments.configuration.expanduser().resolve(),
        warmup_updates=arguments.warmup_updates,
        measurement_updates=arguments.measurement_updates,
    )
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        output = arguments.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
