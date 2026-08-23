"""Fit a continuous RVQ epsilon/ZTC field on a reference SIT encoder."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch import nn
from de_fault_transformer.model_execution import bind_model_execution_
from de_fault_transformer.optimizer import FP32MasterAdamW
from de_fault_transformer.train import OverlappedGradientAccumulator
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_configuration import (  # noqa: E402
    continuous_sit_config_from_mapping,
    epsilon_ztc_field_config_from_mapping,
)
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    bind_model_accelerator_backends,
    bind_projection_accelerator_backend,
    load_configuration,
)
from codec.sit_configuration_io import merge_configuration  # noqa: E402
from codec.sit_reference_oracle import (  # noqa: E402
    CHECKPOINT_FORMAT as REFERENCE_CHECKPOINT_FORMAT,
)
from src.data import (  # noqa: E402
    open_spectral_autoencoding_data_module,
    prepare_epsilon_ztc_field_targets,
)
from src.dnn.modules import (  # noqa: E402
    ContinuousSITEncoder,
    EpsilonZTCFieldEstimator,
    PackedEpsilonZTCSequence,
)
from src.losses import (  # noqa: E402
    epsilon_ztc_field_losses,
    epsilon_ztc_log_epsilon_schedule,
)


PROBE_CHECKPOINT_FORMAT = "sit_continuous_epsilon_ztc_field_probe_v3_channel_lanes"


class _EpsilonZTCProbeModel(nn.Module):
    """One ordinary parameter owner with named encoder, A, and B modules."""

    def __init__(
        self,
        encoder: ContinuousSITEncoder,
        a_estimator: EpsilonZTCFieldEstimator,
        b_estimator: EpsilonZTCFieldEstimator,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.a_estimator = a_estimator
        self.b_estimator = b_estimator
        bind_model_execution_(self)


def _targets(context: dict[str, object], normalization_epsilon: float):
    scale_values = context["target_scale_values"]
    scale_valid_counts = context["scale_valid_counts"]
    return prepare_epsilon_ztc_field_targets(
        context["target"],
        scale_values=scale_values,
        scale_validity=tuple(
            torch.arange(values.shape[-1], device=values.device)[None, :]
            < counts[:, None]
            for values, counts in zip(scale_values, scale_valid_counts)
        ),
        scale_document_offsets=context["scale_document_offsets"],
        scale_sequence_indices=context["scale_sequence_indices"],
        cells_per_patch=context["cells_per_patch"],
        content_document_offsets=context["content_document_offsets"],
        positions=context["content_positions"],
        normalization_epsilon=normalization_epsilon,
    )


def _field_losses(
    a_estimator: EpsilonZTCFieldEstimator,
    b_estimator: EpsilonZTCFieldEstimator,
    encoded,
    targets,
    field_values,
    device,
    generator,
    rvq_rng_state,
):
    states = encoded.auxiliary_states
    sequence = PackedEpsilonZTCSequence(
        states=states.embedding_states,
        document_offsets=states.document_offsets,
        positions=states.positions,
        query_indices=states.content_indices,
        packed_logical_row_count=states.document_offsets[-1].to(torch.int32),
        field_document_offsets=targets.document_offsets,
        field_positions=(targets.rate_ids, targets.positions),
        field_logical_row_count=targets.document_offsets[-1].to(torch.int32),
        contextualizer_block_mask=a_estimator.build_block_mask(
            states.document_offsets,
            states.positions,
        ),
    )
    a_estimate = a_estimator(sequence, rvq_rng_state)
    b_estimate = b_estimator(
        sequence._replace(states=states.final_states),
        rvq_rng_state,
    )
    anchors = tuple(float(value) for value in field_values["anchor_epsilons"])
    log_epsilon = epsilon_ztc_log_epsilon_schedule(
        anchors,
        continuous_samples=int(field_values["continuous_samples_per_step"]),
        device=device,
        generator=generator,
    )
    return epsilon_ztc_field_losses(
        a_estimate,
        b_estimate,
        targets,
        log_epsilon,
        b_target_weight=float(field_values["b_target_weight"]),
        a_distillation_weight=float(
            field_values["a_distillation_weight"]
        ),
        rvq_fit_weight=float(field_values["rvq_fit_weight"]),
    )


def _record(
    losses,
    *,
    step: int,
    images: int,
    elapsed: float,
    anchors: int,
    field_rows_per_image: float,
    rvq_stage_count: int,
    rvq_codebook_size: int,
):
    bits_per_token = math.ceil(math.log2(rvq_codebook_size))
    b_tokens = float(losses.b_rvq_active_stages_per_document.detach())
    a_tokens = float(losses.a_rvq_active_stages_per_document.detach())
    mean_tokens = 0.5 * (a_tokens + b_tokens)
    nominal_bits = mean_tokens * bits_per_token
    dense_bits = field_rows_per_image * 8 * 16
    return {
        "step": step,
        "images": images,
        "training_seconds": elapsed,
        "images_per_second": images / max(elapsed, 1.0e-9),
        "total_loss": float(losses.total.detach()),
        "b_target_nll": float(losses.b_target_nll.detach()),
        "a_distillation_nll": float(
            losses.a_distillation_nll.detach()
        ),
        "a_target_nll": float(losses.a_target_nll.detach()),
        "b_accuracy": float(losses.b_accuracy.detach()),
        "a_accuracy": float(losses.a_accuracy.detach()),
        "b_unquantized_accuracy": float(
            losses.b_unquantized_accuracy.detach()
        ),
        "a_unquantized_accuracy": float(
            losses.a_unquantized_accuracy.detach()
        ),
        "b_location_mae_log_epsilon": float(
            losses.b_location_mae.detach()
        ),
        "a_b_location_mae_log_epsilon": float(
            losses.a_b_location_mae.detach()
        ),
        "rvq_fit_loss": float(losses.rvq_fit_loss.detach()),
        "b_rvq_entropy_bits_per_image": float(
            losses.b_rvq_entropy_bits_per_document.detach()
        ),
        "a_rvq_entropy_bits_per_image": float(
            losses.a_rvq_entropy_bits_per_document.detach()
        ),
        "rvq_capacity_tokens_per_image": rvq_stage_count,
        "rvq_tokens_per_image": mean_tokens,
        "a_rvq_tokens_per_image": a_tokens,
        "b_rvq_tokens_per_image": b_tokens,
        "rvq_nominal_bits_per_image": nominal_bits,
        "mean_field_rows_per_image": field_rows_per_image,
        "dense_fp16_field_bits_per_row": 128,
        "dense_fp16_field_bits_per_image": dense_bits,
        "nominal_field_compression_ratio": dense_bits / nominal_bits,
        "anchor_epsilons": losses.log_epsilon[:anchors].exp().tolist(),
        "b_accuracy_by_anchor_epsilon": (
            losses.b_accuracy_by_epsilon[:anchors].tolist()
        ),
        "a_accuracy_by_anchor_epsilon": (
            losses.a_accuracy_by_epsilon[:anchors].tolist()
        ),
    }


def _load_fold_configuration(
    configuration_path: Path,
    fold_index: int | None,
) -> dict[str, object]:
    configuration = load_configuration(configuration_path)
    folds = configuration.pop("folds", None)
    return (
        configuration
        if fold_index is None
        else merge_configuration(configuration, folds[fold_index])
    )


def train(
    configuration_path: Path,
    device_name: str,
    fold_index: int | None = None,
) -> Path:
    configuration = _load_fold_configuration(configuration_path, fold_index)
    runtime = configuration["runtime"]
    torch.manual_seed(int(runtime["torch_seed"]))
    torch.cuda.manual_seed_all(int(runtime["cuda_seed"]))
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.set_float32_matmul_precision(
        str(runtime["float32_matmul_precision"])
    )
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    model_values = configuration["model"]
    dtype = DTYPES[str(model_values["dtype"])]
    bind_model_accelerator_backends(model_values, device)
    bind_projection_accelerator_backend(
        configuration["epsilon_ztc_field"]["projection"],
        device,
    )
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=device,
        model_dtype=dtype,
    )
    training = configuration["training"]
    physical = int(training["physical_microbatch"])
    first_key = int(training["sample_key_start"])
    initial_tensors, initial_context = data_module.prepare(
        tuple(range(first_key, first_key + physical))
    )
    cells_per_patch = tuple(
        int(value) for value in model_values["cells_per_patch"]
    )
    patch_dimensions = (
        cells_per_patch[0],
        3 * max(cells_per_patch[1:]),
    )
    model_config = continuous_sit_config_from_mapping(
        model_values,
        patch_dimensions,
    )
    encoder = ContinuousSITEncoder(
        model_config,
        device=device,
        dtype=dtype,
    )
    initial_metadata_tokens = encoder.tokenize_metadata(initial_tensors)
    initial_metadata_layout = encoder.prepare_tokenized_metadata_layout(
        initial_tensors,
        initial_metadata_tokens,
    )
    encoder.allocate_dense_execution_workspace_(
        initial_metadata_layout.local_ordinals.shape[0],
        device,
    )
    estimator_config = epsilon_ztc_field_config_from_mapping(
        configuration["epsilon_ztc_field"]
    )
    a_estimator = EpsilonZTCFieldEstimator(
        estimator_config,
        input_dim=model_config.hidden_dim,
        device=device,
        dtype=dtype,
    )
    b_estimator = EpsilonZTCFieldEstimator(
        estimator_config,
        input_dim=model_config.hidden_dim,
        device=device,
        dtype=dtype,
    )
    if model_config.metadata_rvq_data_supported_initialization:
        encoder.initialize_metadata_rvq_from_rows_(
            initial_tensors.metadata_rvq_values
        )
    initial_targets = _targets(
        initial_context,
        float(configuration["epsilon_ztc_field"]["normalization_epsilon"]),
    )
    for estimator in (a_estimator, b_estimator):
        estimator.initialize_from_targets_(initial_targets)
    reference_path = configuration["epsilon_ztc_field"][
        "reference_checkpoint"
    ]
    if reference_path is not None:
        envelope = torch.load(
            ROOT / str(reference_path),
            map_location="cpu",
            weights_only=False,
        )
        if envelope["format"] != REFERENCE_CHECKPOINT_FORMAT:
            raise ValueError(
                "reference checkpoint predates mandatory runtime channel lanes"
            )
        encoder_state = {
            name.removeprefix("encoder."): value
            for name, value in envelope["model_state"].items()
            if name.startswith("encoder.")
        }
        encoder.load_state_dict(encoder_state, strict=True)
    encoder.train()
    a_estimator.train()
    b_estimator.train()
    probe_model = _EpsilonZTCProbeModel(
        encoder,
        a_estimator,
        b_estimator,
    )
    synchronizer = OverlappedGradientAccumulator(
        probe_model.parameters(),
        world_size=1,
        reduction_dtype=torch.float32,
        overlap_final_backward=False,
        bucket_bytes=32 * 1024 * 1024,
    )
    optimizer_values = configuration["optimizer"]
    optimizer = FP32MasterAdamW(
        probe_model,
        synchronizer.gradients(),
        parameter_groups=(
            {
                "params": encoder.parameters(),
                "lr": float(optimizer_values["encoder_learning_rate"]),
            },
            {
                "params": (
                    tuple(a_estimator.parameters())
                    + tuple(b_estimator.parameters())
                ),
                "lr": float(optimizer_values["field_learning_rate"]),
            },
        ),
        lr=float(optimizer_values["field_learning_rate"]),
        betas=(
            float(optimizer_values["beta1"]),
            float(optimizer_values["beta2"]),
        ),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    generator = torch.Generator(device=device).manual_seed(
        int(runtime["cuda_seed"]) + 1
    )
    field_values = configuration["epsilon_ztc_field"]
    rvq_rng_state = torch.zeros(2, dtype=torch.int64, device=device)
    anchors = len(field_values["anchor_epsilons"])
    output_path = ROOT / str(configuration["telemetry"]["path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("")
    checkpoint_path = ROOT / str(configuration["checkpoint"]["path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    encoded = encoder.forward_with_tokenized_metadata(
        initial_tensors,
        initial_metadata_tokens,
    )
    initial_losses = _field_losses(
        a_estimator,
        b_estimator,
        encoded,
        initial_targets,
        field_values,
        device,
        generator,
        rvq_rng_state,
    )
    initial_record = _record(
        initial_losses,
        step=0,
        images=0,
        elapsed=0.0,
        anchors=anchors,
        field_rows_per_image=float(
            initial_targets.document_offsets.diff().float().mean()
        ),
        rvq_stage_count=int(field_values["rvq_stage_count"]),
        rvq_codebook_size=int(field_values["rvq_codebook_size"]),
    )
    with output_path.open("a") as stream:
        stream.write(json.dumps(initial_record) + "\n")
    print(json.dumps(initial_record), flush=True)

    started = time.perf_counter()
    last_report = started
    maximum_seconds = float(training["maximum_training_seconds"])
    report_seconds = float(training["report_every_seconds"])
    step = 0
    images = 0
    losses = initial_losses
    while time.perf_counter() - started < maximum_seconds:
        key_start = first_key + physical * (step + 1)
        encoder_tensors, context = data_module.prepare(
            tuple(range(key_start, key_start + physical))
        )
        targets = _targets(
            context,
            float(field_values["normalization_epsilon"]),
        )
        synchronizer.zero()
        encoded = encoder.forward_with_auxiliary(encoder_tensors)
        losses = _field_losses(
            a_estimator,
            b_estimator,
            encoded,
            targets,
            field_values,
            device,
            generator,
            rvq_rng_state,
        )
        losses.total.backward()
        synchronizer.accumulate()
        synchronizer.finish()
        gradient_norm, finite = synchronizer.norm_and_finiteness()
        gradient_scale = (
            gradient_norm.new_tensor(
                float(optimizer_values["maximum_gradient_norm"])
            )
            / gradient_norm.clamp_min(1.0e-12)
        ).clamp_max(1.0)
        torch._foreach_mul_(synchronizer.gradients(), gradient_scale)
        finite_value = finite.to(torch.int32)
        optimizer.step(found_inf=1 - finite_value)
        step += 1
        images += physical
        now = time.perf_counter()
        if now - last_report >= report_seconds:
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            record = _record(
                losses,
                step=step,
                images=images,
                elapsed=elapsed,
                anchors=anchors,
                field_rows_per_image=float(
                    targets.document_offsets.diff().float().mean()
                ),
                rvq_stage_count=int(field_values["rvq_stage_count"]),
                rvq_codebook_size=int(field_values["rvq_codebook_size"]),
            )
            with output_path.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            last_report = time.perf_counter()
    torch.cuda.synchronize(device)
    final_record = _record(
        losses,
        step=step,
        images=images,
        elapsed=time.perf_counter() - started,
        anchors=anchors,
        field_rows_per_image=float(
            targets.document_offsets.diff().float().mean()
        ),
        rvq_stage_count=int(field_values["rvq_stage_count"]),
        rvq_codebook_size=int(field_values["rvq_codebook_size"]),
    )
    with output_path.open("a") as stream:
        stream.write(json.dumps(final_record) + "\n")
    torch.save(
        {
            "format": PROBE_CHECKPOINT_FORMAT,
            "configuration": configuration,
            "patch_dimensions": patch_dimensions,
            "encoder_state": encoder.state_dict(),
            "a_field_state": a_estimator.state_dict(),
            "b_field_state": b_estimator.state_dict(),
            "final": final_record,
        },
        checkpoint_path,
    )
    print(json.dumps(final_record), flush=True)
    return checkpoint_path


def evaluate(
    configuration_path: Path,
    checkpoint_source: Path,
    device_name: str,
    fold_index: int | None = None,
) -> Path:
    """Measure a fitted field and its public RVQ program on held-out draws."""

    configuration = _load_fold_configuration(configuration_path, fold_index)
    runtime = configuration["runtime"]
    torch.manual_seed(int(runtime["torch_seed"]))
    torch.cuda.manual_seed_all(int(runtime["cuda_seed"]))
    torch.backends.cuda.matmul.allow_tf32 = bool(runtime["allow_tf32"])
    torch.set_float32_matmul_precision(
        str(runtime["float32_matmul_precision"])
    )
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    model_values = configuration["model"]
    dtype = DTYPES[str(model_values["dtype"])]
    bind_model_accelerator_backends(model_values, device)
    bind_projection_accelerator_backend(
        configuration["epsilon_ztc_field"]["projection"],
        device,
    )
    data_configuration = dict(configuration["data"])
    if "data_configuration" in configuration["evaluation"]:
        data_configuration["configuration"] = str(
            configuration["evaluation"]["data_configuration"]
        )
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=data_configuration,
        device=device,
        model_dtype=dtype,
    )
    evaluation = configuration["evaluation"]
    physical = int(evaluation["physical_microbatch"])
    first_key = int(evaluation["sample_key_start"])
    initial_tensors, _initial_context = data_module.prepare(
        tuple(range(first_key, first_key + physical))
    )
    cells_per_patch = tuple(
        int(value) for value in model_values["cells_per_patch"]
    )
    patch_dimensions = (
        cells_per_patch[0],
        3 * max(cells_per_patch[1:]),
    )
    model_config = continuous_sit_config_from_mapping(
        model_values,
        patch_dimensions,
    )
    encoder = ContinuousSITEncoder(
        model_config,
        device=device,
        dtype=dtype,
    )
    initial_metadata_tokens = encoder.tokenize_metadata(initial_tensors)
    initial_metadata_layout = encoder.prepare_tokenized_metadata_layout(
        initial_tensors,
        initial_metadata_tokens,
    )
    encoder.allocate_dense_execution_workspace_(
        initial_metadata_layout.local_ordinals.shape[0],
        device,
    )
    estimator_config = epsilon_ztc_field_config_from_mapping(
        configuration["epsilon_ztc_field"]
    )
    a_estimator = EpsilonZTCFieldEstimator(
        estimator_config,
        input_dim=model_config.hidden_dim,
        device=device,
        dtype=dtype,
    )
    b_estimator = EpsilonZTCFieldEstimator(
        estimator_config,
        input_dim=model_config.hidden_dim,
        device=device,
        dtype=dtype,
    )
    probe_model = _EpsilonZTCProbeModel(
        encoder,
        a_estimator,
        b_estimator,
    )
    envelope = torch.load(
        checkpoint_source,
        map_location="cpu",
        weights_only=False,
    )
    if envelope["format"] != PROBE_CHECKPOINT_FORMAT:
        raise ValueError(
            "probe checkpoint predates mandatory runtime channel lanes"
        )
    encoder.load_state_dict(envelope["encoder_state"], strict=True)
    a_estimator.load_state_dict(envelope["a_field_state"], strict=True)
    b_estimator.load_state_dict(envelope["b_field_state"], strict=True)
    encoder.eval()
    a_estimator.eval()
    b_estimator.eval()
    generator = torch.Generator(device=device).manual_seed(
        int(runtime["cuda_seed"]) + 2
    )
    field_values = configuration["epsilon_ztc_field"]
    rvq_rng_state = torch.zeros(2, dtype=torch.int64, device=device)
    anchor_count = len(field_values["anchor_epsilons"])
    batches = int(evaluation["batches"])
    scalars: dict[str, list[torch.Tensor]] = {
        name: []
        for name in (
            "total",
            "b_target_nll",
            "a_distillation_nll",
            "a_target_nll",
            "b_accuracy",
            "a_accuracy",
            "b_unquantized_accuracy",
            "a_unquantized_accuracy",
            "b_location_mae",
            "a_b_location_mae",
            "rvq_fit_loss",
            "b_rvq_entropy_bits_per_document",
            "a_rvq_entropy_bits_per_document",
            "b_rvq_active_stages_per_document",
            "a_rvq_active_stages_per_document",
        )
    }
    b_anchors = []
    a_anchors = []
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.no_grad():
        for batch in range(batches):
            key_start = first_key + physical * batch
            tensors, context = data_module.prepare(
                tuple(range(key_start, key_start + physical))
            )
            targets = _targets(
                context,
                float(field_values["normalization_epsilon"]),
            )
            encoded = encoder.forward_with_auxiliary(tensors)
            losses = _field_losses(
                a_estimator,
                b_estimator,
                encoded,
                targets,
                field_values,
                device,
                generator,
                rvq_rng_state,
            )
            for name, values in scalars.items():
                values.append(getattr(losses, name))
            b_anchors.append(
                losses.b_accuracy_by_epsilon[:anchor_count]
            )
            a_anchors.append(
                losses.a_accuracy_by_epsilon[:anchor_count]
            )
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    a_tokens = float(
        torch.stack(
            tuple(scalars["a_rvq_active_stages_per_document"])
        ).mean()
    )
    b_tokens = float(
        torch.stack(
            tuple(scalars["b_rvq_active_stages_per_document"])
        ).mean()
    )
    mean_tokens = 0.5 * (a_tokens + b_tokens)
    record = {
        "checkpoint": str(checkpoint_source),
        "sample_key_start": first_key,
        "images": batches * physical,
        "evaluation_seconds": elapsed,
        "images_per_second": batches * physical / elapsed,
        **{
            name: float(torch.stack(tuple(values)).mean())
            for name, values in scalars.items()
        },
        "anchor_epsilons": tuple(
            float(value) for value in field_values["anchor_epsilons"]
        ),
        "b_accuracy_by_anchor_epsilon": torch.stack(
            tuple(b_anchors)
        ).mean(dim=0).tolist(),
        "a_accuracy_by_anchor_epsilon": torch.stack(
            tuple(a_anchors)
        ).mean(dim=0).tolist(),
        "rvq_capacity_tokens_per_image": int(
            field_values["rvq_stage_count"]
        ),
        "rvq_tokens_per_image": mean_tokens,
        "rvq_nominal_bits_per_image": (
            mean_tokens
            * math.ceil(math.log2(int(field_values["rvq_codebook_size"])))
        ),
        "a_rvq_tokens_per_image": a_tokens,
        "b_rvq_tokens_per_image": b_tokens,
    }
    output_path = ROOT / str(evaluation["path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)
    return output_path


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fold-index", type=int)
    parser.add_argument("--evaluate-checkpoint", type=Path)
    arguments = parser.parse_args()
    if arguments.evaluate_checkpoint is None:
        train(
            arguments.configuration,
            arguments.device,
            arguments.fold_index,
        )
    else:
        evaluate(
            arguments.configuration,
            arguments.evaluate_checkpoint,
            arguments.device,
            arguments.fold_index,
        )


if __name__ == "__main__":
    main()
