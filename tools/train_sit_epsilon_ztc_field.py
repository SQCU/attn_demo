"""Fit a continuous RVQ epsilon/ZTC field on a reference SIT encoder."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch import nn
from de_fault_transformer.causal_auxiliary_head import (
    CausalAuxiliaryHeadConfig,
)


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_configuration import (  # noqa: E402
    continuous_sit_config_from_mapping,
)
from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    load_configuration,
)
from src.data import (  # noqa: E402
    open_spectral_autoencoding_data_module,
    prepare_epsilon_ztc_field_targets,
)
from src.dnn.modules import (  # noqa: E402
    ContinuousSITEncoder,
    EpsilonZTCFieldHeadConfig,
    EpsilonZTCFieldPredictor,
    EpsilonZTCFieldPredictorConfig,
)
from src.losses import (  # noqa: E402
    epsilon_ztc_field_losses,
    epsilon_ztc_log_epsilon_schedule,
)


def _causal_config(values: dict[str, object]) -> CausalAuxiliaryHeadConfig:
    return CausalAuxiliaryHeadConfig(
        hidden_dim=int(values["hidden_dim"]),
        conditioning_dim=1,
        output_dim=8,
        num_heads=int(values["num_heads"]),
        normalization_eps=float(values["normalization_eps"]),
        projection_bias=bool(values["projection_bias"]),
        context_length=int(values["context_length"]),
        attention_backend=str(values["attention_backend"]),
        rope_dims=tuple(int(value) for value in values["rope_dims"]),
        rope_kind=str(values["rope_kind"]),
        rope_theta=float(values["rope_theta"]),
        rotary_dims=int(values["rotary_dims"]),
    )


def _field_config(values: dict[str, object]) -> EpsilonZTCFieldPredictorConfig:
    def head(name: str) -> EpsilonZTCFieldHeadConfig:
        head_values = values[name]
        return EpsilonZTCFieldHeadConfig(
            contextualizer=_causal_config(head_values),
            minimum_precision=float(head_values["minimum_precision"]),
        )

    return EpsilonZTCFieldPredictorConfig(
        teacher=head("teacher"),
        student=head("student"),
        rvq_stage_count=int(values["rvq_stage_count"]),
        rvq_codebook_size=int(values["rvq_codebook_size"]),
        rvq_document_latent_dim=int(values["rvq_document_latent_dim"]),
        rvq_index_bits=int(values["rvq_index_bits"]),
    )


def _targets(context: dict[str, object], normalization_epsilon: float):
    return prepare_epsilon_ztc_field_targets(
        context["target"],
        scale_values=context["target_scale_values"],
        scale_validity=context["scale_validity"],
        scale_document_offsets=context["scale_document_offsets"],
        scale_sequence_indices=context["scale_sequence_indices"],
        cells_per_patch=context["cells_per_patch"],
        content_document_offsets=context["content_document_offsets"],
        positions=context["content_positions"],
        normalization_epsilon=normalization_epsilon,
    )


def _field_losses(
    predictor,
    encoded,
    targets,
    field_values,
    device,
    generator,
):
    states = encoded.auxiliary_states
    predictions = predictor(
        states.final_states,
        states.embedding_states,
        states.document_offsets,
        states.positions,
        states.content_indices,
        targets.document_offsets,
        targets.positions,
    )
    anchors = tuple(float(value) for value in field_values["anchor_epsilons"])
    log_epsilon = epsilon_ztc_log_epsilon_schedule(
        anchors,
        continuous_samples=int(field_values["continuous_samples_per_step"]),
        device=device,
        generator=generator,
    )
    return epsilon_ztc_field_losses(
        predictions,
        targets,
        log_epsilon,
        teacher_weight=float(field_values["teacher_weight"]),
        student_distillation_weight=float(
            field_values["student_distillation_weight"]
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
    nominal_bits = rvq_stage_count * math.ceil(math.log2(rvq_codebook_size))
    dense_bits = field_rows_per_image * 8 * 16
    return {
        "step": step,
        "images": images,
        "training_seconds": elapsed,
        "images_per_second": images / max(elapsed, 1.0e-9),
        "total_loss": float(losses.total.detach()),
        "teacher_nll": float(losses.teacher_nll.detach()),
        "student_distillation_nll": float(
            losses.student_distillation_nll.detach()
        ),
        "student_target_nll": float(losses.student_target_nll.detach()),
        "teacher_accuracy": float(losses.teacher_accuracy.detach()),
        "student_accuracy": float(losses.student_accuracy.detach()),
        "teacher_unquantized_accuracy": float(
            losses.teacher_unquantized_accuracy.detach()
        ),
        "student_unquantized_accuracy": float(
            losses.student_unquantized_accuracy.detach()
        ),
        "teacher_location_mae_log_epsilon": float(
            losses.teacher_location_mae.detach()
        ),
        "student_teacher_location_mae_log_epsilon": float(
            losses.student_teacher_location_mae.detach()
        ),
        "rvq_fit_loss": float(losses.rvq_fit_loss.detach()),
        "teacher_rvq_entropy_bits_per_image": float(
            losses.teacher_rvq_entropy_bits_per_document.detach()
        ),
        "student_rvq_entropy_bits_per_image": float(
            losses.student_rvq_entropy_bits_per_document.detach()
        ),
        "rvq_tokens_per_image": rvq_stage_count,
        "rvq_nominal_bits_per_image": nominal_bits,
        "mean_field_rows_per_image": field_rows_per_image,
        "dense_fp16_field_bits_per_row": 128,
        "dense_fp16_field_bits_per_image": dense_bits,
        "nominal_field_compression_ratio": dense_bits / nominal_bits,
        "anchor_epsilons": losses.log_epsilon[:anchors].exp().tolist(),
        "teacher_accuracy_by_anchor_epsilon": (
            losses.teacher_accuracy_by_epsilon[:anchors].tolist()
        ),
        "student_accuracy_by_anchor_epsilon": (
            losses.student_accuracy_by_epsilon[:anchors].tolist()
        ),
    }


def train(configuration_path: Path, device_name: str) -> Path:
    configuration = load_configuration(configuration_path)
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
    patch_dimensions = tuple(
        int(values.shape[-1]) for values in initial_tensors[0]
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
    predictor = EpsilonZTCFieldPredictor(
        _field_config(configuration["epsilon_ztc_field"]),
        input_dim=model_config.hidden_dim,
        device=device,
        dtype=dtype,
    )
    if model_config.metadata_rvq_data_supported_initialization:
        encoder.initialize_metadata_rvq_from_rows_(initial_tensors[3])
    initial_targets = _targets(
        initial_context,
        float(configuration["epsilon_ztc_field"]["normalization_epsilon"]),
    )
    predictor.initialize_from_targets_(initial_targets)
    reference_path = configuration["epsilon_ztc_field"][
        "reference_checkpoint"
    ]
    if reference_path is not None:
        envelope = torch.load(
            ROOT / str(reference_path),
            map_location="cpu",
            weights_only=False,
        )
        encoder_state = {
            name.removeprefix("encoder."): value
            for name, value in envelope["model_state"].items()
            if name.startswith("encoder.")
        }
        encoder.load_state_dict(encoder_state, strict=True)
    encoder.prepare_compiled_execution_(maximum_documents=physical).train()
    predictor.prepare_compiled_execution_()
    predictor.train()
    optimizer_values = configuration["optimizer"]
    optimizer = torch.optim.AdamW(
        (
            {
                "params": encoder.parameters(),
                "lr": float(optimizer_values["encoder_learning_rate"]),
            },
            {
                "params": predictor.parameters(),
                "lr": float(optimizer_values["field_learning_rate"]),
            },
        ),
        betas=(
            float(optimizer_values["beta1"]),
            float(optimizer_values["beta2"]),
        ),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
        fused=bool(optimizer_values["fused"]),
    )
    generator = torch.Generator(device=device).manual_seed(
        int(runtime["cuda_seed"]) + 1
    )
    field_values = configuration["epsilon_ztc_field"]
    anchors = len(field_values["anchor_epsilons"])
    output_path = ROOT / str(configuration["telemetry"]["path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("")
    checkpoint_path = ROOT / str(configuration["checkpoint"]["path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    encoded = encoder.forward_with_auxiliary(initial_tensors)
    initial_losses = _field_losses(
        predictor,
        encoded,
        initial_targets,
        field_values,
        device,
        generator,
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
        optimizer.zero_grad(set_to_none=True)
        encoded = encoder.forward_with_auxiliary(encoder_tensors)
        losses = _field_losses(
            predictor,
            encoded,
            targets,
            field_values,
            device,
            generator,
        )
        losses.total.backward()
        nn.utils.clip_grad_norm_(
            tuple(encoder.parameters()) + tuple(predictor.parameters()),
            float(optimizer_values["maximum_gradient_norm"]),
        )
        optimizer.step()
        encoder.update_sparse_router_bias_()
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
            "format": "sit_continuous_epsilon_ztc_field_probe_v1",
            "configuration": configuration,
            "patch_dimensions": patch_dimensions,
            "encoder_state": encoder.state_dict(),
            "field_state": predictor.state_dict(),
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
) -> Path:
    """Measure a fitted field and its public RVQ program on held-out draws."""

    configuration = load_configuration(configuration_path)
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
    data_module = open_spectral_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=device,
        model_dtype=dtype,
    )
    evaluation = configuration["evaluation"]
    physical = int(evaluation["physical_microbatch"])
    first_key = int(evaluation["sample_key_start"])
    initial_tensors, _initial_context = data_module.prepare(
        tuple(range(first_key, first_key + physical))
    )
    patch_dimensions = tuple(
        int(values.shape[-1]) for values in initial_tensors[0]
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
    predictor = EpsilonZTCFieldPredictor(
        _field_config(configuration["epsilon_ztc_field"]),
        input_dim=model_config.hidden_dim,
        device=device,
        dtype=dtype,
    )
    envelope = torch.load(
        checkpoint_source,
        map_location="cpu",
        weights_only=False,
    )
    encoder.load_state_dict(envelope["encoder_state"], strict=True)
    predictor.load_state_dict(envelope["field_state"], strict=True)
    encoder.prepare_compiled_execution_(maximum_documents=physical).eval()
    predictor.prepare_compiled_execution_()
    predictor.eval()
    generator = torch.Generator(device=device).manual_seed(
        int(runtime["cuda_seed"]) + 2
    )
    field_values = configuration["epsilon_ztc_field"]
    anchor_count = len(field_values["anchor_epsilons"])
    batches = int(evaluation["batches"])
    scalars: dict[str, list[torch.Tensor]] = {
        name: []
        for name in (
            "total",
            "teacher_nll",
            "student_target_nll",
            "teacher_accuracy",
            "student_accuracy",
            "teacher_unquantized_accuracy",
            "student_unquantized_accuracy",
            "teacher_location_mae",
            "student_teacher_location_mae",
            "rvq_fit_loss",
            "teacher_rvq_entropy_bits_per_document",
            "student_rvq_entropy_bits_per_document",
        )
    }
    teacher_anchors = []
    student_anchors = []
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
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
                predictor,
                encoded,
                targets,
                field_values,
                device,
                generator,
            )
            for name, values in scalars.items():
                values.append(getattr(losses, name))
            teacher_anchors.append(
                losses.teacher_accuracy_by_epsilon[:anchor_count]
            )
            student_anchors.append(
                losses.student_accuracy_by_epsilon[:anchor_count]
            )
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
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
        "teacher_accuracy_by_anchor_epsilon": torch.stack(
            tuple(teacher_anchors)
        ).mean(dim=0).tolist(),
        "student_accuracy_by_anchor_epsilon": torch.stack(
            tuple(student_anchors)
        ).mean(dim=0).tolist(),
        "rvq_tokens_per_image": int(field_values["rvq_stage_count"]),
        "rvq_nominal_bits_per_image": (
            int(field_values["rvq_stage_count"])
            * math.ceil(math.log2(int(field_values["rvq_codebook_size"])))
        ),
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
    parser.add_argument("--evaluate-checkpoint", type=Path)
    arguments = parser.parse_args()
    if arguments.evaluate_checkpoint is None:
        train(arguments.configuration, arguments.device)
    else:
        evaluate(
            arguments.configuration,
            arguments.evaluate_checkpoint,
            arguments.device,
        )


if __name__ == "__main__":
    main()
