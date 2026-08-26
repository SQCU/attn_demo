"""Train the shared SiT on a source-selected literal task basis."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
import time
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.task_basis_experiment import (
    DTYPES,
    build_task_basis_codec,
    load_configuration,
)
from codec.task_basis_evaluation import (
    TaskPolicyOutput,
    append_task_sequence_rate_relation,
    measure_task_policy_outputs,
    task_metric_loss,
)
from codec.task_basis_formats import TASK_BASIS_CHECKPOINT_FORMAT
from src.data.basis_rows import BasisRejectionPolicy
from src.data.task_basis_autoencoding import (
    open_task_basis_source,
    prepare_task_basis_autoencoding,
    task_basis_source_metrics,
)
from src.dnn.modules.task_basis_operations import (
    autoencode_task_basis,
    autoembed_task_basis_rows,
    initialize_task_basis_metadata_,
)


def _save_checkpoint(
    path: Path,
    model,
    optimizer,
    configuration,
    configuration_reference: str,
    *,
    step: int,
    training_seconds: float,
    presented_documents: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": TASK_BASIS_CHECKPOINT_FORMAT,
            "model_state_scope": "complete_task_basis_autoencoder",
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "configuration": {
                "name": configuration["name"],
                "model": configuration["model"],
            },
            "configuration_reference": configuration_reference,
            "training_state": {
                "step": step,
                "training_seconds": training_seconds,
                "presented_documents": presented_documents,
            },
        },
        path,
    )


def _sample_policy(training, step: int) -> BasisRejectionPolicy:
    values = training["policy_distribution"]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(values["sampling_seed"]) + step)
    critical_epsilon = torch.exp(
        torch.randn((), generator=generator)
        * float(values["critical_epsilon_log_std"])
        + float(values["critical_epsilon_log_mean"])
    ).clamp(
        float(values["critical_epsilon_minimum"]),
        float(values["critical_epsilon_maximum"]),
    )
    tail_minimum = float(values["child_logit_tail_mass_minimum"])
    tail_maximum = float(values["child_logit_tail_mass_maximum"])
    tail_mass = tail_minimum + float(torch.rand((), generator=generator)) * (
        tail_maximum - tail_minimum
    )
    return BasisRejectionPolicy(
        str(values["name"]),
        float(values["critical_epsilon_minimum"]),
        float(critical_epsilon),
        tail_mass,
    )


def _optimizer_parameter_groups(model, optimizer_values):
    """Apply the endorsed short-run rate only to FSQ and field decode forms."""

    base_parameters = []
    header_rvq_parameters = []
    for name, parameter in model.named_parameters():
        match name.split("."):
            case [
                "encoder",
                "intrinsic_sparsity_rvq" | "realized_sparsity_rvq",
                "down"
                | "up"
                | "field_decoder_form"
                | "field_decoder_bias_form"
                | "position_embeddings"
                | "position_input_norm"
                | "position_hidden_projection"
                | "position_output_projection"
                | "position_output_norm",
                *_,
            ]:
                header_rvq_parameters.append(parameter)
            case _:
                base_parameters.append(parameter)
    learning_rate = float(optimizer_values["learning_rate"])
    return (
        {
            "params": base_parameters,
            "lr": learning_rate,
            "lr_multiplier": 1.0,
        },
        {
            "params": header_rvq_parameters,
            "lr": learning_rate
            * float(optimizer_values["header_rvq_learning_rate_multiplier"]),
            "lr_multiplier": float(
                optimizer_values["header_rvq_learning_rate_multiplier"]
            ),
        },
    )


def _update_learning_rate(optimizer, optimizer_values, step: int) -> float:
    """Apply the accepted finite one-cycle schedule to every rate group."""

    maximum = float(optimizer_values["learning_rate"])
    total = int(optimizer_values["onecycle_total_updates"])
    warmup_fraction = float(optimizer_values["onecycle_pct_start"])
    initial = maximum / float(optimizer_values["onecycle_div_factor"])
    final = initial / float(optimizer_values["onecycle_final_div_factor"])
    coordinate = min(max(step / max(total, 1), 0.0), 1.0)
    if coordinate < warmup_fraction:
        progress = coordinate / max(warmup_fraction, 1.0e-12)
        learning_rate = initial + 0.5 * (maximum - initial) * (
            1.0 - math.cos(math.pi * progress)
        )
    else:
        progress = min(
            (coordinate - warmup_fraction)
            / max(1.0 - warmup_fraction, 1.0e-12),
            1.0,
        )
        learning_rate = final + 0.5 * (maximum - final) * (
            1.0 + math.cos(math.pi * progress)
        )
    for group in optimizer.param_groups:
        group["lr"] = learning_rate * float(group["lr_multiplier"])
    return learning_rate


def _sample_header_rvq_prefix_counts(
    document_count: int,
    stage_count: int,
    minimum_stage_count: int,
    dropout_probability: float,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample one explicit fine-stage prefix extent per document."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    use_short_prefix = torch.rand(
        document_count,
        generator=generator,
    ).lt(dropout_probability)
    sampled = torch.randint(
        minimum_stage_count,
        stage_count + 1,
        (document_count,),
        generator=generator,
    )
    return torch.where(
        use_short_prefix,
        sampled,
        torch.full_like(sampled, stage_count),
    ).to(device=device)


def _source_identities(
    population: Mapping[str, object],
    presented: int,
    document_count: int,
) -> tuple[int, ...]:
    """Apply the population's identity cycle without changing the source."""

    match population:
        case {
            "first_source_identity": int() as start,
            "source_identity_period": None,
        }:
            return tuple(
                range(start + presented, start + presented + document_count)
            )
        case {
            "first_source_identity": int() as start,
            "source_identity_period": int() as period,
        }:
            return tuple(
                start + (presented + index) % period
                for index in range(document_count)
            )
        case values:
            raise TypeError(f"unsupported training population {values!r}")


def _training_pack(
    model,
    prepared,
    coefficient_value_weight: float,
    coefficient_autoembedding_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    metadata_rvq_weight: float,
    intrinsic_active_stage_counts: torch.Tensor,
    realized_active_stage_counts: torch.Tensor,
):
    autoencoding = autoencode_task_basis(
        model,
        prepared.encoder,
        intrinsic_active_stage_counts,
        realized_active_stage_counts,
    )
    measurements = measure_task_policy_outputs(
        model.basis,
        prepared,
        (
            TaskPolicyOutput(
                policy_name=prepared.policy.name,
                policy_coordinates=(
                    prepared.policy.critical_epsilon,
                    prepared.policy.child_logit_tail_mass,
                ),
                reconstruction=autoencoding.decoder.rows,
            ),
            TaskPolicyOutput(
                policy_name=f"{prepared.policy.name}_coefficient_autoembedding",
                policy_coordinates=(
                    prepared.policy.critical_epsilon,
                    prepared.policy.child_logit_tail_mass,
                ),
                reconstruction=autoembed_task_basis_rows(
                    model,
                    prepared.encoder,
                ),
            ),
        ),
    )
    measurement, autoembedding_measurement = measurements
    relation = append_task_sequence_rate_relation(
        measurement.relation,
        prepared.encoder,
        autoencoding.encoder,
        autoencoding.decoder.rows,
    )
    coefficient_objective = task_metric_loss(
        relation,
        table="document",
        metric="selected_autoencoding_coefficient_mse",
    )
    autoembedding_objective = task_metric_loss(
        autoembedding_measurement.relation,
        table="document",
        metric="selected_autoencoding_coefficient_mse",
    )
    metadata = autoencoding.encoder.metadata_tokens
    intrinsic_loss, realized_loss = metadata.sparsity_metric_columns[
        :, :2
    ].unbind(1)
    objective = (
        coefficient_value_weight * coefficient_objective
        + coefficient_autoembedding_weight * autoembedding_objective
        + realized_support_weight * realized_loss.mean()
        + intrinsic_sparsity_field_weight * intrinsic_loss.mean()
        + metadata_rvq_weight
        * (
            metadata.geometry_rvq_fit_loss
            + metadata.sparsity_rvq_fit_loss
        )
    )
    objective.backward()
    document = relation.tables[0]
    autoembedding_document = autoembedding_measurement.relation.tables[0]
    sequence_rate = next(
        table for table in relation.tables if table.name == "sequence_rate"
    )
    sparsity_rvq = next(
        table
        for table in relation.tables
        if table.name == "metadata_sparsity_rvq"
    )
    return (
        objective.detach(),
        document.metric_names,
        document.metric_columns.detach(),
        autoembedding_document.metric_names,
        autoembedding_document.metric_columns.detach(),
        sequence_rate.metric_names,
        sequence_rate.metric_columns.detach(),
        sparsity_rvq.metric_names,
        sparsity_rvq.metric_columns.detach(),
    )


def _telemetry_record(
    step,
    presented,
    started,
    policy,
    objective,
    metric_names,
    metric_columns,
    autoembedding_metric_names,
    autoembedding_metric_columns,
    sequence_rate_names,
    sequence_rate_columns,
    sparsity_rvq_names,
    sparsity_rvq_columns,
    learning_rate,
    gradient_norm,
    source_data_relation,
):
    columns = metric_columns.float()
    return {
        "step": step,
        "training_seconds": time.perf_counter() - started,
        "presented_documents": presented,
        "policy": policy.name,
        "intrinsic_critical_epsilon_minimum": (
            policy.intrinsic_critical_epsilon_minimum
        ),
        "critical_epsilon": policy.critical_epsilon,
        "child_logit_tail_mass": policy.child_logit_tail_mass,
        "objective": float(objective.detach()),
        "learning_rate": learning_rate,
        "gradient_norm": float(gradient_norm),
        "task_columns": {
            name: {
                "mean": float(columns[:, index].mean()),
                "variance": float(columns[:, index].var(unbiased=False)),
            }
            for index, name in enumerate(metric_names)
        },
        "coefficient_autoembedding_task_columns": {
            name: {
                "mean": float(autoembedding_metric_columns[:, index].mean()),
                "variance": float(
                    autoembedding_metric_columns[:, index].var(unbiased=False)
                ),
            }
            for index, name in enumerate(autoembedding_metric_names)
        },
        "sequence_rate_columns": {
            name: {
                "mean": float(sequence_rate_columns[:, index].float().mean()),
                "variance": float(
                    sequence_rate_columns[:, index].float().var(unbiased=False)
                ),
            }
            for index, name in enumerate(sequence_rate_names)
        },
        "metadata_sparsity_rvq_columns": {
            name: float(sparsity_rvq_columns[0, index])
            for index, name in enumerate(sparsity_rvq_names)
        },
        "source_data_relation": source_data_relation,
        "numerically_finite": bool(torch.isfinite(objective)),
    }


def _source_data_relation(before, after, preparation_seconds, update_seconds):
    cumulative_names = (
        "range_count",
        "range_retry_count",
        "bytes_received",
        "range_wait_seconds",
        "range_cpu_seconds",
    )
    return {
        "reachable_replica_count": int(
            after.get("reachable_replica_count", 0)
        ),
        "desired_replica_count": int(after.get("desired_replica_count", 0)),
        "preparation_seconds": preparation_seconds,
        "update_seconds": update_seconds,
        **{
            name: float(after.get(name, 0)) - float(before.get(name, 0))
            for name in cumulative_names
        },
        "dataset_wait_fraction": (
            (
                float(after.get("range_wait_seconds", 0.0))
                - float(before.get("range_wait_seconds", 0.0))
            )
            / max(update_seconds, torch.finfo(torch.float32).tiny)
        ),
    }


def train(configuration_path: str | Path) -> Path:
    configuration_file = Path(configuration_path).resolve()
    configuration = load_configuration(configuration_file)
    configuration_reference = str(configuration_file.relative_to(ROOT))
    model_values = configuration["model"]
    training = configuration["training"]
    training_population = configuration["population"]["training"]
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = DTYPES[str(model_values["dtype"])]
    dataset_configuration = configuration["dataset"]
    source_configuration = configuration["source"]
    model = build_task_basis_codec(model_values, device=device, dtype=dtype)
    source = open_task_basis_source(
        basis=model.basis,
        model_configuration=model_values,
        dataset_configuration=dataset_configuration,
        source_configuration=source_configuration,
        device=device,
    )
    model.encoder.backbone.enable_layer_recomputation_()
    model.decoder.backbone.enable_layer_recomputation_()
    initialization_policy = _sample_policy(training, 0)
    initialization_sample_ids = _source_identities(
        training_population,
        0,
        int(training["documents_per_update"]),
    )
    initialization = prepare_task_basis_autoencoding(
        model.basis,
        source,
        model_values,
        source_configuration,
        device,
        initialization_sample_ids,
        initialization_policy,
    )
    initialize_task_basis_metadata_(model, initialization.encoder)
    optimizer_values = training["optimizer"]
    coefficient_value_weight = float(
        model_values["task_basis_loss"]["coefficient_value"]
    )
    coefficient_autoembedding_weight = float(
        model_values["task_basis_loss"]["coefficient_autoembedding"]
    )
    realized_support_weight = float(
        model_values["task_basis_loss"]["realized_support"]
    )
    intrinsic_sparsity_field_weight = float(
        model_values["task_basis_loss"]["intrinsic_sparsity_field"]
    )
    metadata_rvq_weight = float(
        model_values["task_basis_loss"]["metadata_rvq"]
    )
    optimizer = torch.optim.AdamW(
        _optimizer_parameter_groups(model, optimizer_values),
        betas=tuple(float(value) for value in optimizer_values["betas"]),
        eps=float(optimizer_values["epsilon"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    documents_per_update = int(training["documents_per_update"])
    maximum_seconds = float(training["maximum_training_seconds"])
    telemetry_every_steps = int(training["telemetry_every_steps"])
    checkpoint_directory = ROOT / str(configuration["checkpoint"]["directory"])
    telemetry_path = ROOT / str(configuration["telemetry"]["path"])
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    step = 0
    presented = 0
    saved_middle = False
    _save_checkpoint(
        checkpoint_directory / "initial.pt",
        model,
        optimizer,
        configuration,
        configuration_reference,
        step=0,
        training_seconds=0.0,
        presented_documents=0,
    )
    with telemetry_path.open("w") as telemetry:
        while True:
            elapsed = time.perf_counter() - started
            if elapsed >= maximum_seconds:
                break
            policy = _sample_policy(training, step)
            update_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            sample_ids = _source_identities(
                training_population,
                presented,
                documents_per_update,
            )
            source_before = task_basis_source_metrics(model.basis, source)
            preparation_started = time.perf_counter()
            prepared = prepare_task_basis_autoencoding(
                model.basis,
                source,
                model_values,
                source_configuration,
                device,
                sample_ids,
                policy,
            )
            preparation_seconds = time.perf_counter() - preparation_started
            source_after = task_basis_source_metrics(model.basis, source)
            prefix_dropout_probability = float(
                training[
                    "metadata_sparsity_rvq_prefix_dropout_probability"
                ]
            )
            minimum_prefix_tokens = int(
                training["minimum_metadata_sparsity_rvq_prefix_tokens"]
            )
            intrinsic_active_stage_counts = _sample_header_rvq_prefix_counts(
                documents_per_update,
                model.encoder.intrinsic_sparsity_rvq.config.stage_count,
                minimum_prefix_tokens,
                prefix_dropout_probability,
                int(training["metadata_sparsity_rvq_sampling_seed"])
                + 2 * step,
                device,
            )
            realized_active_stage_counts = _sample_header_rvq_prefix_counts(
                documents_per_update,
                model.encoder.realized_sparsity_rvq.config.stage_count,
                minimum_prefix_tokens,
                prefix_dropout_probability,
                int(training["metadata_sparsity_rvq_sampling_seed"])
                + 2 * step
                + 1,
                device,
            )
            (
                objective,
                metric_names,
                metric_columns,
                autoembedding_metric_names,
                autoembedding_metric_columns,
                sequence_rate_names,
                sequence_rate_columns,
                sparsity_rvq_names,
                sparsity_rvq_columns,
            ) = _training_pack(
                model,
                prepared,
                coefficient_value_weight,
                coefficient_autoembedding_weight,
                realized_support_weight,
                intrinsic_sparsity_field_weight,
                metadata_rvq_weight,
                intrinsic_active_stage_counts,
                realized_active_stage_counts,
            )
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(optimizer_values["maximum_gradient_norm"]),
            )
            learning_rate = _update_learning_rate(
                optimizer,
                optimizer_values,
                step,
            )
            optimizer.step()
            update_seconds = time.perf_counter() - update_started
            step += 1
            presented += documents_per_update
            record = _telemetry_record(
                step,
                presented,
                started,
                policy,
                objective,
                metric_names,
                metric_columns,
                autoembedding_metric_names,
                autoembedding_metric_columns,
                sequence_rate_names,
                sequence_rate_columns,
                sparsity_rvq_names,
                sparsity_rvq_columns,
                learning_rate,
                gradient_norm,
                _source_data_relation(
                    source_before,
                    source_after,
                    preparation_seconds,
                    update_seconds,
                ),
            )
            if step % telemetry_every_steps == 0:
                telemetry.write(json.dumps(record) + "\n")
                telemetry.flush()
            elapsed = time.perf_counter() - started
            if not saved_middle and elapsed >= maximum_seconds * 0.5:
                _save_checkpoint(
                    checkpoint_directory / "middle.pt",
                    model,
                    optimizer,
                    configuration,
                    configuration_reference,
                    step=step,
                    training_seconds=elapsed,
                    presented_documents=presented,
                )
                saved_middle = True
    final_path = checkpoint_directory / "final.pt"
    _save_checkpoint(
        final_path,
        model,
        optimizer,
        configuration,
        configuration_reference,
        step=step,
        training_seconds=time.perf_counter() - started,
        presented_documents=presented,
    )
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configuration", type=Path)
    arguments = parser.parse_args()
    print(train(arguments.configuration))


if __name__ == "__main__":
    main()
