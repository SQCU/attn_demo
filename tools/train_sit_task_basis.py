"""Train the shared SiT on a source-selected literal task basis."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.task_basis_experiment import (
    DTYPES,
    build_task_basis_codec,
    complete_model_configuration,
    load_configuration,
)
from codec.task_basis_evaluation import (
    TaskPolicyOutput,
    measure_task_policy_outputs,
    task_metric_loss,
)
from codec.task_basis_formats import TASK_BASIS_CHECKPOINT_FORMAT
from src.data.audio_chirplet import (
    AudioChirpletPolicy,
)
from src.data.audio_chirplet_autoencoding import (
    open_audio_chirplet_autoencoding_data_module,
)

def _save_checkpoint(
    path: Path,
    model,
    optimizer,
    configuration,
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
            "configuration": configuration,
            "training_state": {
                "step": step,
                "training_seconds": training_seconds,
                "presented_documents": presented_documents,
            },
        },
        path,
    )


def _sample_policy(training, step: int) -> AudioChirpletPolicy:
    values = training["policy_distribution"]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(values["sampling_seed"]) + step)
    critical_epsilon = torch.exp(
        torch.randn((), generator=generator)
        * float(values["critical_epsilon_log_std"])
        + float(values["critical_epsilon_log_mean"])
    )
    tail_minimum = float(values["child_logit_tail_mass_minimum"])
    tail_maximum = float(values["child_logit_tail_mass_maximum"])
    tail_mass = tail_minimum + float(torch.rand((), generator=generator)) * (
        tail_maximum - tail_minimum
    )
    return AudioChirpletPolicy(
        str(values["name"]),
        float(critical_epsilon),
        tail_mass,
    )


def _training_document(
    model,
    data_module,
    prepared,
    coefficient_value_weight: float,
    realized_support_weight: float,
    intrinsic_sparsity_field_weight: float,
    metadata_rvq_weight: float,
    objective_scale: float,
):
    autoencoding = model.functionals.autoencoder.autoencode(prepared.encoder)
    measurement = measure_task_policy_outputs(
        data_module.metric_functional,
        prepared.target,
        (
            TaskPolicyOutput(
                policy_name=prepared.policy.name,
                policy_coordinates=(
                    prepared.policy.critical_epsilon,
                    prepared.policy.child_logit_tail_mass,
                ),
                reconstruction=autoencoding.decoder.rows,
            ),
        ),
    )[0]
    coefficient_objective = task_metric_loss(
        measurement.relation,
        table="document",
        metric="autoencoding_coefficient_mse",
    )
    objective = (
        coefficient_value_weight * coefficient_objective
        + realized_support_weight
        * autoencoding.encoder.encoding.realized_support_loss
        + intrinsic_sparsity_field_weight
        * autoencoding.encoder.encoding.intrinsic_sparsity_field_loss
        + metadata_rvq_weight
        * (
            autoencoding.encoder.encoding.geometry_rvq_fit_loss
            + autoencoding.encoder.encoding.sparsity_rvq_fit_loss
        )
    )
    (objective * objective_scale).backward()
    document = measurement.relation.tables[0]
    return (
        objective.detach(),
        document.metric_names,
        document.metric_columns.detach(),
    )


def _telemetry_record(
    step,
    presented,
    started,
    policy,
    objective,
    metric_names,
    metric_columns,
):
    columns = metric_columns.float()
    return {
        "step": step,
        "training_seconds": time.perf_counter() - started,
        "presented_documents": presented,
        "policy": policy.name,
        "critical_epsilon": policy.critical_epsilon,
        "child_logit_tail_mass": policy.child_logit_tail_mass,
        "objective": float(objective.detach()),
        "task_columns": {
            name: {
                "mean": float(columns[:, index].mean()),
                "variance": float(columns[:, index].var(unbiased=False)),
            }
            for index, name in enumerate(metric_names)
        },
        "numerically_finite": bool(torch.isfinite(objective)),
    }


def train(configuration_path: str | Path) -> Path:
    configuration = load_configuration(Path(configuration_path))
    model_values = complete_model_configuration(configuration["model"])
    training = configuration["training"]
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = DTYPES[str(model_values["dtype"])]
    data_configuration = load_configuration(
        ROOT / str(configuration["data"]["configuration"])
    )
    data_module = open_audio_chirplet_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=data_configuration,
        device=device,
    )
    model = build_task_basis_codec(model_values, device=device, dtype=dtype)
    model.encoder.backbone.enable_layer_recomputation_()
    model.decoder.backbone.enable_layer_recomputation_()
    optimizer_values = training["optimizer"]
    coefficient_value_weight = float(
        model_values["task_basis_loss"]["coefficient_value"]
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
        model.parameters(),
        lr=float(optimizer_values["learning_rate"]),
        betas=tuple(float(value) for value in optimizer_values["betas"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    documents_per_update = int(training["documents_per_update"])
    sample_key = int(training["sample_key_start"])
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
            optimizer.zero_grad(set_to_none=True)
            document_objectives = []
            document_columns = []
            metric_names = ()
            for _ in range(documents_per_update):
                prepared = data_module.prepare((sample_key,), policy)
                sample_key += 1
                objective, metric_names, columns = _training_document(
                    model,
                    data_module,
                    prepared,
                    coefficient_value_weight,
                    realized_support_weight,
                    intrinsic_sparsity_field_weight,
                    metadata_rvq_weight,
                    1.0 / documents_per_update,
                )
                document_objectives.append(objective)
                document_columns.append(columns)
            optimizer.step()
            objective = torch.stack(document_objectives).mean()
            metric_columns = torch.cat(document_columns)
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
