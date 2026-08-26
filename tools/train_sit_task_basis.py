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
from codec.sit_task_basis_checkpoint_evaluation import CHECKPOINT_FORMAT
from codec.task_basis_evaluation import (
    TaskPolicyOutput,
    measure_task_policy_outputs,
)
from src.data.audio_chirplet import (
    AudioChirpletPolicy,
)
from src.data.audio_chirplet_autoencoding import (
    open_audio_chirplet_autoencoding_data_module,
)

def _basis_model_state(model) -> tuple[str, dict[str, object]]:
    return (
        "basis_embedding_unembedding",
        {
            "embedding": model.encoder.basis_row_embedding.state_dict(),
            "unembedding": model.decoder.basis_row_unembedding.state_dict(),
        },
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
    scope, state = _basis_model_state(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "model_state_scope": scope,
            "model_state": state,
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
    objective_scale: float,
    rows_per_backward: int,
):
    scalar_capacity = prepared.target.channel_capacity * 2
    scalar_lanes = torch.arange(
        scalar_capacity,
        device=prepared.encoder.values.device,
    )
    scalar_count = prepared.target.rows.valid_counts.sum().to(torch.float32)
    reconstruction_chunks = [
        prepared.encoder.values.new_empty((0, scalar_capacity))
    ]
    objective = prepared.encoder.values.new_zeros((), dtype=torch.float32)
    for begin in range(
        0,
        prepared.encoder.values.shape[0],
        rows_per_backward,
    ):
        stop = begin + rows_per_backward
        output = model.functionals.coefficients.autoembed(
            prepared.encoder.values[begin:stop]
        )
        target_values = prepared.encoder.values[
            begin:stop, :scalar_capacity
        ].to(torch.float32)
        output_values = output[:, :scalar_capacity].to(torch.float32)
        live = scalar_lanes[None, :] < prepared.target.rows.valid_counts[
            begin:stop, None
        ]
        chunk_objective = coefficient_value_weight * (
            (target_values - output_values).square() * live
        ).sum() / scalar_count
        (chunk_objective * objective_scale).backward()
        objective = objective + chunk_objective.detach()
        reconstruction_chunks.append(output_values.detach())
    reconstruction_values = torch.cat(reconstruction_chunks)
    relation = measure_task_policy_outputs(
        data_module.metric_functional,
        prepared.target,
        (
            TaskPolicyOutput(
                policy_name=prepared.policy.name,
                policy_coordinates=(
                    prepared.policy.critical_epsilon,
                    prepared.policy.child_logit_tail_mass,
                ),
                reconstruction=reconstruction_values,
            ),
        ),
    )[0].relation
    document = relation.tables[0]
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
    parameters = (
        tuple(model.encoder.basis_row_embedding.parameters())
        + tuple(model.decoder.basis_row_unembedding.parameters())
    )
    optimizer_values = training["basis_optimizer"]
    coefficient_value_weight = float(
        model_values["task_basis_loss"]["coefficient_value"]
    )
    rows_per_backward = int(training["coefficient_rows_per_backward"])
    optimizer = torch.optim.AdamW(
        parameters,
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
                    1.0 / documents_per_update,
                    rows_per_backward,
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
