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
    task_metric_loss,
)
from src.data.audio_chirplet import (
    AudioChirpletPolicy,
    audio_chirplet_decoder_packet_from_metadata,
    audio_chirplet_documents_from_decoded_metadata,
)
from src.data.audio_chirplet_autoencoding import (
    open_audio_chirplet_autoencoding_data_module,
)

def _basis_model_state(model, execution: str) -> tuple[str, dict[str, object]]:
    if execution == "autoembedding":
        return (
            "basis_embedding_unembedding",
            {
                "embedding": model.encoder.basis_row_embedding.state_dict(),
                "unembedding": model.decoder.basis_row_unembedding.state_dict(),
            },
        )
    return "complete_model", model.state_dict()


def _save_checkpoint(
    path: Path,
    model,
    optimizer,
    configuration,
    *,
    execution: str,
    step: int,
    training_seconds: float,
    presented_documents: int,
) -> None:
    scope, state = _basis_model_state(model, execution)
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


def _policy_population(data_configuration) -> tuple[AudioChirpletPolicy, ...]:
    return tuple(
        AudioChirpletPolicy(str(policy["name"]), int(rate))
        for policy in data_configuration["config"]["training_policies"]
        for rate in policy["rows_per_second"]
    )


def _reconstruct(model, prepared, execution: str, device: torch.device):
    if execution == "autoembedding":
        values = model.autoembed_basis_rows(prepared.encoder).values
        return prepared.target._replace(
            rows=prepared.target.rows._replace(values=values)
        ), values.new_zeros(())
    encoder_prepared = model.encoder.prepare(prepared.encoder)
    encoded = model.encoder.forward_prepared(
        encoder_prepared,
        model.encoder.backbone.allocate_execution_workspace(
            row_capacity=encoder_prepared.packed.values.shape[0],
            device=device,
        ),
    )
    metadata = model.encoder.decode_program(encoded.encoding)
    decoder_packet = audio_chirplet_decoder_packet_from_metadata(metadata)
    decoder_prepared = model.decoder.prepare(
        encoded.encoding,
        decoder_packet,
    )
    decoded = model.decoder.forward_prepared(
        decoder_prepared,
        model.decoder.backbone.allocate_execution_workspace(
            row_capacity=decoder_prepared.packed.values.shape[0],
            device=device,
        ),
    )
    return audio_chirplet_documents_from_decoded_metadata(
        prepared.target,
        metadata,
        decoded.values,
    ), encoded.encoding.metadata_rvq_fit_loss


def _training_step(model, optimizer, data_module, prepared, execution, device):
    optimizer.zero_grad(set_to_none=True)
    reconstruction, metadata_fit = _reconstruct(
        model,
        prepared,
        execution,
        device,
    )
    relation = measure_task_policy_outputs(
        data_module.metric_program,
        prepared.target,
        (
            TaskPolicyOutput(
                policy_name=prepared.policy.name,
                rate=prepared.policy.rows_per_second,
                reconstruction=reconstruction,
            ),
        ),
    )[0].relation
    objective = task_metric_loss(
        relation,
        table="document",
        metric="coefficient_union_mse",
    ) + metadata_fit
    objective.backward()
    optimizer.step()
    return objective, relation


def _telemetry_record(step, presented, started, policy, objective, relation):
    document = relation.tables[0]
    columns = document.metric_columns.detach().float()
    return {
        "step": step,
        "training_seconds": time.perf_counter() - started,
        "presented_documents": presented,
        "policy": policy.name,
        "rows_per_second": policy.rows_per_second,
        "objective": float(objective.detach()),
        "task_columns": {
            name: {
                "mean": float(columns[:, index].mean()),
                "variance": float(columns[:, index].var(unbiased=False)),
            }
            for index, name in enumerate(document.metric_names)
        },
        "numerically_finite": bool(torch.isfinite(objective)),
    }


def train(configuration_path: str | Path) -> Path:
    configuration = load_configuration(Path(configuration_path))
    model_values = complete_model_configuration(configuration["model"])
    training = configuration["training"]
    execution = str(training["basis_execution"])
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
        if execution == "autoembedding"
        else tuple(model.parameters())
    )
    optimizer_values = training["basis_optimizer"]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(optimizer_values["learning_rate"]),
        betas=tuple(float(value) for value in optimizer_values["betas"]),
        weight_decay=float(optimizer_values["weight_decay"]),
    )
    policies = _policy_population(data_configuration)
    microbatch = int(training["physical_microbatch"])
    sample_key = int(training["sample_key_start"])
    maximum_seconds = float(training["maximum_training_seconds"])
    telemetry_every_policy_cycles = int(
        training["telemetry_every_policy_cycles"]
    )
    checkpoint_directory = ROOT / str(configuration["checkpoint"]["directory"])
    telemetry_path = ROOT / str(configuration["telemetry"]["path"])
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    step = 0
    presented = 0
    saved_middle = False
    policy_cycle_records = []
    _save_checkpoint(
        checkpoint_directory / "initial.pt",
        model,
        optimizer,
        configuration,
        execution=execution,
        step=0,
        training_seconds=0.0,
        presented_documents=0,
    )
    with telemetry_path.open("w") as telemetry:
        while True:
            elapsed = time.perf_counter() - started
            if elapsed >= maximum_seconds:
                break
            policy = policies[step % len(policies)]
            sample_ids = tuple(range(sample_key, sample_key + microbatch))
            sample_key += microbatch
            prepared = data_module.prepare(sample_ids, policy)
            objective, relation = _training_step(
                model,
                optimizer,
                data_module,
                prepared,
                execution,
                device,
            )
            step += 1
            presented += microbatch
            policy_cycle_records.append(
                _telemetry_record(
                    step,
                    presented,
                    started,
                    policy,
                    objective,
                    relation,
                )
            )
            if step % len(policies) == 0:
                policy_cycle = step // len(policies)
                if policy_cycle % telemetry_every_policy_cycles == 0:
                    for record in policy_cycle_records:
                        telemetry.write(json.dumps(record) + "\n")
                    telemetry.flush()
                policy_cycle_records.clear()
            elapsed = time.perf_counter() - started
            if not saved_middle and elapsed >= maximum_seconds * 0.5:
                _save_checkpoint(
                    checkpoint_directory / "middle.pt",
                    model,
                    optimizer,
                    configuration,
                    execution=execution,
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
        execution=execution,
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
