"""Checkpoint evaluation through one selected task-basis metric program."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch

from codec.audio_chirplet_artifacts import (
    CudaAudioChirpletArtifactPublisher,
    consume_audio_chirplet_artifacts,
)
from codec.task_basis_experiment import (
    DTYPES,
    build_task_basis_codec,
    complete_checkpoint_model_configuration,
    load_configuration,
)
from codec.task_basis_evaluation import (
    TaskPolicyOutput,
    measure_task_policy_outputs,
    serialize_task_metric_relation,
)
from src.data.audio_chirplet import (
    AudioChirpletPolicy,
    audio_chirplet_decoder_packet_from_metadata,
    audio_chirplet_documents_from_decoded_metadata,
    synthesize_audio_chirplets,
)
from src.data.audio_chirplet_autoencoding import (
    open_audio_chirplet_autoencoding_data_module,
)
from src.data.audio_waveform_relation import (
    measure_audio_waveform_synthesis_relation,
)


CHECKPOINT_FORMAT = "sit_task_basis_training_v1_h_rank_literal_program"
REPORT_FORMAT = "sit_task_basis_evaluation_v1"
ROOT = Path(__file__).resolve().parents[1]


def _reconstructed_documents(
    model,
    prepared,
    execution: str,
):
    if execution == "autoembedding":
        values = model.autoembed_basis_rows(prepared.encoder).values
        return prepared.target._replace(
            rows=prepared.target.rows._replace(values=values)
        ), None
    encoder_prepared = model.encoder.prepare(prepared.encoder)
    encoder_workspace = model.encoder.backbone.allocate_execution_workspace(
        row_capacity=encoder_prepared.packed.values.shape[0],
        device=encoder_prepared.packed.values.device,
    )
    encoded = model.encoder.forward_prepared(
        encoder_prepared,
        encoder_workspace,
    )
    metadata = model.encoder.decode_program(encoded.encoding)
    decoder = audio_chirplet_decoder_packet_from_metadata(metadata)
    decoder_prepared = model.decoder.prepare(encoded.encoding, decoder)
    decoder_workspace = model.decoder.backbone.allocate_execution_workspace(
        row_capacity=decoder_prepared.packed.values.shape[0],
        device=decoder_prepared.packed.values.device,
    )
    decoded = model.decoder.forward_prepared(
        decoder_prepared,
        decoder_workspace,
    )
    return audio_chirplet_documents_from_decoded_metadata(
        prepared.target,
        metadata,
        decoded.values,
    ), metadata


def _waveform_relation_report(relation) -> dict[str, object]:
    columns = relation.metric_columns.detach().to(torch.float64).cpu()
    return {
        "axes": {"sample_ids": relation.sample_ids.detach().cpu().tolist()},
        "columns": {
            name: columns[:, index].tolist()
            for index, name in enumerate(relation.metric_names)
        },
        "distributions": {
            name: {
                "mean": float(columns[:, index].mean()),
                "variance": float(columns[:, index].var(unbiased=False)),
                "minimum": float(columns[:, index].min()),
                "maximum": float(columns[:, index].max()),
            }
            for index, name in enumerate(relation.metric_names)
        },
    }


def _metadata_recovery(prepared, decoded_metadata) -> dict[str, object] | None:
    if decoded_metadata is None:
        return None
    expected = prepared.encoder.metadata_rvq_values
    exact = expected.eq(decoded_metadata.values)
    return {
        "row_count": expected.shape[0],
        "exact_row_count": int(exact.all(1).sum()),
        "scalar_count": expected.numel(),
        "exact_scalar_count": int(exact.sum()),
    }


def _evaluate_policy(
    model,
    data_module,
    sample_ids: tuple[int, ...],
    policy: AudioChirpletPolicy,
    execution: str,
    publisher: CudaAudioChirpletArtifactPublisher,
    output_directory: Path,
    representative_sample_ids: tuple[int, ...],
) -> dict[str, object]:
    prepared = data_module.prepare(sample_ids, policy)
    reconstruction, decoded_metadata = _reconstructed_documents(
        model,
        prepared,
        execution,
    )
    task_relation = measure_task_policy_outputs(
        data_module.metric_program,
        prepared.target,
        (
            TaskPolicyOutput(
                policy_name=policy.name,
                rate=policy.rows_per_second,
                reconstruction=reconstruction,
            ),
        ),
    )[0].relation
    reconstructed_waveforms = synthesize_audio_chirplets(reconstruction)
    waveform_relation = measure_audio_waveform_synthesis_relation(
        prepared.waveforms,
        reconstructed_waveforms,
    )
    arrival = publisher.publish(
        prepared.waveforms,
        reconstructed_waveforms,
        task_relation,
        policy_name=policy.name,
        rate=policy.rows_per_second,
        representative_sample_ids=representative_sample_ids,
    )
    return {
        "policy": policy.name,
        "rows_per_second": policy.rows_per_second,
        "task_relation": serialize_task_metric_relation(task_relation),
        "secondary_synthesis_relation": _waveform_relation_report(
            waveform_relation
        ),
        "metadata_recovery": _metadata_recovery(prepared, decoded_metadata),
        "artifacts": (
            {}
            if arrival is None
            else consume_audio_chirplet_artifacts(
                arrival,
                output_directory / "audio",
            )
        ),
    }


def evaluate_checkpoint_envelope(
    path: Path,
    envelope: Mapping[str, object],
    *,
    device_name: str,
    evaluation_overrides: Mapping[str, object] | None = None,
    output_suffix: str | None = None,
) -> Path:
    """Measure every configured on-policy rate and publish audio evidence."""

    configuration = envelope["configuration"]
    model_values = complete_checkpoint_model_configuration(configuration)
    evaluation = dict(configuration["evaluation"])
    if evaluation_overrides is not None:
        evaluation.update(evaluation_overrides)
    data_path = str(
        evaluation.get(
            "data_configuration",
            configuration["data"]["configuration"],
        )
    )
    data_configuration = load_configuration(ROOT / data_path)
    sample_ids = tuple(int(value) for value in evaluation["sample_keys"])
    representative_sample_ids = tuple(
        int(value) for value in evaluation["representative_sample_keys"]
    )
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    dtype = DTYPES[str(model_values["dtype"])]
    data_module = open_audio_chirplet_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=data_configuration,
        device=device,
    )
    model = build_task_basis_codec(model_values, device=device, dtype=dtype)
    if envelope["model_state_scope"] == "basis_embedding_unembedding":
        model.encoder.basis_row_embedding.load_state_dict(
            envelope["model_state"]["embedding"],
            strict=True,
        )
        model.decoder.basis_row_unembedding.load_state_dict(
            envelope["model_state"]["unembedding"],
            strict=True,
        )
    else:
        model.load_state_dict(envelope["model_state"], strict=True)
    model.eval()
    execution = str(configuration["training"]["basis_execution"])
    output_name = path.stem if output_suffix is None else f"{path.stem}_{output_suffix}"
    output_directory = (
        ROOT / str(evaluation["output_directory"]) / output_name
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    artifact_publisher = CudaAudioChirpletArtifactPublisher(device)
    policies = tuple(
        AudioChirpletPolicy(str(values["name"]), int(rate))
        for values in data_configuration["config"]["training_policies"]
        for rate in values["rows_per_second"]
    )
    with torch.no_grad():
        reports = tuple(
            _evaluate_policy(
                model,
                data_module,
                sample_ids,
                policy,
                execution,
                artifact_publisher,
                output_directory,
                representative_sample_ids,
            )
            for policy in policies
        )
    report_path = output_directory / "eval.json"
    report_path.write_text(
        json.dumps(
            {
                "format": REPORT_FORMAT,
                "checkpoint_format": envelope["format"],
                "checkpoint": str(path),
                "training_state": envelope["training_state"],
                "basis_execution": execution,
                "sample_ids": list(sample_ids),
                "duration_seconds": list(data_module.durations_seconds),
                "outputs": reports,
            },
            indent=2,
        )
        + "\n"
    )
    return report_path


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device_name: str,
    evaluation_overrides: Mapping[str, object] | None = None,
    output_suffix: str | None = None,
) -> Path:
    path = Path(checkpoint_path).expanduser().resolve()
    envelope = torch.load(path, map_location="cpu", weights_only=False)
    if envelope["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint {path}")
    return evaluate_checkpoint_envelope(
        path,
        envelope,
        device_name=device_name,
        evaluation_overrides=evaluation_overrides,
        output_suffix=output_suffix,
    )


__all__ = [
    "CHECKPOINT_FORMAT",
    "evaluate_checkpoint",
    "evaluate_checkpoint_envelope",
]
