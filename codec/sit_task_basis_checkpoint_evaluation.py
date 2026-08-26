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
    concatenate_task_metric_relations,
    measure_task_policy_outputs,
    retain_task_metric_relation,
    serialize_task_metric_relation,
)
from src.data.audio_chirplet import (
    AudioChirpletPolicy,
    complete_audio_chirplet_frame_roundtrip,
    synthesize_audio_chirplets,
)
from src.data.audio_chirplet_autoencoding import (
    open_audio_chirplet_autoencoding_data_module,
)
from src.data.audio_waveform_relation import (
    AudioWaveformSynthesisRelation,
    measure_audio_waveform_synthesis_relation,
)


CHECKPOINT_FORMAT = "sit_task_basis_training_v2_exact_chirplet_frame"
REPORT_FORMAT = "sit_task_basis_evaluation_v5_compact_distribution_relation"
ROOT = Path(__file__).resolve().parents[1]


def _reconstructed_values(model, prepared, rows_per_chunk: int):
    scalar_capacity = prepared.target.channel_capacity * 2
    return torch.cat(
        (
            prepared.encoder.values.new_empty(
                (0, scalar_capacity),
                dtype=model.decoder.basis_row_unembedding.weight.dtype,
            ),
        )
        + tuple(
            model.functionals.coefficients.autoembed(
                prepared.encoder.values[begin : begin + rows_per_chunk]
            )[:, :scalar_capacity]
            for begin in range(
                0,
                prepared.encoder.values.shape[0],
                rows_per_chunk,
            )
        )
    )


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


def _distribution(values: torch.Tensor) -> dict[str, object]:
    columns = values.detach().to(torch.float64).cpu()
    return {
        "values": columns.tolist(),
        "mean": float(columns.mean()),
        "variance": float(columns.var(unbiased=False)),
        "minimum": float(columns.min()),
        "maximum": float(columns.max()),
    }


def _evaluate_policy(
    model,
    data_module,
    sample_ids: tuple[int, ...],
    policy: AudioChirpletPolicy,
    publisher: CudaAudioChirpletArtifactPublisher,
    output_directory: Path,
    representative_sample_ids: tuple[int, ...],
    artifact_configuration: Mapping[str, object],
) -> dict[str, object]:
    task_relations = []
    waveform_relations = []
    artifact_receipts = []
    representative_set = frozenset(representative_sample_ids)
    for sample_id in sample_ids:
        prepared = data_module.prepare((sample_id,), policy)
        reconstruction_values = _reconstructed_values(
            model,
            prepared,
            int(
                artifact_configuration[
                    "coefficient_rows_per_evaluation_chunk"
                ]
            ),
        )
        task_relation = measure_task_policy_outputs(
            data_module.metric_functional,
            prepared.target,
            (
                TaskPolicyOutput(
                    policy_name=policy.name,
                    policy_coordinates=(
                        policy.critical_epsilon,
                        policy.child_logit_tail_mass,
                    ),
                    reconstruction=reconstruction_values,
                ),
            ),
        )[0].relation
        reconstructed_waveforms = synthesize_audio_chirplets(
            prepared.target,
            reconstruction_values,
            window_law=data_module.chirplet.window_law,
        )
        waveform_relation = measure_audio_waveform_synthesis_relation(
            prepared.waveforms,
            reconstructed_waveforms,
        )
        if sample_id in representative_set:
            arrival = publisher.publish(
                prepared.waveforms,
                reconstructed_waveforms,
                prepared.target,
                reconstruction_values,
                task_relation,
                policy_name=policy.name,
                critical_epsilon=policy.critical_epsilon,
                child_logit_tail_mass=policy.child_logit_tail_mass,
                representative_sample_ids=(sample_id,),
                coefficient_atlas_frame_count=int(
                    artifact_configuration["coefficient_atlas_frame_count"]
                ),
                coefficient_atlas_size=int(
                    artifact_configuration["coefficient_atlas_size"]
                ),
                coefficient_error_magnification=float(
                    artifact_configuration[
                        "coefficient_error_magnification"
                    ]
                ),
            )
            if arrival is not None:
                artifact_receipts.append(
                    consume_audio_chirplet_artifacts(
                        arrival,
                        output_directory / "audio",
                    )
                )
        task_relations.append(retain_task_metric_relation(task_relation))
        waveform_relations.append(
            AudioWaveformSynthesisRelation(
                sample_ids=waveform_relation.sample_ids.detach().to("cpu"),
                metric_names=waveform_relation.metric_names,
                metric_columns=(
                    waveform_relation.metric_columns.detach().to("cpu")
                ),
            )
        )
    task_relation = concatenate_task_metric_relations(task_relations)
    waveform_relation = AudioWaveformSynthesisRelation(
        sample_ids=torch.cat(tuple(item.sample_ids for item in waveform_relations)),
        metric_names=waveform_relations[0].metric_names,
        metric_columns=torch.cat(
            tuple(item.metric_columns for item in waveform_relations)
        ),
    )
    return {
        "policy": policy.name,
        "critical_epsilon": policy.critical_epsilon,
        "child_logit_tail_mass": policy.child_logit_tail_mass,
        "task_relation": serialize_task_metric_relation(task_relation),
        "secondary_synthesis_relation": _waveform_relation_report(
            waveform_relation
        ),
        "artifacts": {
            "policy": policy.name,
            "critical_epsilon": policy.critical_epsilon,
            "child_logit_tail_mass": policy.child_logit_tail_mass,
            "sample_rate": artifact_receipts[0]["sample_rate"],
            "channel_count": artifact_receipts[0]["channel_count"],
            "representatives": [
                representative
                for receipt in artifact_receipts
                for representative in receipt["representatives"]
            ],
        },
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
    output_name = path.stem if output_suffix is None else f"{path.stem}_{output_suffix}"
    output_directory = (
        ROOT / str(evaluation["output_directory"]) / output_name
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    artifact_publisher = CudaAudioChirpletArtifactPublisher(device)
    policies = tuple(
        AudioChirpletPolicy(
            str(values["name"]),
            float(values["critical_epsilon"]),
            float(values["child_logit_tail_mass"]),
        )
        for values in evaluation["policies"]
    )
    with torch.no_grad():
        model_free = tuple(
            complete_audio_chirplet_frame_roundtrip(
                data_module.sample_waveforms((sample_id,)),
                data_module.chirplet,
            )
            for sample_id in sample_ids
        )
        reports = tuple(
            _evaluate_policy(
                model,
                data_module,
                sample_ids,
                policy,
                artifact_publisher,
                output_directory,
                representative_sample_ids,
                evaluation,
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
                "basis_execution": "standard_coefficient_autoembedding",
                "sample_ids": list(sample_ids),
                "duration_seconds": list(data_module.durations_seconds),
                "model_free_complete_frame": {
                    "waveform_mse": _distribution(
                        torch.cat(tuple(item.waveform_mse for item in model_free))
                    ),
                    "coefficient_roundtrip_mse": _distribution(
                        torch.cat(
                            tuple(item.coefficient_mse for item in model_free)
                        )
                    ),
                    "coefficient_scalar_counts": (
                        torch.cat(
                            tuple(
                                item.coefficient_scalar_counts
                                for item in model_free
                            )
                        ).detach().cpu().tolist()
                    ),
                },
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
