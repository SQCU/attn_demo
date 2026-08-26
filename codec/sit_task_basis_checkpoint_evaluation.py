"""Checkpoint evaluation through one selected task-basis metric functional."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch

from codec.task_basis_experiment import (
    DTYPES,
    build_task_basis_codec,
    complete_checkpoint_model_configuration,
    load_configuration,
)
from codec.task_basis_evaluation import (
    TaskPolicyOutput,
    append_task_sequence_rate_relation,
    concatenate_task_metric_relations,
    measure_task_policy_outputs,
    retain_task_metric_relation,
    serialize_task_metric_relation,
)
from codec.task_basis_formats import (
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_EVALUATION_FORMAT,
)
from src.data.basis_rows import BasisRejectionPolicy
from codec.task_basis_evaluation_operations import (
    TaskBasisSecondaryRelation,
    consume_task_basis_artifacts,
    interpret_task_basis_output,
    model_free_task_basis_relation,
    publish_task_basis_artifacts,
    task_basis_evaluation_context,
    task_basis_secondary_relation,
)
from src.data.task_basis_autoencoding import (
    open_task_basis_source,
    prepare_task_basis_autoencoding,
    task_basis_source_metrics,
)
from src.dnn.modules.task_basis_operations import (
    autoencode_task_basis,
    autoembed_task_basis_rows,
)


CHECKPOINT_FORMAT = TASK_BASIS_CHECKPOINT_FORMAT
REPORT_FORMAT = TASK_BASIS_EVALUATION_FORMAT
ROOT = Path(__file__).resolve().parents[1]


def _autoencoding(model, prepared):
    return autoencode_task_basis(model, prepared.encoder)


def _secondary_relation_report(relation) -> dict[str, object]:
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


def _concatenate_secondary_relations(
    relations: list[TaskBasisSecondaryRelation],
) -> TaskBasisSecondaryRelation:
    return TaskBasisSecondaryRelation(
        sample_ids=torch.cat(tuple(item.sample_ids for item in relations)),
        metric_names=relations[0].metric_names,
        metric_columns=torch.cat(
            tuple(item.metric_columns for item in relations)
        ),
    )


def _evaluate_policy(
    model,
    source,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: tuple[int, ...],
    policy: BasisRejectionPolicy,
    output_directory: Path,
    representative_sample_ids: tuple[int, ...],
    artifact_configuration: Mapping[str, object],
) -> dict[str, object]:
    task_relations = []
    autoembedding_relations = []
    secondary_relations = []
    autoembedding_secondary_relations = []
    artifact_receipts = []
    representative_set = frozenset(representative_sample_ids)
    for sample_id in sample_ids:
        prepared = prepare_task_basis_autoencoding(
            model.basis,
            source,
            model_configuration,
            data_configuration,
            device,
            (sample_id,),
            policy,
        )
        autoencoding = _autoencoding(model, prepared)
        reconstruction_rows = autoencoding.decoder.rows
        autoembedding_rows = autoembed_task_basis_rows(
            model,
            prepared.encoder,
        )
        task_measurement, autoembedding_measurement = measure_task_policy_outputs(
            model.basis,
            prepared,
            (
                TaskPolicyOutput(
                    policy_name=policy.name,
                    policy_coordinates=(
                        policy.critical_epsilon,
                        policy.child_logit_tail_mass,
                    ),
                    reconstruction=reconstruction_rows,
                ),
                TaskPolicyOutput(
                    policy_name=f"{policy.name}_coefficient_autoembedding",
                    policy_coordinates=(
                        policy.critical_epsilon,
                        policy.child_logit_tail_mass,
                    ),
                    reconstruction=autoembedding_rows,
                ),
            ),
        )
        task_relation = append_task_sequence_rate_relation(
            task_measurement.relation,
            prepared.encoder,
            autoencoding.encoder.encoding,
            reconstruction_rows,
        )
        autoembedding_relation = autoembedding_measurement.relation
        interpretation = interpret_task_basis_output(
            model.basis,
            model_configuration,
            prepared,
            reconstruction_rows,
        )
        autoembedding_interpretation = interpret_task_basis_output(
            model.basis,
            model_configuration,
            prepared,
            autoembedding_rows,
        )
        if sample_id in representative_set:
            autoembedding_policy = policy._replace(
                name=f"{policy.name}_coefficient_autoembedding"
            )
            for operands in (
                (reconstruction_rows, interpretation, task_relation, policy),
                (
                    autoembedding_rows,
                    autoembedding_interpretation,
                    autoembedding_relation,
                    autoembedding_policy,
                ),
            ):
                arrival = publish_task_basis_artifacts(
                    model.basis,
                    device,
                    prepared,
                    operands[0],
                    operands[1],
                    operands[2],
                    operands[3],
                    (sample_id,),
                    artifact_configuration,
                )
                if arrival is not None:
                    artifact_receipts.append(
                        consume_task_basis_artifacts(
                            model.basis,
                            arrival,
                            str(output_directory / "artifacts"),
                        )
                    )
        task_relations.append(retain_task_metric_relation(task_relation))
        autoembedding_relations.append(
            retain_task_metric_relation(autoembedding_relation)
        )
        secondary = task_basis_secondary_relation(interpretation)
        if secondary is not None:
            secondary_relations.append(
                TaskBasisSecondaryRelation(
                    sample_ids=secondary.sample_ids.detach().to("cpu"),
                    metric_names=secondary.metric_names,
                    metric_columns=(
                        secondary.metric_columns.detach().to("cpu")
                    ),
                )
            )
        autoembedding_secondary = task_basis_secondary_relation(
            autoembedding_interpretation
        )
        if autoembedding_secondary is not None:
            autoembedding_secondary_relations.append(
                TaskBasisSecondaryRelation(
                    sample_ids=autoembedding_secondary.sample_ids.detach().to("cpu"),
                    metric_names=autoembedding_secondary.metric_names,
                    metric_columns=(
                        autoembedding_secondary.metric_columns.detach().to("cpu")
                    ),
                )
            )
    task_relation = concatenate_task_metric_relations(task_relations)
    autoembedding_relation = concatenate_task_metric_relations(
        autoembedding_relations
    )
    return {
        "policy": policy.name,
        "intrinsic_critical_epsilon_minimum": (
            policy.intrinsic_critical_epsilon_minimum
        ),
        "critical_epsilon": policy.critical_epsilon,
        "child_logit_tail_mass": policy.child_logit_tail_mass,
        "task_relation": serialize_task_metric_relation(task_relation),
        "coefficient_autoembedding_relation": serialize_task_metric_relation(
            autoembedding_relation
        ),
        "secondary_synthesis_relation": (
            None
            if not secondary_relations
            else _secondary_relation_report(
                _concatenate_secondary_relations(secondary_relations)
            )
        ),
        "coefficient_autoembedding_secondary_synthesis_relation": (
            None
            if not autoembedding_secondary_relations
            else _secondary_relation_report(
                _concatenate_secondary_relations(
                    autoembedding_secondary_relations
                )
            )
        ),
        "artifacts": artifact_receipts,
    }


def evaluate_checkpoint_envelope(
    path: Path,
    envelope: Mapping[str, object],
    *,
    device_name: str,
    evaluation_overrides: Mapping[str, object] | None = None,
    output_suffix: str | None = None,
) -> Path:
    """Measure every configured on-policy rate in its declared basis."""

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
    model = build_task_basis_codec(model_values, device=device, dtype=dtype)
    model.load_state_dict(envelope["model_state"], strict=True)
    model.eval()
    source = open_task_basis_source(
        basis=model.basis,
        model_configuration=model_values,
        data_configuration=data_configuration,
        device=device,
    )
    output_name = path.stem if output_suffix is None else f"{path.stem}_{output_suffix}"
    output_directory = (
        ROOT / str(evaluation["output_directory"]) / output_name
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    policies = tuple(
        BasisRejectionPolicy(
            str(values["name"]),
            float(values["intrinsic_critical_epsilon_minimum"]),
            float(values["critical_epsilon"]),
            float(values["child_logit_tail_mass"]),
        )
        for values in evaluation["policies"]
    )
    with torch.no_grad():
        model_free = tuple(
            model_free_task_basis_relation(
                model.basis,
                source,
                data_configuration,
                device,
                sample_id,
            )
            for sample_id in sample_ids
        )
        reports = tuple(
            _evaluate_policy(
                model,
                source,
                model_values,
                data_configuration,
                device,
                sample_ids,
                policy,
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
                "basis_execution": "literal_metadata_coefficient_autoencoder",
                "basis": str(model_values["task_basis"]["name"]),
                "interpretation": dict(task_basis_evaluation_context(model.basis)),
                "source_data_relation": (
                    task_basis_source_metrics(model.basis, source)
                ),
                "sample_ids": list(sample_ids),
                "model_free_basis_relation": _secondary_relation_report(
                    _concatenate_secondary_relations(list(model_free))
                ),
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
