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
from codec.repository_paths import repository_reference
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
        "axes": {
            "source_identities": (
                relation.source_identities.detach().cpu().tolist()
            )
        },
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
        source_identities=torch.cat(
            tuple(item.source_identities for item in relations)
        ),
        metric_names=relations[0].metric_names,
        metric_columns=torch.cat(
            tuple(item.metric_columns for item in relations)
        ),
    )


def _evaluate_policy(
    model,
    source,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    source_identities: tuple[int, ...],
    policy: BasisRejectionPolicy,
    output_directory: Path,
    representative_source_identities: tuple[int, ...],
    presentation_configuration: Mapping[str, object],
) -> dict[str, object]:
    task_relations = []
    autoembedding_relations = []
    secondary_relations = []
    autoembedding_secondary_relations = []
    artifact_receipts = []
    representative_set = frozenset(representative_source_identities)
    for source_identity in source_identities:
        prepared = prepare_task_basis_autoencoding(
            model.basis,
            source,
            model_configuration,
            source_configuration,
            device,
            (source_identity,),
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
            autoencoding.encoder,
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
        match source_identity in representative_set:
            case True:
                arrival = publish_task_basis_artifacts(
                    model.basis,
                    device,
                    prepared,
                    reconstruction_rows,
                    interpretation,
                    task_relation,
                    policy,
                    (source_identity,),
                    presentation_configuration,
                )
                match arrival:
                    case None:
                        pass
                    case _:
                        artifact_receipts.append(
                            consume_task_basis_artifacts(
                                model.basis,
                                arrival,
                                str(output_directory / "artifacts"),
                            )
                        )
            case False:
                pass
        task_relations.append(retain_task_metric_relation(task_relation))
        autoembedding_relations.append(
            retain_task_metric_relation(autoembedding_relation)
        )
        secondary = task_basis_secondary_relation(interpretation)
        match secondary:
            case None:
                pass
            case _:
                secondary_relations.append(
                    TaskBasisSecondaryRelation(
                        source_identities=(
                            secondary.source_identities.detach().to("cpu")
                        ),
                        metric_names=secondary.metric_names,
                        metric_columns=(
                            secondary.metric_columns.detach().to("cpu")
                        ),
                    )
                )
        autoembedding_secondary = task_basis_secondary_relation(
            autoembedding_interpretation
        )
        match autoembedding_secondary:
            case None:
                pass
            case _:
                autoembedding_secondary_relations.append(
                    TaskBasisSecondaryRelation(
                        source_identities=(
                            autoembedding_secondary.source_identities.detach().to(
                                "cpu"
                            )
                        ),
                        metric_names=autoembedding_secondary.metric_names,
                        metric_columns=(
                            autoembedding_secondary.metric_columns.detach().to(
                                "cpu"
                            )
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
        "secondary_synthesis_relation": _optional_secondary_relation_report(
            secondary_relations
        ),
        "coefficient_autoembedding_secondary_synthesis_relation": (
            _optional_secondary_relation_report(
                autoembedding_secondary_relations
            )
        ),
        "artifacts": artifact_receipts,
}


def _optional_secondary_relation_report(
    relations: list[TaskBasisSecondaryRelation],
) -> dict[str, object] | None:
    match relations:
        case []:
            return None
        case _:
            return _secondary_relation_report(
                _concatenate_secondary_relations(relations)
            )


def _presentation_source_identities(
    presentation: Mapping[str, object],
    policy: BasisRejectionPolicy,
) -> tuple[int, ...]:
    identities = []
    for values in presentation["cases"]:
        match values:
            case {
                "policy": {
                    "name": str() as name,
                    "critical_epsilon": (float() | int()) as critical_epsilon,
                    "child_logit_tail_mass": (float() | int()) as tail_mass,
                },
                "source_identities": list() as source_identities,
            }:
                match (
                    name == policy.name,
                    float(critical_epsilon) == policy.critical_epsilon,
                    float(tail_mass) == policy.child_logit_tail_mass,
                ):
                    case (True, True, True):
                        identities.extend(int(value) for value in source_identities)
                    case _:
                        pass
            case malformed:
                raise TypeError(f"unsupported presentation case {malformed!r}")
    return tuple(identities)


def evaluate_checkpoint_envelope(
    path: Path,
    envelope: Mapping[str, object],
    configuration: Mapping[str, object],
    *,
    device_name: str,
    output_suffix: str | None = None,
    publish_artifacts: bool = True,
) -> Path:
    """Measure every configured on-policy rate in its declared basis."""

    model_values = complete_checkpoint_model_configuration(
        envelope["configuration"]
    )
    evaluation = configuration["evaluation"]
    dataset_configuration = configuration["dataset"]
    source_configuration = configuration["source"]
    presentation = configuration["presentation"]
    match configuration["population"]["evaluation"]:
        case {"source_identities": list() as source_identities}:
            evaluation_source_identities = tuple(
                int(value) for value in source_identities
            )
        case values:
            raise TypeError(f"unsupported evaluation population {values!r}")
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    dtype = DTYPES[str(model_values["dtype"])]
    model = build_task_basis_codec(model_values, device=device, dtype=dtype)
    model.load_state_dict(envelope["model_state"], strict=True)
    model.eval()
    source = open_task_basis_source(
        basis=model.basis,
        model_configuration=model_values,
        dataset_configuration=dataset_configuration,
        source_configuration=source_configuration,
        device=device,
    )
    match output_suffix:
        case None:
            output_name = path.stem
        case str() as suffix:
            output_name = f"{path.stem}_{suffix}"
    output_directory = (
        ROOT / str(presentation["output_directory"]) / output_name
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        model_free = tuple(
            model_free_task_basis_relation(
                model.basis,
                source,
                source_configuration,
                device,
                source_identity,
            )
            for source_identity in evaluation_source_identities
        )
        reports = []
        for values in evaluation["policies"]:
            match values:
                case {
                    "name": name,
                    "intrinsic_critical_epsilon_minimum": intrinsic_minimum,
                    "critical_epsilon": critical_epsilon,
                    "child_logit_tail_mass": child_logit_tail_mass,
                }:
                    policy = BasisRejectionPolicy(
                        str(name),
                        float(intrinsic_minimum),
                        float(critical_epsilon),
                        float(child_logit_tail_mass),
                    )
                    match publish_artifacts:
                        case True:
                            artifact_source_identities = (
                                _presentation_source_identities(
                                    presentation,
                                    policy,
                                )
                            )
                        case False:
                            artifact_source_identities = ()
                    reports.append(
                        _evaluate_policy(
                            model,
                            source,
                            model_values,
                            source_configuration,
                            device,
                            evaluation_source_identities,
                            policy,
                            output_directory,
                            artifact_source_identities,
                            presentation,
                        )
                    )
                case malformed:
                    raise TypeError(f"unsupported evaluation policy {malformed!r}")
    report_path = output_directory / "eval.json"
    report_path.write_text(
        json.dumps(
            {
                "format": REPORT_FORMAT,
                "checkpoint_format": envelope["format"],
                "checkpoint": repository_reference(path),
                "training_state": envelope["training_state"],
                "basis_execution": "literal_metadata_coefficient_autoencoder",
                "basis": str(model_values["task_basis"]["name"]),
                "interpretation": dict(task_basis_evaluation_context(model.basis)),
                "source_data_relation": (
                    task_basis_source_metrics(model.basis, source)
                ),
                "source_identities": list(evaluation_source_identities),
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
    configuration: Mapping[str, object],
    *,
    device_name: str,
    output_suffix: str | None = None,
    publish_artifacts: bool = True,
) -> Path:
    path = Path(checkpoint_path).expanduser().resolve()
    envelope = torch.load(path, map_location="cpu", weights_only=False)
    match envelope["format"] == CHECKPOINT_FORMAT:
        case True:
            return evaluate_checkpoint_envelope(
                path,
                envelope,
                configuration,
                device_name=device_name,
                output_suffix=output_suffix,
                publish_artifacts=publish_artifacts,
            )
        case False:
            raise ValueError(
                f"unsupported checkpoint format {envelope['format']!r} at {path}"
            )


__all__ = [
    "CHECKPOINT_FORMAT",
    "evaluate_checkpoint",
    "evaluate_checkpoint_envelope",
]
