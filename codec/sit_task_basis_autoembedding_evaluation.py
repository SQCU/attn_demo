"""Initial/middle/final evidence for production coefficient autoembedding."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
from pathlib import Path
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer, literal_real
from codec.production_autoembedding_artifacts import (
    ProductionAutoembeddingPanel,
    retain_production_autoembedding_density,
    write_production_autoembedding_grid,
)
from codec.production_autoembedding_contract import (
    dataset_service_runtime_configuration,
    production_autoembedding_contract,
    production_autoembedding_contract_sha256,
    production_autoembedding_member_name,
    production_autoembedding_source_evidence_schema,
)
from codec.repository_paths import repository_reference
from codec.sit_configuration_io import load_configuration
from codec.sit_task_basis_checkpoint_evaluation import (
    CHECKPOINT_FORMAT,
    bound_checkpoint_training_contract,
)
from codec.task_basis_evaluation import (
    TaskMetricRelationArrivalQueue,
    serialize_task_metric_relation,
    task_metric_receipt_table,
)
from codec.task_basis_evidence_receipt import (
    task_basis_artifact_receipt,
)
from codec.task_basis_experiment import (
    DTYPES,
    build_task_basis_codec,
    complete_checkpoint_model_configuration,
)
from codec.task_basis_formats import (
    TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT,
)
from codec.task_basis_presentation import (
    basis_rejection_policy_from_mapping,
    task_basis_member_configuration,
    task_basis_member_presentation,
)
from codec.task_basis_source_operations import (
    conditioned_task_basis_metric_relation,
    consume_task_basis_artifacts,
    interpret_task_basis_output,
    open_task_basis_source,
    prepare_task_basis_source_autoencoding,
    publish_task_basis_evaluation_artifacts,
    task_basis_secondary_relation,
)
from src.data import production_autoembedding_schema as auto_schema
from src.data.production_autoembedding_schema import (
    PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_case_name,
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_operations import (
    production_autoembedding_evidence,
)
from tools.direct_style import write_json_atomic
from tools.retention_context import require_retention_invocation


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_NAMES = ("initial", "middle", "final")


class ProductionAutoembeddingCheckpointInput(NamedTuple):
    checkpoint: str
    path: Path
    size: int
    sha256: str


class PreparedProductionAutoembeddingMember(NamedTuple):
    member: TaskBasisSourceMember
    source_identity: int
    prepared: object


class ProductionAutoembeddingTrainingPoint(NamedTuple):
    step: int
    training_seconds: float


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            block = source.read(1024 * 1024)
            match block:
                case b"":
                    return digest.hexdigest()
                case _:
                    digest.update(block)


def _checkpoint_inputs(
    checkpoints: Mapping[str, Path],
) -> tuple[ProductionAutoembeddingCheckpointInput, ...]:
    match tuple(checkpoints):
        case ("initial", "middle", "final"):
            pass
        case malformed:
            raise ValueError(
                "production autoembedding checkpoints are not ordered "
                f"initial/middle/final: {malformed!r}"
            )
    retained = tuple(
        ProductionAutoembeddingCheckpointInput(
            checkpoint=name,
            path=path.expanduser().resolve(),
            size=path.expanduser().resolve().stat().st_size,
            sha256=_sha256_path(path.expanduser().resolve()),
        )
        for name, path in checkpoints.items()
    )
    match (
        len({checkpoint.path for checkpoint in retained}) == len(retained),
        len({checkpoint.sha256 for checkpoint in retained}) == len(retained),
    ):
        case (True, True):
            return retained
        case uniqueness:
            raise ValueError(
                "production-autoembedding checkpoints must have distinct "
                f"paths and byte digests: {uniqueness!r}"
            )


def _ordered_training_point(
    checkpoint: str,
    training_state: object,
    previous: ProductionAutoembeddingTrainingPoint | None,
) -> ProductionAutoembeddingTrainingPoint:
    match training_state:
        case {
            "step": step_value,
            "training_seconds": training_seconds_value,
        }:
            point = ProductionAutoembeddingTrainingPoint(
                literal_integer(step_value, "checkpoint training step"),
                literal_real(
                    training_seconds_value,
                    "checkpoint training seconds",
                ),
            )
        case malformed:
            raise TypeError(
                f"checkpoint {checkpoint!r} training_state is malformed: "
                f"{malformed!r}"
            )
    match (
        checkpoint,
        previous,
        math.isfinite(point.training_seconds),
    ):
        case ("initial", None, True):
            admissible = (
                point.step == 0 and point.training_seconds == 0.0
            )
        case (
            "middle",
            ProductionAutoembeddingTrainingPoint() as preceding,
            True,
        ):
            admissible = (
                point.step > preceding.step
                and point.training_seconds > preceding.training_seconds
            )
        case (
            "final",
            ProductionAutoembeddingTrainingPoint() as preceding,
            True,
        ):
            admissible = (
                point.step >= preceding.step
                and point.training_seconds > preceding.training_seconds
            )
        case malformed:
            raise ValueError(
                "production-autoembedding training-state order is malformed: "
                f"{malformed!r}"
            )
    match admissible:
        case True:
            return point
        case False:
            raise ValueError(
                "production-autoembedding training states must begin at "
                "step/time zero, advance at middle, and then increase in "
                "wallclock without step regression: "
                f"{previous!r} -> {point!r}"
            )


def _prepared_members(
    runtime_configuration: Mapping[str, object],
    autoembedding_contract: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
) -> tuple[PreparedProductionAutoembeddingMember, ...]:
    members = task_basis_source_members_from_mapping(runtime_configuration)
    match autoembedding_contract:
        case {
            "representatives": Mapping() as representatives,
            "policy": Mapping() as policy_values,
        }:
            policy = basis_rejection_policy_from_mapping(policy_values)
        case malformed:
            raise TypeError(
                "production autoembedding contract is malformed: "
                f"{malformed!r}"
            )
    match {member.name for member in members} == set(representatives):
        case True:
            pass
        case False:
            raise ValueError("production autoembedding member count shifted")
    prepared = []
    for member in members:
        match representatives[member.name]:
            case {
                "source_identity": source_identity_value,
            }:
                source_identity = literal_integer(
                    source_identity_value,
                    "production-autoembedding source identity",
                )
            case malformed:
                raise TypeError(
                    "production autoembedding member contract is malformed: "
                    f"{malformed!r}"
                )
        source = open_task_basis_source(
            member.source_case,
            model_configuration=model_configuration,
            dataset_configuration=member.dataset_configuration,
            source_configuration=member.source_configuration,
            device=device,
        )
        prepared.append(
            PreparedProductionAutoembeddingMember(
                member=member,
                source_identity=source_identity,
                prepared=prepare_task_basis_source_autoencoding(
                    member.source_case,
                    source,
                    model_configuration,
                    member.source_configuration,
                    device,
                    (source_identity,),
                    policy,
                    member.coefficient_preconditioning,
                ),
            )
        )
    return tuple(prepared)


def _checkpoint_input_mapping(
    checkpoint: ProductionAutoembeddingCheckpointInput,
) -> dict[str, object]:
    return {
        "checkpoint": checkpoint.checkpoint,
        "path": repository_reference(checkpoint.path),
        "size": checkpoint.size,
        "sha256": checkpoint.sha256,
    }


def _source_observation(
    serialized_relation: Mapping[str, object],
    task_relation: Mapping[str, object],
    secondary_relation: Mapping[str, object],
    artifacts: Mapping[str, object],
    density: torch.Tensor,
    *,
    density_name: str,
    density_bin_count: int,
    density_minimum: float,
    density_maximum: float,
) -> dict[str, object]:
    return {
        "serialized_coefficient_relation": dict(serialized_relation),
        "task_relation": dict(task_relation),
        "secondary_synthesis_relation": dict(secondary_relation),
        "artifacts": dict(artifacts),
        "density": {
            "name": density_name,
            "coefficient_normalization": (
                auto_schema.PRODUCTION_AUTOEMBEDDING_NORMALIZATION_LAW
            ),
            "projection_families": list(
                PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES
            ),
            "axis_order": [
                "projection_family",
                "normalized_target_bin",
                "normalized_output_bin",
            ],
            "bin_count": density_bin_count,
            "minimum": density_minimum,
            "maximum": density_maximum,
            "counts": density[0].tolist(),
        },
    }


def _serialized_task_metric_relation(
    device: torch.device,
    relation,
) -> dict[str, object]:
    arrivals = TaskMetricRelationArrivalQueue(device)
    arrivals.publish(relation)
    match arrivals.finish():
        case (receipt,):
            return serialize_task_metric_relation(receipt)
        case malformed:
            raise RuntimeError(
                "production autoembedding metric arrival is not singular: "
                f"{malformed!r}"
            )


def _serialized_secondary_relation(
    device: torch.device,
    relation,
) -> dict[str, object]:
    return _serialized_task_metric_relation(device, relation)


def _serialized_metric_mean(
    relation: Mapping[str, object],
    table_name: str,
    metric_name: str,
) -> float:
    """Select one retained distribution mean by its literal table and metric."""

    match relation:
        case {"tables": list() as tables}:
            pass
        case malformed:
            raise TypeError(
                f"serialized metric relation is malformed: {malformed!r}"
            )
    retained = []
    for table in tables:
        match table:
            case {
                "name": str() as retained_table,
                "distributions": Mapping() as distributions,
            }:
                pass
            case malformed:
                raise TypeError(
                    f"serialized metric table is malformed: {malformed!r}"
                )
        match retained_table == table_name:
            case True:
                match distributions[metric_name]:
                    case {"mean": mean_value}:
                        retained.append(
                            literal_real(
                                mean_value,
                                "serialized metric distribution mean",
                            )
                        )
                    case malformed:
                        raise TypeError(
                            "serialized metric distribution is malformed: "
                            f"{table_name!r}/{metric_name!r}: {malformed!r}"
                        )
            case False:
                pass
    match tuple(retained):
        case (mean,):
            return mean
        case malformed:
            raise ValueError(
                "serialized metric relation does not contain one exact "
                f"{table_name!r}/{metric_name!r} mean: {malformed!r}"
            )


def _source_artifact_inventory(
    output: Path,
    references: tuple[Path, ...],
) -> list[dict[str, object]]:
    artifact_root = output / "artifacts"
    match artifact_root.is_dir(), artifact_root.is_symlink():
        case True, False:
            pass
        case malformed:
            raise FileNotFoundError(
                "production autoembedding source artifact root is absent or "
                f"not ordinary: {malformed!r}"
            )
    receipt_paths = tuple(ROOT / reference for reference in references)
    actual_paths = []
    for path in sorted(artifact_root.rglob("*")):
        match path.is_file(), path.is_symlink():
            case True, False:
                actual_paths.append(path)
            case False, False:
                pass
            case malformed:
                raise ValueError(
                    "production autoembedding source artifact is not an "
                    f"ordinary file or directory: {path}: {malformed!r}"
                )
    match receipt_paths:
        case ():
            raise ValueError(
                "source-owned artifact receipts contain no paths"
            )
        case _:
            pass
    match (
        len(set(receipt_paths)) == len(receipt_paths),
        tuple(sorted(receipt_paths)) == tuple(actual_paths),
        all(path.is_relative_to(artifact_root) for path in receipt_paths),
    ):
        case (True, True, True):
            return [
                {
                    "path": repository_reference(path),
                    "size": path.stat().st_size,
                    "sha256": _sha256_path(path),
                }
                for path in receipt_paths
            ]
        case malformed:
            raise ValueError(
                "source-owned artifact receipts are duplicated, "
                f"outside the mapping, or incomplete: {malformed!r}"
            )


def _checkpoint_observation(
    checkpoint: ProductionAutoembeddingCheckpointInput,
    training_state: object,
    source_observations: Mapping[str, object],
) -> dict[str, object]:
    return {
        "checkpoint": checkpoint.checkpoint,
        "checkpoint_sha256": checkpoint.sha256,
        "training_state": training_state,
        "source_observations": dict(source_observations),
    }


def _member_mapping(
    prepared: PreparedProductionAutoembeddingMember,
) -> dict[str, object]:
    return {
        "source_case": task_basis_source_case_name(
            prepared.member.source_case
        ),
        "source_identity": prepared.source_identity,
    }


def evaluate_production_autoembedding_series(
    configuration_path: str | Path,
    checkpoints: Mapping[str, Path],
    output_directory: str | Path,
    *,
    device_name: str,
) -> Path:
    """Evaluate one shared affine pair on separate ragged source documents."""

    require_retention_invocation()
    configuration_file = Path(configuration_path).expanduser().resolve()
    training_configuration = load_configuration(configuration_file)
    match training_configuration:
        case {
            "production_autoembedding": {
                "runtime_deployment": str() as deployment_reference,
            }
        }:
            pass
        case malformed:
            raise TypeError(
                "production autoembedding input provenance is absent: "
                f"{malformed!r}"
            )
    deployment_configuration = load_configuration(ROOT / deployment_reference)
    runtime_configuration = dataset_service_runtime_configuration(
        training_configuration,
        deployment_configuration,
    )
    physical_row_capacity = literal_integer(
        training_configuration["execution"][
            "task_basis_document_continuation"
        ]["physical_row_capacity"],
        "production-autoembedding physical row capacity",
    )
    autoembedding_contract = production_autoembedding_contract(
        training_configuration,
        deployment_reference,
        deployment_configuration,
    )
    autoembedding_contract_digest = (
        production_autoembedding_contract_sha256(autoembedding_contract)
    )
    input_relation = str(autoembedding_contract["input_relation"])
    policy_step = literal_integer(
        autoembedding_contract["policy_step"],
        "production-autoembedding policy step",
    )
    output = Path(output_directory).expanduser().resolve()
    expected_output = (
        ROOT
        / str(training_configuration["presentation"]["output_directory"])
        / "production_autoembedding"
    ).resolve()
    match output == expected_output:
        case True:
            pass
        case False:
            raise ValueError(
                "production autoembedding output does not equal its configured "
                f"presentation mapping: {output} != {expected_output}"
            )
    match output.exists(), output.is_symlink(), output.is_dir():
        case False, False, False:
            output.mkdir(parents=True)
        case True, False, True:
            match tuple(output.iterdir()):
                case ():
                    pass
                case retained:
                    raise FileExistsError(
                        "production autoembedding output mapping is already "
                        f"occupied: {retained!r}"
                    )
        case malformed:
            raise FileExistsError(
                "production autoembedding output mapping is not an ordinary "
                f"directory: {malformed!r}"
            )
    manifest_path = output / "production_autoembedding_series.json"
    figure_path = output / "production_autoembedding_series.png"
    retained_checkpoints = _checkpoint_inputs(checkpoints)
    write_json_atomic(
        manifest_path,
        {
            "schema": TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT,
            "status": "incomplete",
            "training_configuration": repository_reference(
                configuration_file
            ),
            "checkpoint_inputs": [
                _checkpoint_input_mapping(checkpoint)
                for checkpoint in retained_checkpoints
            ],
        },
        indent=2,
    )

    device = torch.device(device_name)
    torch.cuda.set_device(device)
    first_envelope = torch.load(
        retained_checkpoints[0].path,
        map_location="cpu",
        weights_only=False,
    )
    match first_envelope["format"] == CHECKPOINT_FORMAT:
        case True:
            pass
        case False:
            raise ValueError(
                "initial production-autoembedding checkpoint has unsupported "
                f"format {first_envelope['format']!r}"
            )
    retained_training_contract = bound_checkpoint_training_contract(
        first_envelope,
        training_configuration,
    )
    model_configuration = complete_checkpoint_model_configuration(
        retained_training_contract
    )
    model = build_task_basis_codec(
        model_configuration,
        device=device,
        dtype=DTYPES[str(model_configuration["dtype"])],
    )
    prepared_members = _prepared_members(
        runtime_configuration,
        autoembedding_contract,
        model_configuration,
        device,
    )
    checkpoint_observations = []
    source_artifact_references = []
    panels = []
    training_contract_digest = str(
        first_envelope["training_contract_sha256"]
    )
    envelopes = [first_envelope, None, None]
    del first_envelope
    previous_training_point = None
    for checkpoint_ordinal, checkpoint in enumerate(retained_checkpoints):
        match envelopes[checkpoint_ordinal]:
            case Mapping() as retained_envelope:
                envelope = retained_envelope
            case None:
                envelope = torch.load(
                    checkpoint.path,
                    map_location="cpu",
                    weights_only=False,
                )
        envelopes[checkpoint_ordinal] = None
        match envelope["format"] == CHECKPOINT_FORMAT:
            case True:
                pass
            case False:
                raise ValueError(
                    f"unsupported checkpoint format at {checkpoint.path}: "
                    f"{envelope['format']!r}"
                )
        bound_checkpoint_training_contract(
            envelope,
            training_configuration,
        )
        digest = str(envelope["training_contract_sha256"])
        match digest == training_contract_digest:
            case True:
                pass
            case False:
                raise ValueError(
                    "production autoembedding checkpoint contracts differ: "
                    f"{digest!r} != {training_contract_digest!r}"
                )
        previous_training_point = _ordered_training_point(
            checkpoint.checkpoint,
            envelope["training_state"],
            previous_training_point,
        )
        model.load_state_dict(envelope["model_state"], strict=True)
        model.eval()
        with torch.no_grad():
            source_observations = {}
            for prepared_member in prepared_members:
                packet = prepared_member.prepared.encoder
                source_case_name = task_basis_source_case_name(
                    prepared_member.member.source_case
                )
                evidence_schema = (
                    production_autoembedding_source_evidence_schema(
                        source_case_name
                    )
                )
                source_identities = packet.rows.document_ids.new_tensor(
                    (prepared_member.source_identity,)
                )
                evidence = production_autoembedding_evidence(
                    model,
                    source_identities,
                    packet,
                    row_capacity=physical_row_capacity,
                )
                task_relation = conditioned_task_basis_metric_relation(
                    prepared_member.member.source_case,
                    prepared_member.prepared,
                    evidence.rows,
                )
                interpretation = interpret_task_basis_output(
                    prepared_member.member.source_case,
                    task_basis_member_configuration(
                        runtime_configuration["evaluation"],
                        prepared_member.member.name,
                        "production autoembedding evaluation",
                    ),
                    prepared_member.prepared,
                    evidence.rows,
                    prepared_member.prepared.target.geometry,
                )
                secondary_relation = task_basis_secondary_relation(
                    prepared_member.member.source_case,
                    interpretation,
                )
                artifact_arrival = publish_task_basis_evaluation_artifacts(
                    prepared_member.member.source_case,
                    device,
                    prepared_member.prepared,
                    evidence.rows,
                    interpretation,
                    task_relation,
                    prepared_member.prepared.policy,
                    (prepared_member.source_identity,),
                    task_basis_member_presentation(
                        runtime_configuration["presentation"],
                        prepared_member.member.name,
                    ),
                )
                match artifact_arrival:
                    case None:
                        raise RuntimeError(
                            "production autoembedding source artifact "
                            f"publication was empty for "
                            f"{prepared_member.member.name!r}"
                        )
                    case retained_arrival:
                        artifact_receipt = consume_task_basis_artifacts(
                            prepared_member.member.source_case,
                            retained_arrival,
                            str(
                                output
                                / "artifacts"
                                / checkpoint.checkpoint
                                / production_autoembedding_member_name(
                                    prepared_member.member.name
                                )
                            ),
                        )
                        artifact_receipt = {
                            **artifact_receipt,
                            "publication_case": "production_autoembedding",
                        }
                retained_artifact_receipt = task_basis_artifact_receipt(
                    artifact_receipt,
                    Path(repository_reference(output / "artifacts")),
                )
                match (
                    retained_artifact_receipt.source_case == source_case_name,
                    retained_artifact_receipt.artifact_case
                    == evidence_schema.artifact_case,
                    retained_artifact_receipt.publication_case
                    == "production_autoembedding",
                    retained_artifact_receipt.policy_name
                    == prepared_member.prepared.policy.name,
                    retained_artifact_receipt.critical_epsilon
                    == prepared_member.prepared.policy.critical_epsilon,
                    retained_artifact_receipt.child_logit_tail_mass
                    == prepared_member.prepared.policy.child_logit_tail_mass,
                    retained_artifact_receipt.source_identities
                    == (prepared_member.source_identity,),
                ):
                    case (True, True, True, True, True, True, True):
                        pass
                    case malformed:
                        raise ValueError(
                            "production autoembedding artifact receipt is not "
                            f"source/policy bound: {malformed!r}"
                        )
                source_artifact_references.extend(
                    retained_artifact_receipt.paths
                )
                relation_arrivals = TaskMetricRelationArrivalQueue(device)
                relation_arrivals.publish(evidence.relation)
                match relation_arrivals.finish():
                    case (relation_receipt,):
                        serialized_relation = serialize_task_metric_relation(
                            relation_receipt
                        )
                    case malformed:
                        raise RuntimeError(
                            "production autoembedding relation arrival is not "
                            f"singular: {malformed!r}"
                        )
                serialized_task_relation = _serialized_task_metric_relation(
                    device,
                    task_relation,
                )
                serialized_secondary_relation = (
                    _serialized_secondary_relation(
                        device,
                        secondary_relation,
                    )
                )
                complete_task_normalized_mse = _serialized_metric_mean(
                    serialized_task_relation,
                    "document",
                    "population_normalized_total_coefficient_mse",
                )
                secondary_headlines = tuple(
                    (
                        label,
                        _serialized_metric_mean(
                            serialized_secondary_relation,
                            table_name,
                            metric_name,
                        ),
                    )
                    for label, table_name, metric_name in (
                        evidence_schema.secondary_headlines
                    )
                )
                density = retain_production_autoembedding_density(evidence)
                source_observations[prepared_member.member.name] = (
                    _source_observation(
                        serialized_relation,
                        serialized_task_relation,
                        serialized_secondary_relation,
                        artifact_receipt,
                        density,
                        density_name=evidence.density_name,
                        density_bin_count=evidence.density_bin_count,
                        density_minimum=evidence.density_minimum,
                        density_maximum=evidence.density_maximum,
                    )
                )
                document_table = task_metric_receipt_table(
                    relation_receipt,
                    "document",
                )
                projection_table = task_metric_receipt_table(
                    relation_receipt,
                    "projection_family",
                )
                population_table = task_metric_receipt_table(
                    relation_receipt,
                    "population_coordinate",
                )
                panels.append(
                    ProductionAutoembeddingPanel(
                        checkpoint_name=checkpoint.checkpoint,
                        member_name=prepared_member.member.name,
                        source_identity=prepared_member.source_identity,
                        document_metrics=tuple(
                            float(value)
                            for value in document_table.metric_columns[0].tolist()
                        ),
                        projection_metrics=tuple(
                            tuple(float(value) for value in row.tolist())
                            for row in projection_table.metric_columns
                        ),
                        population_coordinates=tuple(
                            (int(row[1]), int(row[2]))
                            for row in population_table.axis_coordinates.tolist()
                        ),
                        population_metrics=tuple(
                            tuple(float(value) for value in row.tolist())
                            for row in population_table.metric_columns
                        ),
                        complete_task_normalized_mse=(
                            complete_task_normalized_mse
                        ),
                        secondary_headlines=secondary_headlines,
                        density_counts=density[0],
                        density_minimum=evidence.density_minimum,
                        density_maximum=evidence.density_maximum,
                    )
                )
            checkpoint_observations.append(
                _checkpoint_observation(
                    checkpoint,
                    envelope["training_state"],
                    source_observations,
                )
            )
        del envelope

    member_names = tuple(
        prepared.member.name for prepared in prepared_members
    )
    write_production_autoembedding_grid(
        figure_path,
        tuple(panels),
        member_names,
        CHECKPOINT_NAMES,
    )
    figure_sha256 = _sha256_path(figure_path)
    source_artifacts = _source_artifact_inventory(
        output,
        tuple(source_artifact_references),
    )
    write_json_atomic(
        manifest_path,
        {
            "schema": TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT,
            "status": "complete",
            "training_configuration": repository_reference(
                configuration_file
            ),
            "training_contract_sha256": training_contract_digest,
            "production_autoembedding_contract": autoembedding_contract,
            "production_autoembedding_contract_sha256": (
                autoembedding_contract_digest
            ),
            "checkpoint_inputs": [
                _checkpoint_input_mapping(checkpoint)
                for checkpoint in retained_checkpoints
            ],
            "shared_execution": {
                "document_relation": "PackedBasisRows",
                "source_execution": "separate_ragged_document_calls",
                "model_calls_per_checkpoint": len(prepared_members),
                "input_relation": input_relation,
                "representative_policy_step": policy_step,
                "figure_order_semantics": "presentation_only",
                "production_function": (
                    "src.dnn.modules.task_basis_operations."
                    "production_autoembedding_evidence"
                ),
                "model_path": (
                    "shared_encoder_basis_row_embedding_then_"
                    "shared_decoder_basis_row_unembedding"
                ),
                "transformer_trunks": "omitted",
                "task_metric_application": (
                    "conditioned_task_basis_metric_relation_on_same_"
                    "post_c_out_rows"
                ),
                "source_interpretation": (
                    "configured_source_owned_functional_on_same_"
                    "post_c_out_rows"
                ),
                "artifact_rendering": (
                    "bounded_source_owned_evaluation_boundary"
                ),
            },
            "member_names": list(member_names),
            "members": {
                prepared.member.name: _member_mapping(prepared)
                for prepared in prepared_members
            },
            "checkpoint_observations": checkpoint_observations,
            "source_artifacts": source_artifacts,
            "joint_figure": {
                "path": repository_reference(figure_path),
                "size": figure_path.stat().st_size,
                "sha256": figure_sha256,
            },
        },
        indent=2,
    )
    return manifest_path


__all__ = [
    "CHECKPOINT_NAMES",
    "ProductionAutoembeddingCheckpointInput",
    "evaluate_production_autoembedding_series",
]
