"""Initial/middle/final evidence for production coefficient autoembedding."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
from pathlib import Path
from typing import NamedTuple

import torch

from codec.production_autoembedding_artifacts import (
    ProductionAutoembeddingPanel,
    retain_production_autoembedding_density,
    write_production_autoembedding_grid,
)
from codec.production_autoembedding_contract import (
    dataset_service_runtime_configuration,
    production_autoembedding_contract,
    production_autoembedding_contract_sha256,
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
from codec.task_basis_experiment import (
    DTYPES,
    build_task_basis_codec,
    complete_checkpoint_model_configuration,
)
from codec.task_basis_formats import (
    TASK_BASIS_PRODUCTION_AUTOEMBEDDING_SERIES_FORMAT,
)
from codec.task_basis_presentation import basis_rejection_policy_from_mapping
from codec.task_basis_source_operations import (
    open_task_basis_source,
    prepare_task_basis_source_autoencoding,
)
from src.data.production_autoembedding_schema import (
    PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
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
            "step": int() as step,
            "training_seconds": (float() | int()) as training_seconds,
        }:
            point = ProductionAutoembeddingTrainingPoint(
                step,
                float(training_seconds),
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
            "middle" | "final",
            ProductionAutoembeddingTrainingPoint() as preceding,
            True,
        ):
            admissible = (
                point.step > preceding.step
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
                "step/time zero and then strictly increase: "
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
                "source_identity": int() as source_identity,
            }:
                pass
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
    density: torch.Tensor,
    *,
    density_name: str,
    density_bin_count: int,
    density_minimum: float,
    density_maximum: float,
) -> dict[str, object]:
    return {
        "serialized_coefficient_relation": dict(serialized_relation),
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
    autoembedding_contract = production_autoembedding_contract(
        training_configuration,
        deployment_reference,
        deployment_configuration,
    )
    autoembedding_contract_digest = (
        production_autoembedding_contract_sha256(autoembedding_contract)
    )
    input_relation = str(autoembedding_contract["input_relation"])
    policy_step = int(autoembedding_contract["policy_step"])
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
                source_identities = packet.rows.document_ids.new_tensor(
                    (prepared_member.source_identity,)
                )
                evidence = production_autoembedding_evidence(
                    model,
                    source_identities,
                    packet,
                )
                relation_arrivals = TaskMetricRelationArrivalQueue(device)
                relation_arrivals.publish(evidence.relation)
                match relation_arrivals.finish():
                    case (relation_receipt,):
                        pass
                    case malformed:
                        raise RuntimeError(
                            "production autoembedding relation arrival is not "
                            f"singular: {malformed!r}"
                        )
                density = retain_production_autoembedding_density(evidence)
                serialized_relation = serialize_task_metric_relation(
                    relation_receipt
                )
                source_observations[prepared_member.member.name] = (
                    _source_observation(
                        serialized_relation,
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
                "source_synthesis": "not_applied",
                "source_specific_renderer": "none",
            },
            "member_names": list(member_names),
            "members": {
                prepared.member.name: _member_mapping(prepared)
                for prepared in prepared_members
            },
            "checkpoint_observations": checkpoint_observations,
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
