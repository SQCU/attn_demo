"""Checkpoint evaluation through one selected task-basis metric functional."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import torch

from src.data import basis_geometry as basis_geometry_schema
from codec.task_basis_experiment import (
    DTYPES,
    build_task_basis_codec,
    complete_checkpoint_model_configuration,
)
from codec.task_basis_training_contract import (
    task_basis_training_contract,
    task_basis_training_contract_sha256,
)
from codec.task_basis_evaluation import (
    TaskBasisCoverMetricReceipt,
    TaskMetricRelationArrivalQueue,
    append_exhaustive_task_basis_cover_metric_receipts,
    concatenate_task_metric_relation_receipts,
    retain_task_basis_cover_metric_receipt,
    serialize_task_metric_relation,
    task_basis_cover_metric_receipt,
    task_metric_receipt_table,
)
from codec.task_basis_formats import (
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_EVALUATION_FORMAT,
)
from codec.repository_paths import repository_reference
from codec.task_basis_source_operations import (
    analyze_task_basis_source,
    consume_task_basis_artifacts,
    interpret_task_basis_output,
    model_free_task_basis_relation,
    open_task_basis_source,
    prepare_analyzed_task_basis_source_autoencoding,
    publish_task_basis_evaluation_artifacts,
    conditioned_task_basis_metric_relation,
    selected_task_basis_autoembedding_metric_relation,
    task_basis_evaluation_context,
    task_basis_secondary_relation,
    task_basis_source_metrics,
)
from src.data.basis_rows import BasisRejectionPolicy
from src.data.basis_document_covers import (
    coefficient_node_basis_document_covers,
    group_basis_document_covers,
)
from src.data.task_basis_cover_execution import (
    TaskBasisCoverOutput,
    accumulate_task_basis_cover_receipt_relation,
    allocate_task_basis_cover_receipt_relation,
    materialize_exhaustive_task_basis_cover_rows,
    prepare_task_basis_cover_targets,
    task_basis_cover_encoder_packet,
)
from src.data.task_basis_cover_schedule import BasisDocumentCoverCursor
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_case_name,
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_operations import (
    autoencode_task_basis,
    autoembed_task_basis_rows,
)


CHECKPOINT_FORMAT = TASK_BASIS_CHECKPOINT_FORMAT
REPORT_FORMAT = TASK_BASIS_EVALUATION_FORMAT
ROOT = Path(__file__).resolve().parents[1]


class CheckpointModelStateFiniteness(NamedTuple):
    floating_tensor_count: int
    floating_element_count: int
    nonfinite_tensor_count: int
    nonfinite_element_count: int


def _finite_checkpoint_model_state(
    model_state: Mapping[str, object],
) -> CheckpointModelStateFiniteness:
    floating_tensor_count = 0
    floating_element_count = 0
    nonfinite_tensor_count = 0
    nonfinite_element_count = 0
    for value in model_state.values():
        match value:
            case torch.Tensor() as tensor:
                match torch.is_floating_point(tensor):
                    case True:
                        floating_tensor_count += 1
                        floating_element_count += tensor.numel()
                        tensor_nonfinite = int(
                            torch.logical_not(torch.isfinite(tensor))
                            .count_nonzero()
                        )
                        match tensor_nonfinite:
                            case 0:
                                pass
                            case _:
                                nonfinite_tensor_count += 1
                                nonfinite_element_count += tensor_nonfinite
                    case False:
                        pass
            case unsupported:
                raise TypeError(
                    "checkpoint model state contains a non-tensor value "
                    f"{unsupported!r}"
                )
    receipt = CheckpointModelStateFiniteness(
        floating_tensor_count,
        floating_element_count,
        nonfinite_tensor_count,
        nonfinite_element_count,
    )
    match receipt.nonfinite_element_count:
        case 0:
            return receipt
        case _:
            raise ValueError(
                "checkpoint model state is non-finite: "
                f"{receipt.nonfinite_tensor_count} tensors contain "
                f"{receipt.nonfinite_element_count} non-finite elements"
            )


def _bound_checkpoint_training_contract(
    envelope: Mapping[str, object],
    evaluation_configuration: Mapping[str, object],
) -> Mapping[str, object]:
    """Refuse evaluation under a training identity not bound by the checkpoint."""

    match envelope:
        case {
            "training_contract": Mapping() as retained,
            "training_contract_sha256": str() as retained_digest,
        }:
            retained_computed_digest = task_basis_training_contract_sha256(
                retained
            )
        case malformed:
            raise TypeError(
                f"checkpoint has no resolved training contract {malformed!r}"
            )
    requested = task_basis_training_contract(evaluation_configuration)
    requested_digest = task_basis_training_contract_sha256(requested)
    match (
        retained_computed_digest == retained_digest,
        requested_digest == retained_digest,
    ):
        case True, True:
            return retained
        case False, _:
            raise ValueError(
                "checkpoint training contract digest does not match its "
                f"retained contract: {retained_digest!r} != "
                f"{retained_computed_digest!r}"
            )
        case True, False:
            raise ValueError(
                "evaluation configuration does not match the checkpoint's "
                f"resolved training contract: {requested_digest!r} != "
                f"{retained_digest!r}"
            )


def _autoencoding(model, prepared):
    return autoencode_task_basis(model, prepared.encoder)


class ExhaustiveTaskBasisCoverEvaluation(NamedTuple):
    reconstruction_rows: object
    autoembedding_rows: object
    decoded_geometry: object
    cover_metric_receipts: tuple[TaskBasisCoverMetricReceipt, ...]
    cover_count: int
    achieved_row_high_water: int
    metadata_header_copy_count: int
    metadata_header_integer_scalars_per_copy: int
    metadata_header_target_mismatch_count: int
    metadata_header_copy_disagreement_count: int


class RepeatedMetadataHeaderReceipt(NamedTuple):
    copy_count: int
    integer_scalars_per_copy: int
    target_mismatch_count: int
    copy_disagreement_count: int


class RepeatedMetadataHeaderAccumulator(NamedTuple):
    reference_geometry: object
    reference_invariant_values: torch.Tensor
    copy_count: int
    integer_scalars_per_copy: int
    target_mismatch_count: torch.Tensor
    copy_disagreement_count: torch.Tensor


def _metadata_header_target_values(packet, metadata_tokens) -> torch.Tensor:
    values = packet.metadata_img_values.clone()
    summary_positions = packet.metadata_img_document_row_offsets[:-1]
    values[
        summary_positions,
        basis_geometry_schema.SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    ] = metadata_tokens.sparsity_token_counts[:, 0]
    values[
        summary_positions,
        basis_geometry_schema.SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    ] = metadata_tokens.sparsity_token_counts[:, 1]
    return values


def _metadata_header_source_invariant_values(
    values: torch.Tensor,
    document_row_offsets: torch.Tensor,
) -> torch.Tensor:
    """Remove only the two cover-local sparsity-code extents."""

    invariant = values.clone()
    summary_positions = document_row_offsets[:-1]
    invariant[
        summary_positions,
        basis_geometry_schema.SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN,
    ] = 0
    invariant[
        summary_positions,
        basis_geometry_schema.SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN,
    ] = 0
    return invariant


def _accumulate_repeated_metadata_header(
    accumulator: RepeatedMetadataHeaderAccumulator | None,
    packet,
    encoder_output,
    decoded_geometry,
) -> RepeatedMetadataHeaderAccumulator:
    """Reduce one exact repeated header before freeing its model output."""

    target_values = _metadata_header_target_values(
        packet,
        encoder_output.metadata_tokens,
    )
    match accumulator:
        case None:
            reference = decoded_geometry
            reference_invariant_values = (
                _metadata_header_source_invariant_values(
                    reference.values,
                    reference.document_row_offsets,
                )
            )
            target_mismatch_count = target_values.new_zeros(())
            copy_disagreement_count = target_values.new_zeros(())
            copy_count = 0
        case RepeatedMetadataHeaderAccumulator() as retained:
            reference = retained.reference_geometry
            reference_invariant_values = retained.reference_invariant_values
            target_mismatch_count = retained.target_mismatch_count
            copy_disagreement_count = retained.copy_disagreement_count
            copy_count = retained.copy_count
    match (
        decoded_geometry.values.shape == target_values.shape,
        decoded_geometry.document_row_offsets.shape
        == packet.metadata_img_document_row_offsets.shape,
        decoded_geometry.values.shape == reference.values.shape,
        decoded_geometry.document_row_offsets.shape
        == reference.document_row_offsets.shape,
    ):
        case (True, True, True, True):
            pass
        case malformed:
            raise ValueError(
                "repeated metadata-img header shape disagreement: "
                f"{malformed!r}"
            )
    recovered_invariant_values = _metadata_header_source_invariant_values(
        decoded_geometry.values,
        decoded_geometry.document_row_offsets,
    )
    target_mismatch_count = target_mismatch_count + torch.stack(
        (
            decoded_geometry.values.ne(target_values).count_nonzero(),
            decoded_geometry.document_row_offsets.ne(
                packet.metadata_img_document_row_offsets
            ).count_nonzero(),
        )
    ).sum()
    copy_disagreement_count = copy_disagreement_count + torch.stack(
        (
            recovered_invariant_values.ne(
                reference_invariant_values
            ).count_nonzero(),
            decoded_geometry.document_row_offsets.ne(
                reference.document_row_offsets
            ).count_nonzero(),
        )
    ).sum()
    return RepeatedMetadataHeaderAccumulator(
        reference_geometry=reference,
        reference_invariant_values=reference_invariant_values,
        copy_count=copy_count + 1,
        integer_scalars_per_copy=reference.values.numel(),
        target_mismatch_count=target_mismatch_count,
        copy_disagreement_count=copy_disagreement_count,
    )


def _complete_repeated_metadata_header_receipt(
    accumulator: RepeatedMetadataHeaderAccumulator | None,
) -> RepeatedMetadataHeaderReceipt:
    """Cross the host seam once after every repeated header was reduced."""

    match accumulator:
        case RepeatedMetadataHeaderAccumulator() as retained:
            mismatch_counts = torch.stack(
                (
                    retained.target_mismatch_count,
                    retained.copy_disagreement_count,
                )
            ).to("cpu").tolist()
        case None:
            raise ValueError("an exhaustive cover sweep has no metadata header")
    receipt = RepeatedMetadataHeaderReceipt(
        copy_count=retained.copy_count,
        integer_scalars_per_copy=retained.integer_scalars_per_copy,
        target_mismatch_count=int(mismatch_counts[0]),
        copy_disagreement_count=int(mismatch_counts[1]),
    )
    match (
        receipt.target_mismatch_count,
        receipt.copy_disagreement_count,
    ):
        case (0, 0):
            return receipt
        case malformed:
            raise ValueError(
                "metadata-img header copies are not exact recoveries: "
                f"{malformed!r}"
            )


def _evaluate_complete_cover_sweep(
    model,
    prepared,
    source_identity: int,
    physical_row_capacity: int,
) -> ExhaustiveTaskBasisCoverEvaluation:
    atomic_covers = coefficient_node_basis_document_covers(
        prepared.target.complete_rows,
        prepared.target.intrinsic_graph,
        prepared.target.geometry,
    )
    covers = group_basis_document_covers(
        atomic_covers,
        physical_row_capacity,
    )
    cover_count = int(covers.document_cover_offsets.diff()[0].to("cpu"))
    cover_receipts = None
    cover_metric_receipts = []
    header_accumulator = None
    selected_values = prepared.encoder.rows.values.new_zeros(
        prepared.encoder.rows.values.shape
    )
    selected_receipts = prepared.encoder.rows.complete_row_positions.new_zeros(
        prepared.encoder.rows.values.shape[0]
    )
    selected_identities = prepared.encoder.rows.complete_row_positions
    for cover_ordinal in range(cover_count):
        visit = BasisDocumentCoverCursor(
            source_identity=source_identity,
            visit_ordinal=cover_ordinal,
            cover_ordinal=cover_ordinal,
        )
        targets = prepare_task_basis_cover_targets(
            prepared,
            prepared.target.complete_rows,
            covers,
            (visit,),
        )
        packet = task_basis_cover_encoder_packet(
            targets,
            physical_row_capacity,
        )
        autoencoding = autoencode_task_basis(model, packet)
        reconstruction = autoencoding.decoder.rows
        output = TaskBasisCoverOutput(
            selection=targets.selection,
            rows=reconstruction,
        )
        match cover_receipts:
            case None:
                cover_receipts = allocate_task_basis_cover_receipt_relation(
                    output,
                    prepared.encoder.complete_layout,
                )
            case _:
                pass
        accumulate_task_basis_cover_receipt_relation(
            cover_receipts,
            output,
        )
        cover_metric_receipts.append(
            retain_task_basis_cover_metric_receipt(
                task_basis_cover_metric_receipt(
                    packet,
                    autoencoding.encoder,
                    reconstruction,
                    autoencoding.decoder.metadata.geometry,
                )
            )
        )
        header_accumulator = _accumulate_repeated_metadata_header(
            header_accumulator,
            packet,
            autoencoding.encoder,
            autoencoding.decoder.metadata.geometry,
        )
        del output, reconstruction, autoencoding
        autoembedding = autoembed_task_basis_rows(model, packet)
        target_identities = targets.covered_complete_rows.complete_row_positions
        target_insertion = torch.searchsorted(
            target_identities,
            autoembedding.complete_row_positions,
        )
        searchable_targets = torch.cat(
            (target_identities, target_identities.new_full((1,), -1))
        )
        in_cover = searchable_targets.index_select(
            0,
            target_insertion.clamp_max(target_identities.shape[0]),
        ).eq(autoembedding.complete_row_positions)
        autoembedding_positions = torch.nonzero(in_cover).flatten()
        complete_identities = autoembedding.complete_row_positions.index_select(
            0,
            autoembedding_positions,
        )
        selected_positions = torch.searchsorted(
            selected_identities,
            complete_identities,
        )
        selected_values.index_add_(
            0,
            selected_positions,
            autoembedding.values.index_select(0, autoembedding_positions),
        )
        selected_receipts.index_add_(
            0,
            selected_positions,
            torch.ones_like(selected_positions),
        )
        del autoembedding, packet, targets
    match cover_receipts:
        case None:
            raise ValueError("an exhaustive cover sweep has no outputs")
        case _:
            pass
    reconstruction_rows = materialize_exhaustive_task_basis_cover_rows(
        cover_receipts,
        prepared.encoder.complete_layout,
    )
    match bool(selected_receipts.eq(1).all().to("cpu")):
        case True:
            autoembedding_rows = prepared.encoder.rows._replace(
                values=selected_values
            )
        case False:
            raise ValueError(
                "selected autoembedding cover sweep is not exactly once"
            )
    header_receipt = _complete_repeated_metadata_header_receipt(
        header_accumulator
    )
    return ExhaustiveTaskBasisCoverEvaluation(
        reconstruction_rows=reconstruction_rows,
        autoembedding_rows=autoembedding_rows,
        decoded_geometry=header_accumulator.reference_geometry,
        cover_metric_receipts=tuple(cover_metric_receipts),
        cover_count=cover_count,
        achieved_row_high_water=int(covers.cover_offsets.diff().max().to("cpu")),
        metadata_header_copy_count=header_receipt.copy_count,
        metadata_header_integer_scalars_per_copy=(
            header_receipt.integer_scalars_per_copy
        ),
        metadata_header_target_mismatch_count=(
            header_receipt.target_mismatch_count
        ),
        metadata_header_copy_disagreement_count=(
            header_receipt.copy_disagreement_count
        ),
    )


class IdentityPolicyEvaluation(NamedTuple):
    task_relation: object
    autoembedding_relation: object
    secondary_relation: object | None
    autoembedding_secondary_relation: object | None
    artifact_receipt: object | None
    cover_execution_receipt: Mapping[str, object]


class PolicyEvaluationAccumulator(NamedTuple):
    policy: BasisRejectionPolicy
    representative_source_identities: tuple[int, ...]
    task_relation_arrivals: TaskMetricRelationArrivalQueue
    autoembedding_relation_arrivals: TaskMetricRelationArrivalQueue
    secondary_relation_arrivals: TaskMetricRelationArrivalQueue
    autoembedding_secondary_relation_arrivals: TaskMetricRelationArrivalQueue
    artifact_receipts: list
    cover_execution_receipts: list


def _evaluate_identity_policy(
    model,
    source_case,
    analyzed,
    evaluation_configuration: Mapping[str, object],
    device: torch.device,
    source_identity: int,
    policy: BasisRejectionPolicy,
    output_directory: Path,
    publish_artifact: bool,
    presentation_configuration: Mapping[str, object],
    physical_row_capacity: int,
) -> IdentityPolicyEvaluation:
    prepared = prepare_analyzed_task_basis_source_autoencoding(
        source_case,
        analyzed,
        policy,
    )
    sweep = _evaluate_complete_cover_sweep(
        model,
        prepared,
        source_identity,
        physical_row_capacity,
    )
    reconstruction_rows = sweep.reconstruction_rows
    autoembedding_rows = sweep.autoembedding_rows
    cover_execution_receipt = {
        "source_identity": source_identity,
        "cover_count": sweep.cover_count,
        "achieved_row_high_water": sweep.achieved_row_high_water,
        "metadata_header_copy_count": sweep.metadata_header_copy_count,
        "metadata_header_integer_scalars_per_copy": (
            sweep.metadata_header_integer_scalars_per_copy
        ),
        "metadata_header_target_mismatch_count": (
            sweep.metadata_header_target_mismatch_count
        ),
        "metadata_header_copy_disagreement_count": (
            sweep.metadata_header_copy_disagreement_count
        ),
    }
    task_relation = append_exhaustive_task_basis_cover_metric_receipts(
        conditioned_task_basis_metric_relation(
            source_case,
            prepared,
            reconstruction_rows,
        ),
        sweep.cover_metric_receipts,
    )
    autoembedding_relation = selected_task_basis_autoembedding_metric_relation(
        source_case,
        prepared,
        autoembedding_rows,
    )
    interpretation = interpret_task_basis_output(
        source_case,
        evaluation_configuration,
        prepared,
        reconstruction_rows,
        sweep.decoded_geometry,
    )
    autoembedding_interpretation = interpret_task_basis_output(
        source_case,
        evaluation_configuration,
        prepared,
        autoembedding_rows,
        prepared.target.geometry,
    )
    match publish_artifact:
        case True:
            arrival = publish_task_basis_evaluation_artifacts(
                source_case,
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
                    artifact_receipt = None
                case _:
                    artifact_receipt = consume_task_basis_artifacts(
                        source_case,
                        arrival,
                        str(output_directory / "artifacts"),
                    )
        case False:
            artifact_receipt = None
    secondary = task_basis_secondary_relation(source_case, interpretation)
    autoembedding_secondary = task_basis_secondary_relation(
        source_case,
        autoembedding_interpretation,
    )
    return IdentityPolicyEvaluation(
        task_relation=task_relation,
        autoembedding_relation=autoembedding_relation,
        secondary_relation=secondary,
        autoembedding_secondary_relation=autoembedding_secondary,
        artifact_receipt=artifact_receipt,
        cover_execution_receipt=cover_execution_receipt,
    )


def _policy_evaluation_accumulator(
    policy: BasisRejectionPolicy,
    presentation_configuration: Mapping[str, object],
    device: torch.device,
) -> PolicyEvaluationAccumulator:
    return PolicyEvaluationAccumulator(
        policy=policy,
        representative_source_identities=_presentation_source_identities(
            presentation_configuration,
            policy,
        ),
        task_relation_arrivals=TaskMetricRelationArrivalQueue(device),
        autoembedding_relation_arrivals=TaskMetricRelationArrivalQueue(device),
        secondary_relation_arrivals=TaskMetricRelationArrivalQueue(device),
        autoembedding_secondary_relation_arrivals=(
            TaskMetricRelationArrivalQueue(device)
        ),
        artifact_receipts=[],
        cover_execution_receipts=[],
    )


def _accumulate_identity_policy_evaluation(
    accumulator: PolicyEvaluationAccumulator,
    evaluation: IdentityPolicyEvaluation,
) -> None:
    accumulator.task_relation_arrivals.publish(evaluation.task_relation)
    accumulator.autoembedding_relation_arrivals.publish(
        evaluation.autoembedding_relation
    )
    accumulator.cover_execution_receipts.append(
        evaluation.cover_execution_receipt
    )
    match evaluation.secondary_relation:
        case None:
            pass
        case relation:
            accumulator.secondary_relation_arrivals.publish(relation)
    match evaluation.autoembedding_secondary_relation:
        case None:
            pass
        case relation:
            accumulator.autoembedding_secondary_relation_arrivals.publish(
                relation
            )
    match evaluation.artifact_receipt:
        case None:
            pass
        case receipt:
            accumulator.artifact_receipts.append(receipt)


def _complete_policy_evaluation(
    accumulator: PolicyEvaluationAccumulator,
    physical_row_capacity: int,
) -> dict[str, object]:
    policy = accumulator.policy
    task_relation = concatenate_task_metric_relation_receipts(
        accumulator.task_relation_arrivals.finish()
    )
    autoembedding_relation = concatenate_task_metric_relation_receipts(
        accumulator.autoembedding_relation_arrivals.finish()
    )
    sequence_rate = task_metric_receipt_table(task_relation, "sequence_rate")
    selected_row_position = sequence_rate.metric_names.index(
        "conditioning_selected_coefficient_rows"
    )
    return {
        "policy": policy.name,
        "critical_epsilon": policy.critical_epsilon,
        "child_logit_tail_mass": policy.child_logit_tail_mass,
        "policy_response": {
            "source_identities": (
                sequence_rate.axis_coordinates[:, 0]
                .detach()
                .to(torch.int64)
                .tolist()
            ),
            "conditioning_selected_coefficient_rows": (
                sequence_rate.metric_columns[:, selected_row_position]
                .detach()
                .to(torch.int64)
                .tolist()
            ),
        },
        "cover_execution": {
            "physical_row_capacity": physical_row_capacity,
            "metadata_header_execution": (
                "complete_header_repeated_per_cover"
            ),
            "metadata_header_recovery": (
                "first_copy_after_exact_local_receipt_and_"
                "source_invariant_agreement"
            ),
            "metric_materialization": "exactly_once_exhaustive_receipts",
            "complete_document_metric_materialization": (
                "stitch_exactly_once_receipts_before_total_coefficient_mse"
            ),
            "source_identity_receipts": (
                accumulator.cover_execution_receipts
            ),
        },
        "task_relation": serialize_task_metric_relation(task_relation),
        "coefficient_autoembedding_relation": serialize_task_metric_relation(
            autoembedding_relation
        ),
        "secondary_synthesis_relation": _optional_secondary_relation_report(
            accumulator.secondary_relation_arrivals
        ),
        "coefficient_autoembedding_secondary_synthesis_relation": (
            _optional_secondary_relation_report(
                accumulator.autoembedding_secondary_relation_arrivals
            )
        ),
        "artifacts": accumulator.artifact_receipts,
    }


def _optional_secondary_relation_report(
    arrivals: TaskMetricRelationArrivalQueue,
) -> dict[str, object] | None:
    relations = arrivals.finish()
    match relations:
        case ():
            return None
        case _:
            return serialize_task_metric_relation(
                concatenate_task_metric_relation_receipts(relations)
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


def _policy_response_axis_receipt(
    reports: list[Mapping[str, object]],
    *,
    fixed_coordinate: str,
    swept_coordinate: str,
) -> list[dict[str, object]]:
    grouped: dict[float, list[Mapping[str, object]]] = {}
    for report in reports:
        grouped.setdefault(float(report[fixed_coordinate]), []).append(report)
    receipts = []
    for fixed_value, group in grouped.items():
        match len(group) >= 2:
            case True:
                ordered = tuple(
                    report
                    for _coordinate, _ordinal, report in sorted(
                        (
                            float(report[swept_coordinate]),
                            ordinal,
                            report,
                        )
                        for ordinal, report in enumerate(group)
                    )
                )
                for lower, upper in zip(
                    ordered[:-1],
                    ordered[1:],
                    strict=True,
                ):
                    lower_rows = tuple(
                        int(value)
                        for value in lower["policy_response"][
                            "conditioning_selected_coefficient_rows"
                        ]
                    )
                    upper_rows = tuple(
                        int(value)
                        for value in upper["policy_response"][
                            "conditioning_selected_coefficient_rows"
                        ]
                    )
                    nonincreasing = tuple(
                        upper_value <= lower_value
                        for lower_value, upper_value in zip(
                            lower_rows,
                            upper_rows,
                            strict=True,
                        )
                    )
                    strictly_decreased = tuple(
                        upper_value < lower_value
                        for lower_value, upper_value in zip(
                            lower_rows,
                            upper_rows,
                            strict=True,
                        )
                    )
                    match all(nonincreasing), any(strictly_decreased):
                        case True, True:
                            receipts.append(
                                {
                                    fixed_coordinate: fixed_value,
                                    "swept_coordinate": swept_coordinate,
                                    "lower": float(lower[swept_coordinate]),
                                    "upper": float(upper[swept_coordinate]),
                                    "lower_rows": list(lower_rows),
                                    "upper_rows": list(upper_rows),
                                }
                            )
                        case invalid:
                            raise ValueError(
                                "policy-selected row counts do not strictly "
                                f"decrease along {swept_coordinate}: {invalid!r}, "
                                f"{lower_rows!r} -> {upper_rows!r}"
                            )
            case False:
                pass
    return receipts


def _policy_response_receipt(
    reports: list[Mapping[str, object]],
) -> dict[str, object]:
    identity_rows = tuple(
        tuple(int(value) for value in report["policy_response"]["source_identities"])
        for report in reports
    )
    match len(set(identity_rows)):
        case 1:
            pass
        case _:
            raise ValueError(
                f"policy sweep changed its source identity relation {identity_rows!r}"
            )
    selected_rows = tuple(
        tuple(
            int(value)
            for value in report["policy_response"][
                "conditioning_selected_coefficient_rows"
            ]
        )
        for report in reports
    )
    match len(set(selected_rows)) == len(selected_rows):
        case True:
            pass
        case False:
            raise ValueError(
                "distinct policy coordinates produced duplicate conditioning "
                f"row relations {selected_rows!r}"
            )
    epsilon_receipts = _policy_response_axis_receipt(
        reports,
        fixed_coordinate="child_logit_tail_mass",
        swept_coordinate="critical_epsilon",
    )
    tail_receipts = _policy_response_axis_receipt(
        reports,
        fixed_coordinate="critical_epsilon",
        swept_coordinate="child_logit_tail_mass",
    )
    return {
        "source_identities": list(identity_rows[0]),
        "distinct_policy_response_count": len(set(selected_rows)),
        "declared_policy_count": len(reports),
        "critical_epsilon_monotonic_receipts": epsilon_receipts,
        "child_logit_tail_monotonic_receipts": tail_receipts,
    }


def _named_member_mapping(
    values: object,
    member_name: str,
    scope: str,
) -> Mapping[str, object]:
    match values:
        case {"members": Mapping() as members}:
            match members[member_name]:
                case Mapping() as member:
                    return member
                case malformed:
                    raise TypeError(
                        f"unsupported {scope} member {member_name!r}: {malformed!r}"
                    )
        case malformed:
            raise TypeError(f"unsupported {scope} configuration {malformed!r}")


def _member_presentation(
    presentation: Mapping[str, object],
    member_name: str,
) -> Mapping[str, object]:
    match presentation:
        case {"members": Mapping() as members}:
            common = dict(presentation)
            common.pop("members")
            match members[member_name]:
                case Mapping() as member:
                    return common | dict(member)
                case malformed:
                    raise TypeError(
                        f"unsupported presentation member {member_name!r}: "
                        f"{malformed!r}"
                    )
        case malformed:
            raise TypeError(f"unsupported presentation configuration {malformed!r}")


def _checkpoint_output_name(path: Path, output_suffix: str | None) -> str:
    match output_suffix:
        case None:
            return path.stem
        case str() as suffix:
            return f"{path.stem}_{suffix}"


def _evaluation_policy(values: object) -> BasisRejectionPolicy:
    match values:
        case {
            "name": str() as name,
            "critical_epsilon": (float() | int()) as critical_epsilon,
            "child_logit_tail_mass": (float() | int()) as tail_mass,
        }:
            return BasisRejectionPolicy(
                name,
                float(critical_epsilon),
                float(tail_mass),
            )
        case malformed:
            raise TypeError(f"unsupported evaluation policy {malformed!r}")


def _evaluate_member(
    path: Path,
    envelope: Mapping[str, object],
    model,
    model_values: Mapping[str, object],
    member: TaskBasisSourceMember,
    configuration: Mapping[str, object],
    device: torch.device,
    output_name: str,
    publish_artifacts: bool,
) -> Path:
    match configuration:
        case {
            "task_basis_source_members": Mapping() as source_members,
        }:
            match source_members[member.name]:
                case Mapping() as source_contract:
                    pass
                case malformed:
                    raise TypeError(
                        f"unsupported source contract for {member.name!r}: "
                        f"{malformed!r}"
                    )
        case malformed:
            raise TypeError(
                f"unsupported task-basis source configuration: {malformed!r}"
            )
    evaluation = _named_member_mapping(
        configuration["evaluation"],
        member.name,
        "evaluation",
    )
    population = _named_member_mapping(
        configuration["population"]["evaluation"],
        member.name,
        "evaluation population",
    )
    presentation = _member_presentation(
        configuration["presentation"],
        member.name,
    )
    match population:
        case {"source_identities": list() as source_identities}:
            evaluation_source_identities = tuple(
                int(value) for value in source_identities
            )
        case malformed:
            raise TypeError(
                f"unsupported evaluation population member {member.name!r}: "
                f"{malformed!r}"
            )
    output_directory = (
        ROOT
        / str(configuration["presentation"]["output_directory"])
        / member.name
        / output_name
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    source = open_task_basis_source(
        member.source_case,
        model_configuration=model_values,
        dataset_configuration=member.dataset_configuration,
        source_configuration=member.source_configuration,
        device=device,
    )
    physical_row_capacity = int(
        configuration["execution"]["task_basis_covers"][
            "physical_row_capacity"
        ]
    )
    accumulators = tuple(
        _policy_evaluation_accumulator(
            _evaluation_policy(values),
            presentation,
            device,
        )
        for values in evaluation["policies"]
    )
    model_free_arrivals = TaskMetricRelationArrivalQueue(device)
    for source_identity in evaluation_source_identities:
        model_free_arrivals.publish(
            model_free_task_basis_relation(
                member.source_case,
                source,
                member.source_configuration,
                device,
                source_identity,
            )
        )
        analyzed = analyze_task_basis_source(
            member.source_case,
            source,
            model_values,
            member.source_configuration,
            device,
            (source_identity,),
        )
        for accumulator in accumulators:
            match (
                publish_artifacts,
                source_identity
                in accumulator.representative_source_identities,
            ):
                case True, True:
                    publish_artifact = True
                case _:
                    publish_artifact = False
            _accumulate_identity_policy_evaluation(
                accumulator,
                _evaluate_identity_policy(
                    model,
                    member.source_case,
                    analyzed,
                    evaluation,
                    device,
                    source_identity,
                    accumulator.policy,
                    output_directory,
                    publish_artifact,
                    presentation,
                    physical_row_capacity,
                ),
            )
        del analyzed
    reports = [
        _complete_policy_evaluation(
            accumulator,
            physical_row_capacity,
        )
        for accumulator in accumulators
    ]
    policy_response = _policy_response_receipt(reports)
    report_path = output_directory / "eval.json"
    report_path.write_text(
        json.dumps(
            {
                "format": REPORT_FORMAT,
                "checkpoint_format": envelope["format"],
                "checkpoint": repository_reference(path),
                "checkpoint_configuration_reference": envelope[
                    "configuration_reference"
                ],
                "training_contract_sha256": envelope[
                    "training_contract_sha256"
                ],
                "training_state": envelope["training_state"],
                "basis_execution": "literal_metadata_coefficient_autoencoder",
                "source_member": member.name,
                "basis": task_basis_source_case_name(member.source_case),
                "source_contract": source_contract,
                "interpretation": dict(
                    task_basis_evaluation_context(member.source_case)
                ),
                "source_data_relation": task_basis_source_metrics(
                    member.source_case,
                    source,
                ),
                "source_identities": list(evaluation_source_identities),
                "policy_response": policy_response,
                "model_free_basis_relation": serialize_task_metric_relation(
                    concatenate_task_metric_relation_receipts(
                        model_free_arrivals.finish()
                    )
                ),
                "outputs": reports,
            },
            indent=2,
        )
        + "\n"
    )
    return report_path


def evaluate_checkpoint_envelope(
    path: Path,
    envelope: Mapping[str, object],
    configuration: Mapping[str, object],
    *,
    device_name: str,
    output_suffix: str | None = None,
    publish_artifacts: bool = True,
) -> Path:
    """Evaluate every configured source member against one checkpoint."""

    retained_training_contract = _bound_checkpoint_training_contract(
        envelope,
        configuration,
    )
    checkpoint_finiteness = _finite_checkpoint_model_state(
        envelope["model_state"]
    )
    model_values = complete_checkpoint_model_configuration(
        retained_training_contract
    )
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    model = build_task_basis_codec(
        model_values,
        device=device,
        dtype=DTYPES[str(model_values["dtype"])],
    )
    model.load_state_dict(envelope["model_state"], strict=True)
    model.eval()
    members = task_basis_source_members_from_mapping(configuration)
    member_names = tuple(member.name for member in members)
    match member_names:
        case (_single_member,):
            evaluation_scope = "single_source"
        case (_first_member, _second_member, *_remaining_members):
            evaluation_scope = "joint_source"
        case ():
            raise ValueError("checkpoint evaluation has no source members")
    output_name = _checkpoint_output_name(path, output_suffix)
    with torch.no_grad():
        member_reports = tuple(
            (
                member.name,
                _evaluate_member(
                    path,
                    envelope,
                    model,
                    model_values,
                    member,
                    configuration,
                    device,
                    output_name,
                    publish_artifacts,
                ),
            )
            for member in members
        )
    aggregate_directory = (
        ROOT
        / str(configuration["presentation"]["output_directory"])
        / output_name
    )
    aggregate_directory.mkdir(parents=True, exist_ok=True)
    report_path = aggregate_directory / "eval.json"
    report_path.write_text(
        json.dumps(
            {
                "format": REPORT_FORMAT,
                "checkpoint_format": envelope["format"],
                "checkpoint": repository_reference(path),
                "checkpoint_configuration_reference": envelope[
                    "configuration_reference"
                ],
                "training_contract_sha256": envelope[
                    "training_contract_sha256"
                ],
                "training_state": envelope["training_state"],
                "basis_execution": "literal_metadata_coefficient_autoencoder",
                "basis": "task_basis_source_set_v1",
                "evaluation_scope": evaluation_scope,
                "source_member_names": list(member_names),
                "source_member_count": len(member_names),
                "model_contract": retained_training_contract["model"],
                "training_contract": retained_training_contract["training"],
                "resolved_training_contract": retained_training_contract,
                "checkpoint_model_state_finiteness": (
                    checkpoint_finiteness._asdict()
                ),
                "member_reports": {
                    name: repository_reference(member_report)
                    for name, member_report in member_reports
                },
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
