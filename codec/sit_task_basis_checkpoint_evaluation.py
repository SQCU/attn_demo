"""Checkpoint evaluation through one selected task-basis metric functional."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import torch

from codec.production_autoembedding_artifacts import (
    retain_production_autoembedding_density,
)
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
    TaskMetricRelationArrivalQueue,
    append_task_sequence_rate_relation,
    concatenate_task_metric_relation_receipts,
    serialize_task_metric_relation,
    task_metric_receipt_table,
)
from codec.task_basis_formats import (
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_EVALUATION_FORMAT,
)
from codec.task_basis_presentation import (
    basis_rejection_policy_from_mapping,
    task_basis_member_configuration,
    task_basis_member_presentation,
    task_basis_presentation_source_identities,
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
    task_basis_evaluation_context,
    task_basis_secondary_relation,
    task_basis_source_metrics,
)
from src.data.basis_rows import BasisRejectionPolicy
from src.data.production_autoembedding_relation import (
    ProductionAutoembeddingEvidence,
)
from src.data.production_autoembedding_schema import (
    PRODUCTION_AUTOEMBEDDING_NORMALIZATION_LAW,
    PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES,
)
from src.data.task_basis_document_execution import (
    accumulate_task_basis_document_span_receipt_relation,
    allocate_task_basis_document_receipt_relation,
    materialize_task_basis_document_rows,
    task_basis_document_continuation_schedule,
    task_basis_document_continuation_span,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_case_name,
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_operations import (
    decode_task_basis_document_span,
    encode_task_basis_content_dependencies,
    execute_epsilon_ztc_candidate_spans,
    execute_epsilon_ztc_encoder_logical_receipt,
    execute_task_basis_encoder_logical_receipt,
    finalize_task_basis_document_encoding,
    prepare_task_basis_document_decoding,
    prepare_task_basis_document_encoding,
    production_autoembedding_evidence,
    task_basis_document_execution_workspace,
    task_basis_decoder_encoder_dependency_spans,
)
from src.dnn.modules.packed_causal_transformer import (
    packed_causal_recompute_span,
)


CHECKPOINT_FORMAT = TASK_BASIS_CHECKPOINT_FORMAT
REPORT_FORMAT = TASK_BASIS_EVALUATION_FORMAT
ROOT = Path(__file__).resolve().parents[1]


class CheckpointModelStateFiniteness(NamedTuple):
    floating_tensor_count: int
    floating_element_count: int
    nonfinite_tensor_count: int
    nonfinite_element_count: int


def finite_checkpoint_model_state(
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


def bound_checkpoint_training_contract(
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


class PhysicalContinuationWork(NamedTuple):
    span_count: int
    physical_input_row_total: int
    physical_input_row_high_water: int


def _physical_continuation_work(
    physical_row_counts: tuple[int, ...],
) -> PhysicalContinuationWork:
    match physical_row_counts:
        case ():
            return PhysicalContinuationWork(0, 0, 0)
        case (_first, *_remaining):
            return PhysicalContinuationWork(
                span_count=len(physical_row_counts),
                physical_input_row_total=sum(physical_row_counts),
                physical_input_row_high_water=max(physical_row_counts),
            )


class ExhaustiveTaskBasisDocumentEvaluation(NamedTuple):
    reconstruction_rows: object
    autoembedding: ProductionAutoembeddingEvidence
    decoded_geometry: object
    encoder_output: object
    encoder_continuation: PhysicalContinuationWork
    epsilon_ztc_encoder_continuation: PhysicalContinuationWork
    encoder_dependency_replay: PhysicalContinuationWork
    epsilon_ztc_dependency_replay: PhysicalContinuationWork
    decoder_continuation: PhysicalContinuationWork
    metadata_header_token_count: int


def _evaluate_complete_document(
    model,
    prepared,
    source_identity: int,
    physical_row_capacity: int,
) -> ExhaustiveTaskBasisDocumentEvaluation:
    packet = prepared.encoder
    autoembedding = production_autoembedding_evidence(
        model,
        packet.rows.document_ids.new_tensor((source_identity,)),
        packet,
        row_capacity=physical_row_capacity,
    )
    encoding = prepare_task_basis_document_encoding(model, packet)
    workspace = task_basis_document_execution_workspace(
        model,
        encoding,
        physical_row_capacity=physical_row_capacity,
    )
    encoder_physical_row_counts = execute_task_basis_encoder_logical_receipt(
        model,
        encoding,
        physical_row_capacity=physical_row_capacity,
        workspace=workspace.encoder,
    )
    epsilon_ztc_encoder_physical_row_counts = (
        execute_epsilon_ztc_encoder_logical_receipt(
            model,
            encoding,
            physical_row_capacity=physical_row_capacity,
            workspace=workspace.epsilon_ztc_encoder,
        )
    )
    epsilon_ztc_execution = execute_epsilon_ztc_candidate_spans(
        model,
        encoding,
        workspace.epsilon_ztc_encoder,
        physical_row_capacity=physical_row_capacity,
    )
    encoding_execution = finalize_task_basis_document_encoding(
        model,
        encoding,
        epsilon_ztc_execution.shallow,
        epsilon_ztc_execution.deep,
        encoder_physical_row_counts=encoder_physical_row_counts,
        epsilon_ztc_encoder_physical_row_counts=(
            epsilon_ztc_encoder_physical_row_counts
        ),
    )
    encoder_output = encoding_execution.encoder
    decoding = prepare_task_basis_document_decoding(
        encoder_output,
    )
    metadata_header_token_count = int(
        decoding.header_document_offsets.diff()[0].detach().to("cpu")
    )
    decoder_logical_positions = torch.arange(
        metadata_header_token_count + decoding.complete_layout.addresses.shape[0],
        dtype=torch.int64,
        device=decoding.complete_layout.addresses.device,
    )
    schedule = task_basis_document_continuation_schedule(
        decoder_logical_positions,
        header_token_count=metadata_header_token_count,
        body_row_count=decoding.complete_layout.addresses.shape[0],
        physical_row_capacity=physical_row_capacity,
        layer_count=model.decoder.backbone.config.num_layers,
        local_window=model.decoder.backbone.config.context_length,
    )
    decoder_span_count = schedule.owned_body_starts.shape[0]
    decoder_physical_row_counts = []
    encoder_dependency_physical_row_counts = []
    receipts = allocate_task_basis_document_receipt_relation(
        prepared.target.complete_rows.values,
        decoding.complete_layout,
        decoder_span_count,
    )
    for span_ordinal in range(decoder_span_count):
        document_span = task_basis_document_continuation_span(
            decoder_logical_positions,
            schedule,
            span_ordinal,
        )
        recompute_span = packed_causal_recompute_span(
            document_span.available_logical_positions,
            document_span.owned_logical_positions,
            layer_count=model.decoder.backbone.config.num_layers,
            local_window=model.decoder.backbone.config.context_length,
        )
        decoder_physical_row_counts.append(
            recompute_span.input_logical_positions.shape[0]
        )
        dependency_spans = task_basis_decoder_encoder_dependency_spans(
            model,
            encoding,
            decoding,
            recompute_span,
            physical_row_capacity=physical_row_capacity,
        )
        dependency_latent_parts = []
        dependency_body_position_parts = []
        for dependency_span in dependency_spans:
            encoded_dependency = encode_task_basis_content_dependencies(
                model,
                encoding,
                dependency_span.encoder_content_row_positions,
                workspace.encoder,
            )
            dependency_latent_parts.append(
                encoded_dependency.content_latents
            )
            encoder_dependency_physical_row_counts.append(
                encoded_dependency.physical_input_row_count
            )
            dependency_body_position_parts.append(
                dependency_span.decoder_body_positions
            )
        match tuple(dependency_latent_parts):
            case ():
                selected_content_latents = (
                    model.decoder.metadata_embedding.embedding.weight.new_empty(
                        (0, model.config.latent_dim)
                    )
                )
                selected_decoder_body_positions = (
                    recompute_span.input_logical_positions.new_empty(0)
                )
            case latent_parts:
                selected_content_latents = torch.cat(latent_parts)
                selected_decoder_body_positions = torch.cat(
                    tuple(dependency_body_position_parts)
                )
        span_output = decode_task_basis_document_span(
            model,
            decoding,
            recompute_span,
            workspace.decoder,
            selected_content_latents,
            selected_decoder_body_positions,
        )
        accumulate_task_basis_document_span_receipt_relation(
            receipts,
            span_ordinal,
            document_span.owned_body_row_positions,
            span_output.rows,
        )
        del span_output, recompute_span, document_span
        del dependency_spans, dependency_latent_parts
        del dependency_body_position_parts, selected_content_latents
        del selected_decoder_body_positions
    reconstruction_rows = materialize_task_basis_document_rows(
        receipts,
        decoding.complete_layout,
    )
    return ExhaustiveTaskBasisDocumentEvaluation(
        reconstruction_rows=reconstruction_rows,
        autoembedding=autoembedding,
        decoded_geometry=decoding.metadata.geometry,
        encoder_output=encoder_output,
        encoder_continuation=_physical_continuation_work(
            encoding_execution.encoder_physical_row_counts
        ),
        epsilon_ztc_encoder_continuation=_physical_continuation_work(
            encoding_execution.epsilon_ztc_encoder_physical_row_counts
        ),
        encoder_dependency_replay=_physical_continuation_work(
            tuple(encoder_dependency_physical_row_counts)
        ),
        epsilon_ztc_dependency_replay=_physical_continuation_work(
            epsilon_ztc_execution.dependency_physical_row_counts
        ),
        decoder_continuation=_physical_continuation_work(
            tuple(decoder_physical_row_counts)
        ),
        metadata_header_token_count=metadata_header_token_count,
    )


class RepresentativeArtifactPublication(NamedTuple):
    source_identity: int
    reconstruction_receipt: object
    autoembedding_receipt: object


class IdentityPolicyEvaluation(NamedTuple):
    task_relation: object
    autoembedding_relation: object
    autoembedding_density_receipt: Mapping[str, object]
    secondary_relation: object | None
    artifact_publication: RepresentativeArtifactPublication | None
    document_continuation_receipt: Mapping[str, object]


class PolicyEvaluationAccumulator(NamedTuple):
    policy: BasisRejectionPolicy
    representative_source_identities: tuple[int, ...]
    task_relation_arrivals: TaskMetricRelationArrivalQueue
    autoembedding_relation_arrivals: TaskMetricRelationArrivalQueue
    secondary_relation_arrivals: TaskMetricRelationArrivalQueue
    autoembedding_density_receipts: list
    artifact_receipts: list
    published_representative_source_identities: list
    document_continuation_receipts: list


def _production_autoembedding_density_receipt(
    source_identity: int,
    evidence: ProductionAutoembeddingEvidence,
) -> dict[str, object]:
    retained_density = retain_production_autoembedding_density(evidence)
    return {
        "source_identity": source_identity,
        "name": evidence.density_name,
        "coefficient_normalization": (
            PRODUCTION_AUTOEMBEDDING_NORMALIZATION_LAW
        ),
        "projection_families": list(
            PRODUCTION_AUTOEMBEDDING_PROJECTION_FAMILIES
        ),
        "axis_order": [
            "projection_family",
            "normalized_target_bin",
            "normalized_output_bin",
        ],
        "bin_count": evidence.density_bin_count,
        "minimum": evidence.density_minimum,
        "maximum": evidence.density_maximum,
        "counts": retained_density[0].tolist(),
    }


def _consume_required_source_form_artifact(
    source_case,
    device: torch.device,
    prepared,
    rows,
    interpretation,
    relation,
    policy: BasisRejectionPolicy,
    source_identity: int,
    presentation_configuration: Mapping[str, object],
    output_directory: Path,
) -> object:
    arrival = publish_task_basis_evaluation_artifacts(
        source_case,
        device,
        prepared,
        rows,
        interpretation,
        relation,
        policy,
        (source_identity,),
        presentation_configuration,
    )
    match arrival:
        case None:
            raise RuntimeError(
                "requested source-form artifact publication was empty for "
                f"source identity {source_identity} at {output_directory}"
            )
        case retained_arrival:
            receipt = consume_task_basis_artifacts(
                source_case,
                retained_arrival,
                str(output_directory),
            )
            match receipt:
                case {
                    "representatives": [
                        {
                            "source_identity": int() as retained_identity,
                        }
                    ]
                }:
                    match retained_identity == source_identity:
                        case True:
                            return receipt
                        case False:
                            raise RuntimeError(
                                "requested source-form artifact publication "
                                "returned a different source identity: "
                                f"{retained_identity!r} != "
                                f"{source_identity!r}"
                            )
                case malformed:
                    raise RuntimeError(
                        "requested source-form artifact publication retained "
                        "no singular representative: "
                        f"{malformed!r}"
                    )


def _evaluate_identity_policy(
    model,
    source_case,
    analyzed,
    evaluation_configuration: Mapping[str, object],
    device: torch.device,
    source_identity: int,
    policy: BasisRejectionPolicy,
    coefficient_preconditioning,
    output_directory: Path,
    publish_artifact: bool,
    presentation_configuration: Mapping[str, object],
    physical_row_capacity: int,
) -> IdentityPolicyEvaluation:
    prepared = prepare_analyzed_task_basis_source_autoencoding(
        source_case,
        analyzed,
        policy,
        coefficient_preconditioning,
    )
    document = _evaluate_complete_document(
        model,
        prepared,
        source_identity,
        physical_row_capacity,
    )
    reconstruction_rows = document.reconstruction_rows
    document_continuation_receipt = {
        "source_identity": source_identity,
        "metadata_header_logical_count": 1,
        "metadata_header_token_count": document.metadata_header_token_count,
        "physical_continuations": {
            "encoder": dict(document.encoder_continuation._asdict()),
            "epsilon_ztc_encoder": dict(
                document.epsilon_ztc_encoder_continuation._asdict()
            ),
            "encoder_dependency_replay": dict(
                document.encoder_dependency_replay._asdict()
            ),
            "epsilon_ztc_dependency_replay": dict(
                document.epsilon_ztc_dependency_replay._asdict()
            ),
            "decoder": dict(document.decoder_continuation._asdict()),
        },
    }
    task_relation = append_task_sequence_rate_relation(
        conditioned_task_basis_metric_relation(
            source_case,
            prepared,
            reconstruction_rows,
        ),
        prepared.encoder,
        document.encoder_output,
        reconstruction_rows,
        document.decoded_geometry,
    )
    autoembedding_density_receipt = (
        _production_autoembedding_density_receipt(
            source_identity,
            document.autoembedding,
        )
    )
    interpretation = interpret_task_basis_output(
        source_case,
        evaluation_configuration,
        prepared,
        reconstruction_rows,
        document.decoded_geometry,
    )
    match publish_artifact:
        case True:
            reconstruction_artifact_receipt = (
                _consume_required_source_form_artifact(
                    source_case,
                    device,
                    prepared,
                    reconstruction_rows,
                    interpretation,
                    task_relation,
                    policy,
                    source_identity,
                    presentation_configuration,
                    output_directory / "artifacts",
                )
            )
            autoembedding_task_relation = (
                conditioned_task_basis_metric_relation(
                    source_case,
                    prepared,
                    document.autoembedding.rows,
                )
            )
            autoembedding_interpretation = interpret_task_basis_output(
                source_case,
                evaluation_configuration,
                prepared,
                document.autoembedding.rows,
                prepared.target.geometry,
            )
            autoembedding_artifact_receipt = (
                _consume_required_source_form_artifact(
                    source_case,
                    device,
                    prepared,
                    document.autoembedding.rows,
                    autoembedding_interpretation,
                    autoembedding_task_relation,
                    policy,
                    source_identity,
                    presentation_configuration,
                    output_directory
                    / "artifacts"
                    / "production_autoembedding",
                )
            )
            artifact_publication = RepresentativeArtifactPublication(
                source_identity=source_identity,
                reconstruction_receipt=reconstruction_artifact_receipt,
                autoembedding_receipt=autoembedding_artifact_receipt,
            )
        case False:
            artifact_publication = None
    secondary = task_basis_secondary_relation(source_case, interpretation)
    return IdentityPolicyEvaluation(
        task_relation=task_relation,
        autoembedding_relation=document.autoembedding.relation,
        autoembedding_density_receipt=autoembedding_density_receipt,
        secondary_relation=secondary,
        artifact_publication=artifact_publication,
        document_continuation_receipt=document_continuation_receipt,
    )


def _policy_evaluation_accumulator(
    policy: BasisRejectionPolicy,
    presentation_configuration: Mapping[str, object],
    device: torch.device,
) -> PolicyEvaluationAccumulator:
    return PolicyEvaluationAccumulator(
        policy=policy,
        representative_source_identities=task_basis_presentation_source_identities(
            presentation_configuration,
            policy,
        ),
        task_relation_arrivals=TaskMetricRelationArrivalQueue(device),
        autoembedding_relation_arrivals=TaskMetricRelationArrivalQueue(device),
        secondary_relation_arrivals=TaskMetricRelationArrivalQueue(device),
        autoembedding_density_receipts=[],
        artifact_receipts=[],
        published_representative_source_identities=[],
        document_continuation_receipts=[],
    )


def _accumulate_identity_policy_evaluation(
    accumulator: PolicyEvaluationAccumulator,
    evaluation: IdentityPolicyEvaluation,
) -> None:
    accumulator.task_relation_arrivals.publish(evaluation.task_relation)
    accumulator.autoembedding_relation_arrivals.publish(
        evaluation.autoembedding_relation
    )
    accumulator.autoembedding_density_receipts.append(
        evaluation.autoembedding_density_receipt
    )
    accumulator.document_continuation_receipts.append(
        evaluation.document_continuation_receipt
    )
    match evaluation.secondary_relation:
        case None:
            pass
        case relation:
            accumulator.secondary_relation_arrivals.publish(relation)
    match evaluation.artifact_publication:
        case None:
            pass
        case RepresentativeArtifactPublication() as publication:
            accumulator.published_representative_source_identities.append(
                publication.source_identity
            )
            accumulator.artifact_receipts.extend(
                (
                    {
                        **publication.reconstruction_receipt,
                        "publication_case": "model_reconstruction",
                    },
                    {
                        **publication.autoembedding_receipt,
                        "publication_case": "production_autoembedding",
                    },
                )
            )


def _representative_artifact_publication_receipt(
    accumulator: PolicyEvaluationAccumulator,
    publish_artifacts: bool,
) -> dict[str, object]:
    requested = accumulator.representative_source_identities
    published = tuple(
        int(source_identity)
        for source_identity in (
            accumulator.published_representative_source_identities
        )
    )
    match publish_artifacts:
        case False:
            return {
                "status": "disabled_by_evaluation_call",
                "requested_source_identities": list(requested),
                "published_source_identities": list(published),
            }
        case True:
            match tuple(sorted(published)) == tuple(sorted(requested)):
                case True:
                    return {
                        "status": "complete",
                        "requested_source_identities": list(requested),
                        "published_source_identities": list(published),
                        "source_form_artifact_cases": [
                            "model_reconstruction",
                            "production_autoembedding",
                        ],
                    }
                case False:
                    raise RuntimeError(
                        "requested representative source-form artifact "
                        "publication is incomplete: "
                        f"requested {requested!r}, published {published!r}"
                    )


def _complete_policy_evaluation(
    accumulator: PolicyEvaluationAccumulator,
    physical_row_capacity: int,
    publish_artifacts: bool,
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
        "document_continuation": {
            "physical_row_capacity": physical_row_capacity,
            "logical_sequence": "one_header_then_complete_coefficient_body",
            "decoder_execution": (
                "bounded_absolute_position_exact_causal_recomputation"
            ),
            "metric_materialization": "once_per_logical_document",
            "complete_document_metric_materialization": (
                "fold_newly_owned_rows_once_before_task_metrics"
            ),
            "source_identity_receipts": (
                accumulator.document_continuation_receipts
            ),
        },
        "task_relation": serialize_task_metric_relation(task_relation),
        "coefficient_autoembedding_relation": serialize_task_metric_relation(
            autoembedding_relation
        ),
        "coefficient_autoembedding_density": {
            "materialization": "once_per_logical_document",
            "source_identity_receipts": (
                accumulator.autoembedding_density_receipts
            ),
        },
        "secondary_synthesis_relation": _optional_secondary_relation_report(
            accumulator.secondary_relation_arrivals
        ),
        "representative_artifact_publication": (
            _representative_artifact_publication_receipt(
                accumulator,
                publish_artifacts,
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


def _checkpoint_output_name(path: Path, output_suffix: str | None) -> str:
    match output_suffix:
        case None:
            return path.stem
        case str() as suffix:
            return f"{path.stem}_{suffix}"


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
    evaluation = task_basis_member_configuration(
        configuration["evaluation"],
        member.name,
        "evaluation",
    )
    population = task_basis_member_configuration(
        configuration["population"]["evaluation"],
        member.name,
        "evaluation population",
    )
    presentation = task_basis_member_presentation(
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
        configuration["execution"]["task_basis_document_continuation"][
            "physical_row_capacity"
        ]
    )
    accumulators = tuple(
        _policy_evaluation_accumulator(
            basis_rejection_policy_from_mapping(values),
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
                    member.coefficient_preconditioning,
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
            publish_artifacts,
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

    retained_training_contract = bound_checkpoint_training_contract(
        envelope,
        configuration,
    )
    checkpoint_finiteness = finite_checkpoint_model_state(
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
    "bound_checkpoint_training_contract",
    "evaluate_checkpoint",
    "evaluate_checkpoint_envelope",
    "finite_checkpoint_model_state",
]
