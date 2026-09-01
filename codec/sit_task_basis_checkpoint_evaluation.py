"""Checkpoint evaluation through one selected task-basis metric functional."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import torch

from codec.document_presentation import consume_source_form_artifacts
from codec.task_basis_configuration import DTYPES
from codec.task_basis_experiment import (
    build_task_basis_codec,
)
from codec.task_basis_training_contract import (
    task_basis_training_contract,
    task_basis_training_contract_sha256,
)
from codec.task_basis_evaluation import (
    TaskMetricRelationArrivalQueue,
    concatenate_task_metric_relation_receipts,
    serialize_task_basis_quality_relation,
)
from codec.task_basis_formats import (
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_EVALUATION_FORMAT,
)
from codec.literal_numeric import literal_integer
from codec.task_basis_presentation import (
    task_basis_member_configuration,
    task_basis_member_presentation,
    task_basis_presentation_source_identities,
    coefficient_row_selection_preparation,
)
from codec.repository_paths import repository_reference
from codec.task_basis_selection_serialization import (
    task_basis_selection_coordinate_mapping,
)
from codec.task_basis_source_operations import (
    analyze_task_basis_source,
    interpret_task_basis_output,
    open_task_basis_source,
    prepare_analyzed_task_basis_source_autoencoding,
    publish_task_basis_evaluation_artifacts,
    conditioned_task_basis_metric_relation,
    task_basis_evaluation_context,
)
from src.data.header import (
    CoefficientRowSelectionPreparation,
    accumulate_task_basis_document_span_receipt_relation,
    allocate_task_basis_document_receipt_relation,
    basis_rows_with_values,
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
    task_basis_document_execution_workspace,
    task_basis_decoder_encoder_dependency_spans,
)
from src.dnn.modules.packed_causal_transformer import (
    packed_causal_recompute_span,
)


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
    decoder_layout = decoding.sequence_layout
    schedule = task_basis_document_continuation_schedule(
        decoder_layout.document_ids,
        decoder_layout.local_ordinals,
        decoder_layout.continuous_positions,
        physical_row_capacity=physical_row_capacity,
        layer_count=model.decoder.backbone.config.num_layers,
        local_window=model.decoder.backbone.config.context_length,
    )
    decoder_span_count = schedule.owned_body_starts.shape[0]
    decoder_physical_row_counts = []
    encoder_dependency_physical_row_counts = []
    receipts = allocate_task_basis_document_receipt_relation(
        prepared.target.complete.values,
        decoding.metadata.complete_layout,
        decoder_span_count,
    )
    for span_ordinal in range(decoder_span_count):
        document_span = task_basis_document_continuation_span(
            decoder_layout.document_ids,
            decoder_layout.document_offsets,
            decoder_layout.local_ordinals,
            decoder_layout.continuous_positions,
            schedule,
            span_ordinal,
        )
        recompute_span = packed_causal_recompute_span(
            document_span.available_document_ids,
            document_span.available_document_offsets,
            document_span.available_logical_positions,
            document_span.owned_physical_positions,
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
            basis_rows_with_values(span_output.layout, span_output.values),
        )
        del span_output, recompute_span, document_span
        del dependency_spans, dependency_latent_parts
        del dependency_body_position_parts, selected_content_latents
        del selected_decoder_body_positions
    reconstruction_rows = materialize_task_basis_document_rows(
        receipts,
        decoding.metadata.complete_layout,
    )
    return ExhaustiveTaskBasisDocumentEvaluation(
        reconstruction_rows=reconstruction_rows,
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


class IdentitySelectionEvaluation(NamedTuple):
    task_relation: object
    secondary_relation: object | None
    artifact_publication: RepresentativeArtifactPublication | None


class SelectionEvaluationAccumulator(NamedTuple):
    selection_preparation: CoefficientRowSelectionPreparation
    selection_replay_seed: int
    representative_source_identities: tuple[int, ...]
    task_relation_arrivals: TaskMetricRelationArrivalQueue
    secondary_relation_arrivals: TaskMetricRelationArrivalQueue
    artifact_receipts: list
    published_representative_source_identities: list


def _consume_required_source_form_artifact(
    source_case,
    source_case_identity: str,
    device: torch.device,
    interpretation,
    relation,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    source_identity: int,
    presentation_configuration: Mapping[str, object],
    output_directory: Path,
) -> object:
    arrival = publish_task_basis_evaluation_artifacts(
        source_case,
        source_case_identity,
        device,
        interpretation,
        relation,
        selection_preparation,
        selection_replay_seed,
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
            receipt = consume_source_form_artifacts(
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


def _evaluate_identity_selection(
    model,
    source_case,
    source_case_identity: str,
    analyzed,
    evaluation_configuration: Mapping[str, object],
    device: torch.device,
    source_identity: int,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    coefficient_preconditioning,
    output_directory: Path,
    publish_artifact: bool,
    presentation_configuration: Mapping[str, object],
    physical_row_capacity: int,
) -> IdentitySelectionEvaluation:
    prepared = prepare_analyzed_task_basis_source_autoencoding(
        source_case,
        analyzed,
        selection_preparation,
        selection_replay_seed,
        coefficient_preconditioning,
    )
    document = _evaluate_complete_document(
        model,
        prepared,
        source_identity,
        physical_row_capacity,
    )
    reconstruction_rows = document.reconstruction_rows
    task_relation = conditioned_task_basis_metric_relation(
        source_case,
        prepared,
        reconstruction_rows,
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
                    source_case_identity,
                    device,
                    interpretation,
                    task_relation,
                    selection_preparation,
                    selection_replay_seed,
                    source_identity,
                    presentation_configuration,
                    output_directory / "artifacts",
                )
            )
            artifact_publication = RepresentativeArtifactPublication(
                source_identity=source_identity,
                reconstruction_receipt=reconstruction_artifact_receipt,
            )
        case False:
            artifact_publication = None
    return IdentitySelectionEvaluation(
        task_relation=task_relation,
        secondary_relation=interpretation.relation,
        artifact_publication=artifact_publication,
    )


def _selection_evaluation_accumulator(
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    presentation_configuration: Mapping[str, object],
    device: torch.device,
) -> SelectionEvaluationAccumulator:
    return SelectionEvaluationAccumulator(
        selection_preparation=selection_preparation,
        selection_replay_seed=selection_replay_seed,
        representative_source_identities=task_basis_presentation_source_identities(
            presentation_configuration,
            selection_preparation,
        ),
        task_relation_arrivals=TaskMetricRelationArrivalQueue(device),
        secondary_relation_arrivals=TaskMetricRelationArrivalQueue(device),
        artifact_receipts=[],
        published_representative_source_identities=[],
    )


def _accumulate_identity_selection_evaluation(
    accumulator: SelectionEvaluationAccumulator,
    evaluation: IdentitySelectionEvaluation,
) -> None:
    accumulator.task_relation_arrivals.publish(evaluation.task_relation)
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
                ({
                    **publication.reconstruction_receipt,
                    "publication_case": "model_reconstruction",
                },)
            )


def _representative_artifact_publication_receipt(
    accumulator: SelectionEvaluationAccumulator,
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
                        ],
                    }
                case False:
                    raise RuntimeError(
                        "requested representative source-form artifact "
                        "publication is incomplete: "
                        f"requested {requested!r}, published {published!r}"
                    )


def _complete_selection_evaluation(
    accumulator: SelectionEvaluationAccumulator,
    publish_artifacts: bool,
) -> dict[str, object]:
    selection = accumulator.selection_preparation
    task_relation = concatenate_task_metric_relation_receipts(
        accumulator.task_relation_arrivals.finish()
    )
    return {
        **task_basis_selection_coordinate_mapping(
            selection,
            accumulator.selection_replay_seed,
        ),
        "task_relation": serialize_task_basis_quality_relation(task_relation),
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
            return serialize_task_basis_quality_relation(
                concatenate_task_metric_relation_receipts(relations)
            )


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
    source_case_identity = task_basis_source_case_name(member.source_case)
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
        dataset_configuration=member.dataset_configuration,
        source_configuration=member.source_configuration,
        device=device,
    )
    physical_row_capacity = int(
        configuration["execution"]["task_basis_document_continuation"][
            "physical_row_capacity"
        ]
    )
    selection_replay_seed = literal_integer(
        evaluation["selection_replay_seed"],
        "evaluation selection replay seed",
    )
    accumulators = tuple(
        _selection_evaluation_accumulator(
            coefficient_row_selection_preparation(values),
            selection_replay_seed,
            presentation,
            device,
        )
        for values in evaluation["selections"]
    )
    accumulator_pdf_producers = tuple(
        accumulator.selection_preparation.complete_coefficient_pdf_producer
        for accumulator in accumulators
    )
    pdf_producers = tuple(
        producer
        for position, producer in enumerate(accumulator_pdf_producers)
        if producer not in accumulator_pdf_producers[:position]
    )
    for source_identity in evaluation_source_identities:
        for pdf_producer in pdf_producers:
            analyzed = analyze_task_basis_source(
                member.source_case,
                source,
                model_values,
                member.source_configuration,
                pdf_producer,
                device,
                (source_identity,),
            )
            for accumulator, accumulator_pdf_producer in zip(
                accumulators,
                accumulator_pdf_producers,
                strict=True,
            ):
                match accumulator_pdf_producer == pdf_producer:
                    case False:
                        continue
                    case True:
                        pass
                match (
                    publish_artifacts,
                    source_identity
                    in accumulator.representative_source_identities,
                ):
                    case True, True:
                        publish_artifact = True
                    case _:
                        publish_artifact = False
                _accumulate_identity_selection_evaluation(
                    accumulator,
                    _evaluate_identity_selection(
                        model,
                        member.source_case,
                        source_case_identity,
                        analyzed,
                        evaluation,
                        device,
                        source_identity,
                        accumulator.selection_preparation,
                        accumulator.selection_replay_seed,
                        member.coefficient_preconditioning,
                        output_directory,
                        publish_artifact,
                        presentation,
                        physical_row_capacity,
                    ),
                )
            del analyzed
    reports = [
        _complete_selection_evaluation(
            accumulator,
            publish_artifacts,
        )
        for accumulator in accumulators
    ]
    report_path = output_directory / "eval.json"
    report_path.write_text(
        json.dumps(
            {
                "format": TASK_BASIS_EVALUATION_FORMAT,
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
                "basis": source_case_identity,
                "source_contract": source_contract,
                "interpretation": dict(
                    task_basis_evaluation_context(member.source_case)
                ),
                "source_identities": list(evaluation_source_identities),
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
    model_values = dict(retained_training_contract["model"])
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
                "format": TASK_BASIS_EVALUATION_FORMAT,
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
    match envelope["format"] == TASK_BASIS_CHECKPOINT_FORMAT:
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
    "bound_checkpoint_training_contract",
    "evaluate_checkpoint",
    "evaluate_checkpoint_envelope",
    "finite_checkpoint_model_state",
]
