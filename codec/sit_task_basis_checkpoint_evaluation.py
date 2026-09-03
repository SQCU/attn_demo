"""Checkpoint evaluation through one selected task-basis metric functional."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import torch

from src.artifact_publication import write_json_atomic
from codec.document_presentation import consume_source_form_artifacts
from codec.task_basis_checkpoint_state import (
    BoundTaskBasisCheckpoint,
    TaskBasisCheckpointPolicy,
    load_task_basis_checkpoint,
)
from codec.task_basis_autoembedding import (
    load_production_autoembedding_state_,
    production_autoembedding_binding,
)
from codec.task_basis_configuration import DTYPES
from codec.task_basis_experiment import (
    build_task_basis_codec,
    complete_coefficient_row_pdf_runtime,
    open_complete_coefficient_row_pdf_runtime,
)
from codec.task_basis_training_contract import (
    task_basis_training_contract,
)
from codec.text_terminal_evaluation import consume_text_terminal_artifacts
from codec.task_basis_evaluation import (
    TaskMetricRelationArrivalQueue,
    concatenate_task_metric_relation_receipts,
    serialize_task_basis_quality_relation,
)
from codec.task_basis_formats import (
    TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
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
    CompleteTaskBasisLayoutPreparation,
    ConditionedTaskBasisMetricProduct,
    accumulate_packed_conditioned_task_basis_metric_span_,
    allocate_packed_conditioned_task_basis_metric_accumulators,
    analyze_task_basis_source,
    interpret_task_basis_output,
    finalize_packed_conditioned_task_basis_metric_accumulators,
    open_task_basis_source,
    pack_prepared_task_basis_autoencodings,
    plan_task_basis_source,
    prepare_realized_task_basis_source_autoencoding,
    publish_task_basis_evaluation_artifacts,
    realize_analyzed_task_basis_sources,
    conditioned_task_basis_metric_relation,
    task_basis_evaluation_context,
)
from src.data.header import (
    CoefficientRowSelectionPreparation,
    CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer,
    PackedBasisRows,
    PackedCoefficientPreconditioning,
    PreparedTaskBasisEvaluationMicrobatch,
    PreparedTaskBasisSourceGroup,
    canonical_json_sha256,
    coefficient_population_sigmas,
    restore_coefficient_values,
    select_basis_layout_positions,
    task_basis_autoembedding_packet,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_case_name,
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_operations import (
    TaskBasisPackedForwardSpan,
    autoembed_normalized_task_basis_rows,
    execute_epsilon_ztc_candidate_spans,
    execute_packed_task_basis_forward,
    prepare_task_basis_document_encoding,
)


ROOT = Path(__file__).resolve().parents[1]

def _evaluate_complete_microbatch(
    model,
    prepared: PreparedTaskBasisEvaluationMicrobatch,
    physical_row_capacity: int,
    policy: TaskBasisCheckpointPolicy,
) -> tuple[ConditionedTaskBasisMetricProduct, ...]:
    packet = prepared.microbatch.materialization.packed.encoder
    match policy:
        case "complete_autoencoder":
            encoding = prepare_task_basis_document_encoding(model, packet)
            coefficient_metrics = (
                allocate_packed_conditioned_task_basis_metric_accumulators(
                    prepared,
                    encoding.decoded_metadata.geometry,
                )
            )

            def epsilon_ztc_policy(model, prepared_encoding, workspace, row_capacity):
                return execute_epsilon_ztc_candidate_spans(
                    model,
                    prepared_encoding,
                    workspace,
                    physical_row_capacity=row_capacity,
                )

            def accumulate_metrics(span: TaskBasisPackedForwardSpan) -> int:
                accumulate_packed_conditioned_task_basis_metric_span_(
                    prepared,
                    coefficient_metrics,
                    span.output.values,
                    span.output.layout,
                )
                return 0

            execute_packed_task_basis_forward(
                model,
                encoding,
                epsilon_ztc_policy,
                accumulate_metrics,
                physical_row_capacity=physical_row_capacity,
            )
        case "production_autoembedding":
            coefficient_metrics = (
                allocate_packed_conditioned_task_basis_metric_accumulators(
                    prepared,
                    packet.metadata_img,
                )
            )
            row_count = packet.rows.values.shape[0]
            for row_begin in range(0, row_count, physical_row_capacity):
                row_positions = torch.arange(
                    row_begin,
                    min(row_begin + physical_row_capacity, row_count),
                    dtype=torch.int64,
                    device=packet.rows.values.device,
                )
                span_layout = select_basis_layout_positions(
                    packet.content_layout,
                    row_positions,
                )
                span_packet = task_basis_autoembedding_packet(
                    PackedBasisRows(
                        packet.rows.values.index_select(
                            0,
                            row_positions,
                        ),
                        span_layout.rows,
                    ),
                    PackedCoefficientPreconditioning(
                        population=span_layout.population_sigma,
                        complete_row_sigma_positions=(
                            span_layout.population_sigma_positions
                        ),
                    ),
                )
                normalized_values = autoembed_normalized_task_basis_rows(
                    model,
                    span_packet,
                )
                population_sigmas = coefficient_population_sigmas(
                    span_layout.population_sigma,
                    span_layout.population_sigma_positions,
                    normalized_values,
                )
                accumulate_packed_conditioned_task_basis_metric_span_(
                    prepared,
                    coefficient_metrics,
                    restore_coefficient_values(
                        normalized_values,
                        population_sigmas,
                    ),
                    span_layout,
                )
    return finalize_packed_conditioned_task_basis_metric_accumulators(
        prepared,
        coefficient_metrics,
    )


class RepresentativeArtifactPublication(NamedTuple):
    source_identities: tuple[int, ...]
    reconstruction_receipt: object


class SourceGroupSelectionEvaluation(NamedTuple):
    task_relation: object
    secondary_relation: object | None
    artifact_publication: RepresentativeArtifactPublication | None


class EvaluationSelectionProduct(NamedTuple):
    selection_preparation: CoefficientRowSelectionPreparation
    selection_replay_seed: int


class SelectionEvaluationAccumulator(NamedTuple):
    selection_preparation: CoefficientRowSelectionPreparation
    selection_replay_seed: int
    representative_source_identities: tuple[int, ...]
    task_relation_arrivals: TaskMetricRelationArrivalQueue
    secondary_relation_arrivals: TaskMetricRelationArrivalQueue
    artifact_receipts: list
    published_representative_source_identities: list


def _consume_required_source_form_artifacts(
    source_case,
    source_case_identity: str,
    device: torch.device,
    interpretation,
    relation,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    source_identities: tuple[int, ...],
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
        source_identities,
        presentation_configuration,
    )
    match arrival:
        case None:
            raise RuntimeError(
                "requested source-form artifact publication was empty for "
                f"source identities {source_identities!r} at {output_directory}"
            )
        case retained_arrival:
            match presentation_configuration:
                case {"ocr": Mapping(), **_presentation_remaining}:
                    receipt = consume_text_terminal_artifacts(
                        retained_arrival,
                        presentation_configuration,
                        str(output_directory),
                    )
                case _:
                    receipt = consume_source_form_artifacts(
                        retained_arrival,
                        str(output_directory),
                    )
            match receipt:
                case {"representatives": list() as representatives}:
                    retained_identities = tuple(
                        int(representative["source_identity"])
                        for representative in representatives
                    )
                    match retained_identities == source_identities:
                        case True:
                            return receipt
                        case False:
                            raise RuntimeError(
                                "requested source-form artifact publication "
                                "returned different source identities: "
                                f"{retained_identities!r} != "
                                f"{source_identities!r}"
                            )
                case malformed:
                    raise RuntimeError(
                        "requested source-form artifact publication retained "
                        "no representative relation: "
                        f"{malformed!r}"
                    )


def _source_group_selection_evaluation(
    source_case,
    source_case_identity: str,
    source_group: PreparedTaskBasisSourceGroup,
    summary: ConditionedTaskBasisMetricProduct,
    device: torch.device,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    output_directory: Path,
    representative_source_identities: tuple[int, ...],
    presentation_configuration: Mapping[str, object],
) -> SourceGroupSelectionEvaluation:
    task_relation = conditioned_task_basis_metric_relation(
        source_case_identity,
        summary,
    )
    interpretation = interpret_task_basis_output(
        source_case,
        source_group,
        summary,
    )
    match representative_source_identities:
        case ():
            artifact_publication = None
        case source_identities:
            artifact_publication = RepresentativeArtifactPublication(
                source_identities=source_identities,
                reconstruction_receipt=(
                    _consume_required_source_form_artifacts(
                        source_case,
                        source_case_identity,
                        device,
                        interpretation,
                        task_relation,
                        selection_preparation,
                        selection_replay_seed,
                        source_identities,
                        presentation_configuration,
                        output_directory / "artifacts",
                    )
                ),
            )
    return SourceGroupSelectionEvaluation(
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


def _accumulate_source_group_selection_evaluation(
    accumulator: SelectionEvaluationAccumulator,
    evaluation: SourceGroupSelectionEvaluation,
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
        case RepresentativeArtifactPublication(
            source_identities,
            reconstruction_receipt,
        ):
            accumulator.published_representative_source_identities.extend(
                source_identities
            )
            accumulator.artifact_receipts.append(
                {
                    **reconstruction_receipt,
                    "publication_case": "model_reconstruction",
                }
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


class MemberEvaluationPopulation(NamedTuple):
    member: TaskBasisSourceMember
    source_contract: Mapping[str, object]
    presentation: Mapping[str, object]
    source_identities: tuple[int, ...]
    analyzed_source: object
    selection_products: tuple[EvaluationSelectionProduct, ...]


class MemberEvaluationState(NamedTuple):
    population: MemberEvaluationPopulation
    output_directory: Path
    accumulators: tuple[SelectionEvaluationAccumulator, ...]


def _prepare_member_evaluation_population(
    member: TaskBasisSourceMember,
    configuration: Mapping[str, object],
    model_values: Mapping[str, object],
    device: torch.device,
    physical_row_capacity: int,
) -> MemberEvaluationPopulation:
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
    source = open_task_basis_source(
        member.source_case,
        dataset_configuration=member.dataset_configuration,
        source_configuration=member.source_configuration,
        device=device,
    )
    selection_replay_seed = literal_integer(
        evaluation["selection_replay_seed"],
        "evaluation selection replay seed",
    )
    selection_products = tuple(
        EvaluationSelectionProduct(
            coefficient_row_selection_preparation(values),
            selection_replay_seed,
        )
        for values in evaluation["selections"]
    )
    source_plan = plan_task_basis_source(
        member.source_case,
        source,
        model_values,
        member.source_configuration,
        device,
        evaluation_source_identities,
        layout_preparation=CompleteTaskBasisLayoutPreparation(),
    )
    return MemberEvaluationPopulation(
        member=member,
        source_contract=source_contract,
        presentation=presentation,
        source_identities=evaluation_source_identities,
        analyzed_source=analyze_task_basis_source(
            member.source_case,
            source,
            source_plan,
        ),
        selection_products=selection_products,
    )


def _member_evaluation_state(
    population: MemberEvaluationPopulation,
    configuration: Mapping[str, object],
    output_name: str,
    device: torch.device,
) -> MemberEvaluationState:
    output_directory = (
        ROOT
        / str(configuration["presentation"]["output_directory"])
        / population.member.name
        / output_name
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    return MemberEvaluationState(
        population,
        output_directory,
        tuple(
            _selection_evaluation_accumulator(
                product.selection_preparation,
                product.selection_replay_seed,
                population.presentation,
                device,
            )
            for product in population.selection_products
        ),
    )


def _distinct_evaluation_selection_products(
    members: tuple[MemberEvaluationState, ...],
) -> tuple[EvaluationSelectionProduct, ...]:
    products = []
    for member in members:
        for product in member.population.selection_products:
            match product in products:
                case True:
                    pass
                case False:
                    products.append(product)
    return tuple(products)


def _evaluate_selection_product(
    model,
    members: tuple[MemberEvaluationState, ...],
    product: EvaluationSelectionProduct,
    complete_coefficient_pdf_runtimes: tuple,
    device: torch.device,
    publish_artifacts: bool,
    physical_row_capacity: int,
    policy: TaskBasisCheckpointPolicy,
) -> None:
    active_members = tuple(
        member
        for member in members
        if product in member.population.selection_products
    )
    runtime = complete_coefficient_row_pdf_runtime(
        complete_coefficient_pdf_runtimes,
        product.selection_preparation.complete_coefficient_pdf_producer,
    )
    realized_sources = realize_analyzed_task_basis_sources(
        tuple(state.population.member for state in active_members),
        tuple(state.population.analyzed_source for state in active_members),
        product.selection_preparation,
        product.selection_replay_seed,
        runtime,
        device,
        maximum_rows_per_cover=physical_row_capacity,
    )
    prepared_groups = []
    for state, realized_source in zip(
        active_members,
        realized_sources,
        strict=True,
    ):
        prepared_groups.append(
            (
                state.population.member.name,
                prepare_realized_task_basis_source_autoencoding(
                    realized_source,
                    state.population.member.coefficient_preconditioning,
                ),
            )
        )
    prepared = pack_prepared_task_basis_autoencodings(tuple(prepared_groups))
    summaries = _evaluate_complete_microbatch(
        model,
        prepared,
        physical_row_capacity,
        policy,
    )
    for state, source_group, summary in zip(
        active_members,
        prepared.source_groups,
        summaries,
        strict=True,
    ):
        matching_accumulators = tuple(
            accumulator
            for accumulator, accumulator_product in zip(
                state.accumulators,
                state.population.selection_products,
                strict=True,
            )
            if accumulator_product == product
        )
        representative_source_identities = (
            matching_accumulators[0].representative_source_identities
            if publish_artifacts
            else ()
        )
        evaluation = _source_group_selection_evaluation(
            state.population.member.source_case,
            task_basis_source_case_name(state.population.member.source_case),
            source_group,
            summary,
            device,
            product.selection_preparation,
            product.selection_replay_seed,
            state.output_directory,
            representative_source_identities,
            state.population.presentation,
        )
        for accumulator in matching_accumulators:
            _accumulate_source_group_selection_evaluation(
                accumulator,
                evaluation,
            )


def _write_member_evaluation(
    path: Path,
    checkpoint: BoundTaskBasisCheckpoint,
    state: MemberEvaluationState,
    publish_artifacts: bool,
    policy: TaskBasisCheckpointPolicy,
) -> Path:
    reports = [
        _complete_selection_evaluation(
            accumulator,
            publish_artifacts,
        )
        for accumulator in state.accumulators
    ]
    member = state.population.member
    report_path = state.output_directory / "eval.json"
    checkpoint_format, basis_execution = _checkpoint_report_policy(policy)
    write_json_atomic(
        report_path,
        {
            "format": TASK_BASIS_EVALUATION_FORMAT,
            "checkpoint_format": checkpoint_format,
            "checkpoint": repository_reference(path),
            "checkpoint_configuration_reference": (
                checkpoint.configuration_reference
            ),
            "training_contract_sha256": checkpoint.training_contract_sha256,
            "training_state": checkpoint.training_state,
            "basis_execution": basis_execution,
            "source_member": member.name,
            "basis": task_basis_source_case_name(member.source_case),
            "source_contract": state.population.source_contract,
            "interpretation": dict(
                task_basis_evaluation_context(member.source_case)
            ),
            "source_identities": list(state.population.source_identities),
            "outputs": reports,
        },
        indent=2,
    )
    return report_path


class TaskBasisCheckpointEvaluationSession(NamedTuple):
    configuration: Mapping[str, object]
    device: torch.device
    model: object
    populations: tuple[MemberEvaluationPopulation, ...]
    pdf_runtimes: tuple
    evaluation_scope: str
    physical_row_capacity: int
    training_contract_sha256: str
    model_configuration_sha256: str
    policy: TaskBasisCheckpointPolicy


def _checkpoint_report_policy(
    policy: TaskBasisCheckpointPolicy,
) -> tuple[str, str]:
    match policy:
        case "complete_autoencoder":
            return (
                TASK_BASIS_CHECKPOINT_FORMAT,
                "literal_metadata_coefficient_autoencoder",
            )
        case "production_autoembedding":
            return (
                TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
                "production_coefficient_affine_autoembedding",
            )


def _open_task_basis_checkpoint_evaluation_session(
    checkpoint: BoundTaskBasisCheckpoint,
    configuration: Mapping[str, object],
    *,
    device_name: str,
    policy: TaskBasisCheckpointPolicy,
) -> TaskBasisCheckpointEvaluationSession:
    """Open immutable evaluation sources and PDF runtimes exactly once."""

    match checkpoint.policy == policy:
        case True:
            pass
        case False:
            raise TypeError(
                f"checkpoint policy {checkpoint.policy!r} cannot open {policy!r}"
            )
    requested_training_contract_sha256 = canonical_json_sha256(
        task_basis_training_contract(configuration)
    )
    match (
        requested_training_contract_sha256
        == checkpoint.training_contract_sha256
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "evaluation configuration does not match the checkpoint's "
                "resolved training contract: "
                f"{requested_training_contract_sha256!r} != "
                f"{checkpoint.training_contract_sha256!r}"
            )
    model_values = dict(checkpoint.training_contract["model"])
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    model = build_task_basis_codec(
        model_values,
        device=device,
        dtype=DTYPES[str(model_values["dtype"])],
    )
    model.eval()
    members = task_basis_source_members_from_mapping(configuration)
    member_names = tuple(member.name for member in members)
    match member_names:
        case (_,):
            evaluation_scope = "single_source"
        case (_, _, *_):
            evaluation_scope = "joint_source"
        case ():
            raise ValueError("checkpoint evaluation has no source members")
    physical_row_capacity = int(
        configuration["execution"]["task_basis_document_continuation"][
            "physical_row_capacity"
        ]
    )
    with torch.no_grad():
        populations = tuple(
            _prepare_member_evaluation_population(
                member,
                configuration,
                model_values,
                device,
                physical_row_capacity,
            )
            for member in members
        )
    pdf_producers = []
    for population in populations:
        for product in population.selection_products:
            producer = (
                product.selection_preparation.complete_coefficient_pdf_producer
            )
            match producer in pdf_producers:
                case True:
                    pass
                case False:
                    pdf_producers.append(producer)
    pdf_runtimes = tuple(
        open_complete_coefficient_row_pdf_runtime(producer, model, device)
        for producer in pdf_producers
    )
    match policy, tuple(pdf_producers):
        case "production_autoembedding", producers if any(
            isinstance(
                producer,
                CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer,
            )
            for producer in producers
        ):
            raise ValueError(
                "production autoembedding evaluation cannot use the unretained "
                "current epsilon-ZTC model as a coefficient PDF"
            )
        case _:
            pass
    return TaskBasisCheckpointEvaluationSession(
        configuration,
        device,
        model,
        populations,
        pdf_runtimes,
        evaluation_scope,
        physical_row_capacity,
        checkpoint.training_contract_sha256,
        checkpoint.model_configuration_sha256,
        policy,
    )


def open_task_basis_checkpoint_evaluation_session(
    checkpoint: BoundTaskBasisCheckpoint,
    configuration: Mapping[str, object],
    *,
    device_name: str,
) -> TaskBasisCheckpointEvaluationSession:
    """Open a strict complete-backbone checkpoint evaluation session."""

    return _open_task_basis_checkpoint_evaluation_session(
        checkpoint,
        configuration,
        device_name=device_name,
        policy="complete_autoencoder",
    )


def open_task_basis_autoembedding_evaluation_session(
    checkpoint: BoundTaskBasisCheckpoint,
    configuration: Mapping[str, object],
    *,
    device_name: str,
) -> TaskBasisCheckpointEvaluationSession:
    """Open the production-affine policy without admitting a partial backbone."""

    return _open_task_basis_checkpoint_evaluation_session(
        checkpoint,
        configuration,
        device_name=device_name,
        policy="production_autoembedding",
    )


def evaluate_checkpoint_in_session(
    path: Path,
    checkpoint: BoundTaskBasisCheckpoint,
    session: TaskBasisCheckpointEvaluationSession,
    *,
    output_suffix: str | None = None,
    publish_artifacts: bool = True,
) -> Path:
    """Evaluate one checkpoint against one opened immutable population."""

    match (
        checkpoint.training_contract_sha256 == session.training_contract_sha256,
        checkpoint.model_configuration_sha256
        == session.model_configuration_sha256,
    ):
        case True, True:
            pass
        case _:
            raise ValueError(
                "checkpoint training or model identity differs from the "
                "opened evaluation session"
    )
    model = session.model
    match checkpoint, session.policy:
        case (
            BoundTaskBasisCheckpoint(policy="complete_autoencoder"),
            "complete_autoencoder",
        ):
            model.load_state_dict(checkpoint.model_state, strict=True)
        case (
            BoundTaskBasisCheckpoint(policy="production_autoembedding"),
            "production_autoembedding",
        ):
            load_production_autoembedding_state_(
                production_autoembedding_binding(model, trainable=False),
                checkpoint.model_state,
            )
        case malformed:
            raise TypeError(
                f"checkpoint and evaluation policy disagree: {malformed!r}"
            )
    device = session.device
    member_names = tuple(
        population.member.name for population in session.populations
    )
    output_name = _checkpoint_output_name(path, output_suffix)
    with torch.no_grad():
        evaluation_members = tuple(
            _member_evaluation_state(
                population,
                session.configuration,
                output_name,
                device,
            )
            for population in session.populations
        )
        for product in _distinct_evaluation_selection_products(
            evaluation_members
        ):
            _evaluate_selection_product(
                model,
                evaluation_members,
                product,
                session.pdf_runtimes,
                device,
                publish_artifacts,
                session.physical_row_capacity,
                session.policy,
            )
        member_reports = tuple(
            (
                state.population.member.name,
                _write_member_evaluation(
                    path,
                    checkpoint,
                    state,
                    publish_artifacts,
                    session.policy,
                ),
            )
            for state in evaluation_members
        )
    aggregate_directory = (
        ROOT
        / str(session.configuration["presentation"]["output_directory"])
        / output_name
    )
    aggregate_directory.mkdir(parents=True, exist_ok=True)
    report_path = aggregate_directory / "eval.json"
    checkpoint_format, basis_execution = _checkpoint_report_policy(
        session.policy
    )
    write_json_atomic(
        report_path,
        {
            "format": TASK_BASIS_EVALUATION_FORMAT,
            "checkpoint_format": checkpoint_format,
            "checkpoint": repository_reference(path),
            "checkpoint_configuration_reference": (
                checkpoint.configuration_reference
            ),
            "training_contract_sha256": checkpoint.training_contract_sha256,
            "training_state": checkpoint.training_state,
            "basis_execution": basis_execution,
            "basis": "task_basis_source_set_v1",
            "evaluation_scope": session.evaluation_scope,
            "source_member_names": list(member_names),
            "source_member_count": len(member_names),
            "model_contract": checkpoint.training_contract["model"],
            "training_contract": checkpoint.training_contract["training"],
            "resolved_training_contract": checkpoint.training_contract,
            "checkpoint_model_state_finiteness": checkpoint.finiteness._asdict(),
            "member_reports": {
                name: repository_reference(member_report)
                for name, member_report in member_reports
            },
        },
        indent=2,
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
    checkpoint = load_task_basis_checkpoint(path)
    session = open_task_basis_checkpoint_evaluation_session(
        checkpoint,
        configuration,
        device_name=device_name,
    )
    return evaluate_checkpoint_in_session(
        path,
        checkpoint,
        session,
        output_suffix=output_suffix,
        publish_artifacts=publish_artifacts,
    )


__all__ = [
    "TaskBasisCheckpointEvaluationSession",
    "evaluate_checkpoint",
    "evaluate_checkpoint_in_session",
    "open_task_basis_autoembedding_evaluation_session",
    "open_task_basis_checkpoint_evaluation_session",
]
