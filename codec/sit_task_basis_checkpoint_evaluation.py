"""Checkpoint evaluation through one selected task-basis metric functional."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import torch

from codec.artifact_publication import write_json_atomic
from codec.document_presentation import consume_source_form_artifacts
from codec.task_basis_checkpoint_state import (
    bind_task_basis_checkpoint_envelope,
    checkpoint_model_state_finiteness_mapping as _finiteness_mapping,
    finite_checkpoint_model_state as _finite_checkpoint_model_state,
    load_task_basis_checkpoint_envelope,
)
from codec.task_basis_configuration import DTYPES
from codec.task_basis_experiment import (
    build_task_basis_codec,
    complete_coefficient_row_pdf_runtime,
    open_complete_coefficient_row_pdf_runtime,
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
    ConditionedTaskBasisEvaluationSummary,
    accumulate_packed_conditioned_task_basis_metric_span_,
    allocate_packed_conditioned_task_basis_metric_accumulators,
    analyze_task_basis_source,
    estimator_epsilon_ztc_complete_coefficient_row_pdfs,
    interpret_task_basis_output,
    finalize_packed_conditioned_task_basis_metric_accumulators,
    open_task_basis_source,
    pack_prepared_task_basis_autoencodings,
    plan_task_basis_source,
    prepare_realized_task_basis_source_autoencoding,
    publish_task_basis_evaluation_artifacts,
    realize_analyzed_task_basis_source,
    conditioned_task_basis_metric_relation,
    task_basis_evaluation_context,
)
from src.data.header import (
    CoefficientRowSelectionPreparation,
    CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer,
    FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer,
    PreparedTaskBasisEvaluationMicrobatch,
    PreparedTaskBasisSourceGroup,
    RealizedTaskBasisSource,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_case_name,
    task_basis_source_members_from_mapping,
)
from src.dnn.modules.task_basis_operations import (
    TaskBasisPackedForwardSpan,
    execute_epsilon_ztc_candidate_spans,
    execute_packed_task_basis_forward,
    prepare_task_basis_document_encoding,
)


ROOT = Path(__file__).resolve().parents[1]


def bound_checkpoint_training_contract(
    envelope: Mapping[str, object],
    evaluation_configuration: Mapping[str, object],
) -> Mapping[str, object]:
    """Refuse evaluation under a training identity not bound by the checkpoint."""

    bound = bind_task_basis_checkpoint_envelope(envelope)
    retained = bound.training_contract
    retained_digest = bound.training_contract_sha256
    requested = task_basis_training_contract(evaluation_configuration)
    requested_digest = task_basis_training_contract_sha256(requested)
    match requested_digest == retained_digest:
        case True:
            return retained
        case False:
            raise ValueError(
                "evaluation configuration does not match the checkpoint's "
                f"resolved training contract: {requested_digest!r} != "
                f"{retained_digest!r}"
            )


def _evaluate_complete_microbatch(
    model,
    prepared: PreparedTaskBasisEvaluationMicrobatch,
    physical_row_capacity: int,
    device: torch.device,
) -> tuple[ConditionedTaskBasisEvaluationSummary, ...]:
    packet = prepared.microbatch.packed.encoder
    encoding = prepare_task_basis_document_encoding(model, packet)
    coefficient_metrics = allocate_packed_conditioned_task_basis_metric_accumulators(
        prepared,
        encoding.decoded_metadata.geometry,
        maximum_rows_per_cover=physical_row_capacity,
        device=device,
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
    summary: ConditionedTaskBasisEvaluationSummary,
    device: torch.device,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    output_directory: Path,
    representative_source_identities: tuple[int, ...],
    presentation_configuration: Mapping[str, object],
) -> SourceGroupSelectionEvaluation:
    prepared = source_group.prepared
    task_relation = conditioned_task_basis_metric_relation(
        source_case_identity,
        summary,
    )
    interpretation = interpret_task_basis_output(
        source_case,
        prepared.source_authority,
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
    evaluation: Mapping[str, object]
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
    )
    return MemberEvaluationPopulation(
        member=member,
        source_contract=source_contract,
        evaluation=evaluation,
        presentation=presentation,
        source_identities=evaluation_source_identities,
        analyzed_source=analyze_task_basis_source(
            member,
            source,
            source_plan,
            device,
            maximum_rows_per_cover=physical_row_capacity,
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
) -> None:
    active_members = tuple(
        member for member in members if product in member.selection_products
    )
    runtime = complete_coefficient_row_pdf_runtime(
        complete_coefficient_pdf_runtimes,
        product.selection_preparation.complete_coefficient_pdf_producer,
    )
    match product.selection_preparation.complete_coefficient_pdf_producer:
        case (
            CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer()
            | FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer()
        ):
            complete_pdfs = (
                estimator_epsilon_ztc_complete_coefficient_row_pdfs(
                    runtime,
                    tuple(state.population.member for state in active_members),
                    tuple(
                        state.population.analyzed_source
                        for state in active_members
                    ),
                    product.selection_preparation.coefficient_row_budget,
                    device=device,
                    physical_row_capacity=physical_row_capacity,
                )
            )
            realized_sources = tuple(
                RealizedTaskBasisSource(
                    state.population.analyzed_source,
                    complete_pdf,
                    (),
                )
                for state, complete_pdf in zip(
                    active_members,
                    complete_pdfs,
                    strict=True,
                )
            )
        case _:
            realized_sources = tuple(
                realize_analyzed_task_basis_source(
                    state.population.member,
                    state.population.analyzed_source,
                    product.selection_preparation,
                    product.selection_replay_seed,
                    runtime,
                    device,
                    maximum_rows_per_cover=physical_row_capacity,
                )
                for state in active_members
            )
    source_groups = []
    for state, realized_source in zip(
        active_members,
        realized_sources,
        strict=True,
    ):
        source_groups.append(
            PreparedTaskBasisSourceGroup(
                member_name=state.population.member.name,
                prepared=prepare_realized_task_basis_source_autoencoding(
                    realized_source,
                    product.selection_preparation,
                    product.selection_replay_seed,
                    state.population.member.coefficient_preconditioning,
                    device=device,
                ),
            )
        )
    prepared = pack_prepared_task_basis_autoencodings(tuple(source_groups))
    summaries = _evaluate_complete_microbatch(
        model,
        prepared,
        physical_row_capacity,
        device,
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
    envelope: Mapping[str, object],
    state: MemberEvaluationState,
    publish_artifacts: bool,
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
    write_json_atomic(
        report_path,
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
    members: tuple[TaskBasisSourceMember, ...]
    populations: tuple[MemberEvaluationPopulation, ...]
    pdf_runtimes: tuple
    evaluation_scope: str
    physical_row_capacity: int


def open_task_basis_checkpoint_evaluation_session(
    envelope: Mapping[str, object],
    configuration: Mapping[str, object],
    *,
    device_name: str,
) -> TaskBasisCheckpointEvaluationSession:
    """Open immutable evaluation sources and PDF runtimes exactly once."""

    retained_training_contract = bound_checkpoint_training_contract(
        envelope,
        configuration,
    )
    model_values = dict(retained_training_contract["model"])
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
    return TaskBasisCheckpointEvaluationSession(
        configuration,
        device,
        model,
        members,
        populations,
        pdf_runtimes,
        evaluation_scope,
        physical_row_capacity,
    )


def evaluate_checkpoint_in_session(
    path: Path,
    envelope: Mapping[str, object],
    session: TaskBasisCheckpointEvaluationSession,
    *,
    output_suffix: str | None = None,
    publish_artifacts: bool = True,
) -> Path:
    """Evaluate one checkpoint against one opened immutable population."""

    retained_training_contract = bound_checkpoint_training_contract(
        envelope,
        session.configuration,
    )
    checkpoint_finiteness = _finite_checkpoint_model_state(
        envelope["model_state"]
    )
    model = session.model
    model.load_state_dict(envelope["model_state"], strict=True)
    model.eval()
    device = session.device
    member_names = tuple(member.name for member in session.members)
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
            )
        member_reports = tuple(
            (
                state.population.member.name,
                _write_member_evaluation(
                    path,
                    envelope,
                    state,
                    publish_artifacts,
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
    write_json_atomic(
        report_path,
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
            "evaluation_scope": session.evaluation_scope,
            "source_member_names": list(member_names),
            "source_member_count": len(member_names),
            "model_contract": retained_training_contract["model"],
            "training_contract": retained_training_contract["training"],
            "resolved_training_contract": retained_training_contract,
            "checkpoint_model_state_finiteness": (
                _finiteness_mapping(checkpoint_finiteness)
            ),
            "member_reports": {
                name: repository_reference(member_report)
                for name, member_report in member_reports
            },
        },
        indent=2,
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
    """Open and evaluate one standalone checkpoint."""

    session = open_task_basis_checkpoint_evaluation_session(
        envelope,
        configuration,
        device_name=device_name,
    )
    return evaluate_checkpoint_in_session(
        path,
        envelope,
        session,
        output_suffix=output_suffix,
        publish_artifacts=publish_artifacts,
    )


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    configuration: Mapping[str, object],
    *,
    device_name: str,
    output_suffix: str | None = None,
    publish_artifacts: bool = True,
) -> Path:
    path = Path(checkpoint_path).expanduser().resolve()
    envelope = load_task_basis_checkpoint_envelope(path)
    return evaluate_checkpoint_envelope(
        path,
        envelope,
        configuration,
        device_name=device_name,
        output_suffix=output_suffix,
        publish_artifacts=publish_artifacts,
    )


__all__ = [
    "TaskBasisCheckpointEvaluationSession",
    "bound_checkpoint_training_contract",
    "evaluate_checkpoint",
    "evaluate_checkpoint_envelope",
    "evaluate_checkpoint_in_session",
    "open_task_basis_checkpoint_evaluation_session",
]
