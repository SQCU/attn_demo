"""Checkpoint evaluation through one selected task-basis metric functional."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import torch

from src.artifact_publication import write_json_atomic
from codec.document_presentation import consume_source_form_artifacts
from codec.named_tensor_arrival import CudaTypedTensorArrivalQueue
from codec.task_basis_checkpoint_state import (
    BoundTaskBasisCheckpoint,
    TaskBasisCheckpointPolicy,
    load_task_basis_checkpoint,
    task_basis_checkpoint_policy,
)
from codec.task_basis_autoembedding import (
    load_production_autoembedding_state_,
    production_autoembedding_binding,
)
from codec.task_basis_configuration import dtype_from_name
from codec.task_basis_experiment import (
    build_task_basis_codec,
    open_pdf_runtime,
    resolve_pdf_runtime,
)
from codec.task_basis_training_contract import (
    task_basis_training_contract,
)
from codec.text_terminal_evaluation import consume_text_terminal_artifacts
from codec.task_basis_evaluation import (
    TaskMetricRelationHostReceipt,
    concatenate_task_metric_relation_receipts,
    consume_task_metric_relation_receipt,
    publish_task_metric_relation,
    serialize_task_basis_quality_relation,
)
from codec.task_basis_formats import (
    TASK_BASIS_AUTOEMBEDDING_CHECKPOINT_FORMAT,
    TASK_BASIS_CHECKPOINT_FORMAT,
    TASK_BASIS_EVALUATION_FORMAT,
)
from codec.literal_numeric import literal_integer
from codec.task_basis_presentation import (
    task_basis_member,
    task_basis_member_presentation,
    task_basis_presentation_source_identities,
    selection_from_value,
)
from codec.repository_paths import repository_reference
from codec.task_basis_selection_serialization import (
    selection_mapping,
)
from codec.task_basis_source_operations import (
    TaskBasisMetricResult,
    RoutedLayout,
    acquisition_partitions,
    accumulate_task_basis_metric_span_,
    allocate_task_basis_metric_accumulators,
    complete_source_layouts,
    interpret_task_basis_output,
    finalize_task_basis_metric_accumulators,
    open_task_basis_source,
    pack_task_basis_sources,
    plan_task_basis_source,
    prepare_task_basis_sources,
    publish_task_basis_evaluation_artifacts,
    release_task_basis_acquisition_workspace_,
    task_basis_acquisition_workspace,
    task_basis_metric_relation,
    task_basis_evaluation_context,
)
from src.data.header import (
    same_pdf,
    PackedBasisRows,
    PackedCoefficientPreconditioning,
    Selection,
    TaskBasisMicrobatch,
    TaskBasisSource,
    TaskBasisSourceSpan,
    TaskBasisDocumentLayoutTemplateCache,
    canonical_json_sha256,
    coefficient_population_sigmas,
    restore_coefficient_values,
    select_basis_layout_positions,
    task_basis_autoembedding_packet,
    task_basis_task_coordinate_span_values,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceMember,
    task_basis_source_case_name,
    task_basis_source_members_from_mapping,
)
from src.data.dataset_service import DecodedTensorCache
from src.dnn.modules.task_basis_operations import (
    TaskBasisPackedForwardSpan,
    decode_task_basis_geometry,
    execute_task_basis_autoembedding,
    execute_epsilon_ztc_field,
    execute_packed_task_basis_forward,
    prepare_task_basis_document_encoding,
    reset_task_basis_execution_router_load_counts_,
    task_basis_document_execution_workspace,
)


ROOT = Path(__file__).resolve().parents[1]


def _evaluate_task_basis_microbatch(
    model,
    prepared: TaskBasisMicrobatch,
    physical_row_capacity: int,
    policy: TaskBasisCheckpointPolicy,
) -> tuple[TaskBasisMetricResult, ...]:
    packed = prepared.packed
    packet = packed.encoder
    acquisition_workspace = task_basis_acquisition_workspace(
        prepared,
    )
    match policy:
        case "complete_autoencoder":
            encoding = prepare_task_basis_document_encoding(
                model,
                packed,
                physical_row_capacity=physical_row_capacity,
            )
            document_encoding = encoding.document
            metric_accumulators = (
                allocate_task_basis_metric_accumulators(
                    prepared,
                    decode_task_basis_geometry(
                        model,
                        document_encoding.metadata_tokens,
                    ),
                )
            )

            workspace = task_basis_document_execution_workspace(
                model,
                document_encoding,
                physical_row_capacity=physical_row_capacity,
            )
            reset_task_basis_execution_router_load_counts_(workspace)
            epsilon_ztc = execute_epsilon_ztc_field(
                model,
                encoding,
                workspace.epsilon_ztc_encoder,
            )
            epsilon_backbone_call_count = epsilon_ztc.backbone_call_count
            del epsilon_ztc

            def accumulate_metrics(span: TaskBasisPackedForwardSpan) -> int:
                output = span.output
                population_sigmas = coefficient_population_sigmas(
                    output.layout.population_sigma,
                    output.layout.population_sigma_positions,
                    output.normalized_values,
                )
                accumulate_task_basis_metric_span_(
                    prepared,
                    acquisition_workspace,
                    metric_accumulators,
                    restore_coefficient_values(
                        output.normalized_values,
                        population_sigmas,
                    ),
                    output.layout,
                )
                return 0

            execute_packed_task_basis_forward(
                model,
                encoding,
                workspace,
                epsilon_backbone_call_count,
                accumulate_metrics,
                physical_row_capacity=physical_row_capacity,
            )
        case "production_autoembedding":
            metric_accumulators = (
                allocate_task_basis_metric_accumulators(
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
                execution = execute_task_basis_autoembedding(
                    model,
                    span_packet,
                )
                accumulate_task_basis_metric_span_(
                    prepared,
                    acquisition_workspace,
                    metric_accumulators,
                    task_basis_task_coordinate_span_values(execution),
                    span_layout,
                )
    release_task_basis_acquisition_workspace_(acquisition_workspace)
    return finalize_task_basis_metric_accumulators(
        metric_accumulators,
    )


class _SelectionCoordinate(NamedTuple):
    selection: Selection
    replay_seed: int


class _SelectionFold(NamedTuple):
    coordinate: _SelectionCoordinate
    representative_source_identities: tuple[int, ...]
    metric_arrivals: CudaTypedTensorArrivalQueue
    artifact_receipts: list
    published_representative_source_identities: list


def _consume_required_source_form_artifacts(
    source_case,
    source_case_identity: str,
    device: torch.device,
    interpretation,
    relation,
    coordinate: _SelectionCoordinate,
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
        *coordinate,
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


def _accumulate_task_basis_metric_result(
    folds: tuple[_SelectionFold, ...],
    source_span: TaskBasisSourceSpan,
    result: TaskBasisMetricResult,
    device: torch.device,
    coordinate: _SelectionCoordinate,
    output_directory: Path,
    representative_source_identities: tuple[int, ...],
    presentation_configuration: Mapping[str, object],
) -> None:
    """Publish and present one finalized metric result without phase wrappers."""

    documents = source_span.source
    source_case = documents.source.member.source_case
    source_case_identity = task_basis_source_case_name(source_case)
    task_relation = task_basis_metric_relation(
        source_case_identity,
        result,
    )
    for fold in folds:
        publish_task_metric_relation(
            fold.metric_arrivals,
            "task_relation",
            task_relation,
        )
    interpretation = interpret_task_basis_output(
        source_span,
        result,
    )
    match interpretation.relation:
        case None:
            pass
        case relation:
            for fold in folds:
                publish_task_metric_relation(
                    fold.metric_arrivals,
                    "secondary_synthesis_relation",
                    relation,
                )
    match representative_source_identities:
        case ():
            pass
        case source_identities:
            reconstruction_receipt = _consume_required_source_form_artifacts(
                source_case,
                source_case_identity,
                device,
                interpretation,
                task_relation,
                coordinate,
                source_identities,
                presentation_configuration,
                output_directory / "artifacts",
            )
            for fold in folds:
                fold.published_representative_source_identities.extend(
                    source_identities
                )
                fold.artifact_receipts.append(
                    {
                        **reconstruction_receipt,
                        "publication_case": "model_reconstruction",
                    }
                )


def _selection_fold(
    coordinate: _SelectionCoordinate,
    presentation_configuration: Mapping[str, object],
    device: torch.device,
) -> _SelectionFold:
    return _SelectionFold(
        coordinate=coordinate,
        representative_source_identities=task_basis_presentation_source_identities(
            presentation_configuration,
            coordinate.selection,
        ),
        metric_arrivals=CudaTypedTensorArrivalQueue(device, torch.float64),
        artifact_receipts=[],
        published_representative_source_identities=[],
    )


def _representative_artifact_publication_receipt(
    fold: _SelectionFold,
    publish_artifacts: bool,
) -> dict[str, object]:
    requested = fold.representative_source_identities
    published = tuple(
        int(source_identity)
        for source_identity in (
            fold.published_representative_source_identities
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
    fold: _SelectionFold,
    publish_artifacts: bool,
) -> dict[str, object]:
    coordinate = fold.coordinate
    task_relations = []
    secondary_relations = []
    for receipt in fold.metric_arrivals.finish():
        context, relation = consume_task_metric_relation_receipt(receipt)
        match context:
            case "task_relation":
                task_relations.append(relation)
            case "secondary_synthesis_relation":
                secondary_relations.append(relation)
            case unsupported:
                raise TypeError(
                    f"unsupported evaluation metric receipt {unsupported!r}"
                )
    task_relation = concatenate_task_metric_relation_receipts(
        tuple(task_relations)
    )
    return {
        **selection_mapping(*coordinate),
        "task_relation": serialize_task_basis_quality_relation(task_relation),
        "secondary_synthesis_relation": _optional_secondary_relation_report(
            tuple(secondary_relations)
        ),
        "representative_artifact_publication": (
            _representative_artifact_publication_receipt(
                fold,
                publish_artifacts,
            )
        ),
        "artifacts": fold.artifact_receipts,
    }


def _optional_secondary_relation_report(
    relations: tuple[TaskMetricRelationHostReceipt, ...],
) -> dict[str, object] | None:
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
    source: object
    plan: object
    selection_coordinates: tuple[_SelectionCoordinate, ...]


class MemberEvaluationState(NamedTuple):
    population: MemberEvaluationPopulation
    layout: RoutedLayout
    output_directory: Path
    folds: tuple[_SelectionFold, ...]


def _prepare_member_evaluation_population(
    member: TaskBasisSourceMember,
    configuration: Mapping[str, object],
    model_values: Mapping[str, object],
    device: torch.device,
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
    decoded_cache: DecodedTensorCache,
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
    evaluation = task_basis_member(
        configuration["evaluation"],
        member.name,
    )
    match evaluation:
        case {
            "selection_replay_seed": _,
            "selections": list(),
            **evaluation_remaining,
        } if not evaluation_remaining:
            pass
        case malformed:
            raise TypeError(
                f"unsupported evaluation member {member.name!r}: {malformed!r}"
            )
    population = task_basis_member(
        configuration["population"]["evaluation"],
        member.name,
    )
    presentation = task_basis_member_presentation(
        configuration["presentation"],
        member.name,
    )
    match population:
        case {
            "source_identities": list() as source_identities,
            **population_remaining,
        } if not population_remaining:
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
        decoded_cache=decoded_cache,
    )
    replay_seed = literal_integer(
        evaluation["selection_replay_seed"],
        "evaluation selection replay seed",
    )
    selection_coordinates = tuple(
        _SelectionCoordinate(
            selection_from_value(values),
            replay_seed,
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
        layout_template_cache=layout_template_cache,
    )
    return MemberEvaluationPopulation(
        member=member,
        source_contract=source_contract,
        presentation=presentation,
        source_identities=evaluation_source_identities,
        source=source,
        plan=source_plan,
        selection_coordinates=selection_coordinates,
    )


def _member_evaluation_state(
    population: MemberEvaluationPopulation,
    layout: RoutedLayout,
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
        layout,
        output_directory,
        tuple(
            _selection_fold(
                coordinate,
                population.presentation,
                device,
            )
            for coordinate in population.selection_coordinates
        ),
    )


def _distinct_selection_coordinates(
    members: tuple[MemberEvaluationState, ...],
) -> tuple[_SelectionCoordinate, ...]:
    coordinates = []
    for member in members:
        for coordinate in member.population.selection_coordinates:
            match coordinate in coordinates:
                case True:
                    pass
                case False:
                    coordinates.append(coordinate)
    return tuple(coordinates)


def _evaluate_selection(
    model,
    members: tuple[MemberEvaluationState, ...],
    coordinate: _SelectionCoordinate,
    pdf_runtimes: tuple,
    device: torch.device,
    publish_artifacts: bool,
    physical_row_capacity: int,
    value_acquisition_byte_capacity: int,
    policy: TaskBasisCheckpointPolicy,
) -> None:
    active_members = tuple(
        member
        for member in members
        if coordinate in member.population.selection_coordinates
    )
    runtime = resolve_pdf_runtime(
        pdf_runtimes,
        coordinate.selection.pdf,
    )
    sources = tuple(
        TaskBasisSource(
            state.population.member,
            state.population.source,
            state.population.plan,
        )
        for state in active_members
    )
    prepared_sources = prepare_task_basis_sources(
        sources,
        tuple(state.layout for state in active_members),
        *coordinate,
        runtime,
        device,
        maximum_rows_per_cover=physical_row_capacity,
        value_acquisition_byte_capacity=value_acquisition_byte_capacity,
        retain_terminal_source_form=True,
    )
    prepared = pack_task_basis_sources(prepared_sources)
    results = _evaluate_task_basis_microbatch(
        model,
        prepared,
        physical_row_capacity,
        policy,
    )
    for state, source_span, result in zip(
        active_members,
        prepared.sources,
        results,
        strict=True,
    ):
        matching_folds = tuple(
            fold
            for fold, retained_coordinate in zip(
                state.folds,
                state.population.selection_coordinates,
                strict=True,
            )
            if retained_coordinate == coordinate
        )
        representative_source_identities = (
            matching_folds[0].representative_source_identities
            if publish_artifacts
            else ()
        )
        _accumulate_task_basis_metric_result(
            matching_folds,
            source_span,
            result,
            device,
            coordinate,
            state.output_directory,
            representative_source_identities,
            state.population.presentation,
        )


def _write_member_evaluation(
    path: Path,
    checkpoint: BoundTaskBasisCheckpoint,
    state: MemberEvaluationState,
    publish_artifacts: bool,
) -> Path:
    reports = [
        _complete_selection_evaluation(
            fold,
            publish_artifacts,
        )
        for fold in state.folds
    ]
    member = state.population.member
    report_path = state.output_directory / "eval.json"
    checkpoint_format, basis_execution = _checkpoint_report_policy(
        checkpoint.policy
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
    layouts: tuple[RoutedLayout, ...]
    pdf_runtimes: tuple
    evaluation_scope: str
    physical_row_capacity: int
    value_acquisition_byte_capacity: int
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


def open_task_basis_checkpoint_evaluation_session(
    checkpoint: BoundTaskBasisCheckpoint,
    configuration: Mapping[str, object],
    *,
    device_name: str,
) -> TaskBasisCheckpointEvaluationSession:
    """Open immutable evaluation sources and PDF runtimes exactly once."""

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
        dtype=dtype_from_name(model_values["dtype"], "checkpoint model dtype"),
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
    value_acquisition_byte_capacity = int(
        configuration["execution"]["task_basis_document_continuation"][
            "value_acquisition_byte_capacity"
        ]
    )
    decoded_cache = DecodedTensorCache(literal_integer(
        configuration["execution"]["task_basis_document_continuation"]
        ["decoded_cache_byte_capacity"],
        "decoded tensor cache byte capacity",
    ))
    layout_template_cache = TaskBasisDocumentLayoutTemplateCache(
        int(
            configuration["execution"]
            ["task_basis_document_continuation"]
            ["layout_template_capacity"]
        )
    )
    with torch.no_grad():
        populations = tuple(
            _prepare_member_evaluation_population(
                member,
                configuration,
                model_values,
                device,
                layout_template_cache,
                decoded_cache,
            )
            for member in members
        )
    partitions = acquisition_partitions(
        tuple(population.plan for population in populations),
        value_acquisition_byte_capacity,
        device,
    )
    layouts = complete_source_layouts(
        tuple(population.plan for population in populations),
        partitions,
    )
    pdfs = []
    for population in populations:
        for coordinate in population.selection_coordinates:
            pdf = coordinate.selection.pdf
            match any(same_pdf(pdf, retained) for retained in pdfs):
                case True:
                    pass
                case False:
                    pdfs.append(pdf)
    pdf_runtimes = tuple(
        open_pdf_runtime(pdf, model, device)
        for pdf in pdfs
    )
    return TaskBasisCheckpointEvaluationSession(
        configuration,
        device,
        model,
        populations,
        layouts,
        pdf_runtimes,
        evaluation_scope,
        physical_row_capacity,
        value_acquisition_byte_capacity,
        checkpoint.training_contract_sha256,
        checkpoint.model_configuration_sha256,
        checkpoint.policy,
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
                layout,
                session.configuration,
                output_name,
                device,
            )
            for population, layout in zip(
                session.populations,
                session.layouts,
                strict=True,
            )
        )
        for coordinate in _distinct_selection_coordinates(
            evaluation_members
        ):
            _evaluate_selection(
                model,
                evaluation_members,
                coordinate,
                session.pdf_runtimes,
                device,
                publish_artifacts,
                session.physical_row_capacity,
                session.value_acquisition_byte_capacity,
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
    checkpoint = load_task_basis_checkpoint(
        path,
        task_basis_checkpoint_policy(configuration),
    )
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
    "open_task_basis_checkpoint_evaluation_session",
]
