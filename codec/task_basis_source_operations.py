"""Named operations over the configured pure-data task-basis source case."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from codec.audio_chirplet_evaluation import (
    AudioChirpletEvaluationAccumulator,
    AudioChirpletEvaluationSummary,
    accumulate_audio_chirplet_evaluation_span_,
    allocate_audio_chirplet_evaluation_accumulator,
    finalize_audio_chirplet_evaluation_accumulator,
    interpret_audio_chirplet_output,
    publish_audio_chirplet_evaluation_artifacts,
)
from codec.haar_task_basis_evaluation import (
    HaarTaskBasisInterpretationAccumulator,
    accumulate_haar_task_basis_interpretation_span_,
    accumulate_haar_task_basis_interpretation_target_cover_,
    allocate_haar_task_basis_interpretation_accumulator,
    finalize_haar_task_basis_interpretation,
    publish_haar_task_basis_evaluation_artifacts,
)
from codec.finite_product_field_evaluation import (
    MOTION_FIELD_PRESENTATION_FUNCTIONAL,
    MOTION_FIELD_SOURCE_FORM_FUNCTIONAL,
    PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL,
    PULSE_ECHO_PROJECTED_PRESENTATION_FUNCTIONAL,
    interpret_finite_product_field_output,
    publish_motion_field_evaluation_artifacts,
    publish_pulse_echo_projected_evaluation_artifacts,
)
from codec.task_basis_interpretation import TaskBasisInterpretation
from src.data.audio_chirplet_autoencoding import (
    PlannedAudioChirpletSource,
    audio_chirplet_coefficient_row_boundary,
    materialize_planned_audio_chirplet_rows,
    open_audio_chirplet_source,
    plan_audio_chirplet_source,
    realize_planned_audio_chirplet_complete_coefficient_pdf,
    request_planned_audio_chirplet_rows,
)
from src.data.audio_chirplet_task_relation import (
    audio_chirplet_task_metric_relation,
)
from src.data.audio_chirplet_rate_authority import (
    AudioChirpletRateAuthorityPopulation,
    sample_audio_chirplet_source_clips,
)
from src.data.audio_chirplet_types import (
    AudioChirpletConfig,
)
from src.data.header import (
    CompleteTaskBasisDocumentLayout,
    CompleteTaskBasisDocuments,
    CoefficientPopulationPreconditioning,
    CoefficientRowSelectionPreparation,
    CoefficientRowPDFSelection,
    CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer,
    FineToCoarseLogLinearCompleteCoefficientRowPDFProducer,
    FrozenCatalogEpsilonZTCCompleteCoefficientRowPDFProducer,
    FrozenEpsilonZTCCatalog,
    FiniteProductChirpletEvaluationAccumulator,
    FiniteProductChirpletEvaluationSummary,
    FiniteProductSourceDocumentPlan,
    compile_requested_finite_product_task_basis_values,
    PackedBasisLayout,
    PackedBasisGraphField,
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisMicrobatch,
    RealizedTaskBasisSource,
    FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer,
    OpusRateTelescopeCompleteCoefficientRowPDFProducer,
    TaskBasisSourceValueAuthority,
    TaskBasisMicrobatchSelection,
    TaskMetricRelation,
    TaskBasisCoefficientMetricAccumulator,
    TaskBasisCoefficientMetricSummary,
    accumulate_task_basis_coefficient_metric_cover_,
    accumulate_task_basis_coefficient_metric_baseline_cover_,
    accumulate_finite_product_chirplet_evaluation_span_,
    audio_chirplet_positions_by_packed_ordinal,
    allocate_task_basis_coefficient_metric_accumulator,
    allocate_finite_product_chirplet_evaluation_accumulator,
    basis_coefficient_metric_cover,
    bind_frozen_epsilon_ztc_edge_fields,
    coefficient_population_sigmas,
    coefficient_row_budget_distribution_log_epsilon_probability_measure,
    complete_coefficient_row_selection_layout,
    complete_task_basis_coefficient_statistics,
    complete_task_basis_documents_from_statistics,
    bind_configured_coefficient_preconditioning,
    document_coefficient_row_budgets,
    epsilon_rate_observation_metric_table,
    epsilon_ztc_complete_coefficient_row_pdf,
    finalize_task_basis_coefficient_metric_accumulator,
    finalize_finite_product_chirplet_evaluation_accumulator,
    finite_product_chirplet_coefficient_row_boundary,
    finite_product_chirplet_metric_coordinate_scales,
    fine_to_coarse_log_linear_complete_coefficient_row_pdf,
    haar_synthesis_geometry,
    live_row_energy,
    realized_coefficient_selection_metric_table,
    recovered_audio_chirplet_functional,
    materialize_selected_task_basis_documents,
    materialize_basis_complete_row_value_overlay_,
    materialize_requested_finite_product_task_basis_values,
    normalized_audio_chirplet_metric_coordinates,
    pack_basis_encoder_packets,
    prepare_basis_complete_row_value_overlay,
    select_basis_layout_positions,
    select_coefficient_row_pdf_budget,
    task_basis_encoder_packet,
    task_basis_microbatch_source_groups,
    uniform_complete_coefficient_row_pdf,
    UniformCompleteCoefficientRowPDFProducer,
    UniformIntegerCoefficientRowBudgetDistribution,
)
from src.data.haar_task_basis import (
    HaarTaskBasisSourcePlan,
    HaarTaskBasisConfig,
    compile_requested_haar_task_basis_values,
    haar_coefficient_row_boundary,
    haar_task_metric_relation,
    materialize_requested_haar_task_basis_values,
    open_haar_task_basis_source,
    plan_haar_task_basis_source,
)
from src.data.motion_chirplet_source_documents import (
    MotionChirpletConfig,
    acquire_requested_motion_source_values,
    materialize_motion_evaluation_sampled_fields,
    motion_chirplet_task_metric_relation,
    open_motion_chirplet_source,
    plan_motion_chirplet_source,
)
from src.data.pulse_echo_source_documents import (
    PulseEchoConfig,
    PulseEchoSource,
    acquire_requested_pulse_echo_source_values,
    materialize_pulse_echo_evaluation_sampled_fields,
    open_pulse_echo_source,
    plan_pulse_echo_source,
    pulse_echo_task_metric_relation,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceCase,
    TaskBasisSourceMember,
    task_basis_source_member_by_name,
)
from src.dnn.modules.task_basis_operations import (
    execute_epsilon_ztc_candidate_spans,
    prepare_task_basis_document_encoding,
    task_basis_document_execution_workspace,
)
from src.dnn.modules.task_basis_tokenizer import TaskBasisSpectralTokenizer


def open_task_basis_source(
    source_case: TaskBasisSourceCase,
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> object:
    source_operands = {
        "dataset_configuration": dataset_configuration,
        "source_configuration": source_configuration,
    }
    match source_case:
        case AudioChirpletConfig():
            return open_audio_chirplet_source(
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
            )
        case HaarTaskBasisConfig():
            return open_haar_task_basis_source(
                **source_operands,
                device=device,
            )
        case MotionChirpletConfig():
            return open_motion_chirplet_source(**source_operands)
        case PulseEchoConfig():
            return open_pulse_echo_source(**source_operands)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def prepare_task_basis_autoencoding_microbatch(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
    selections: tuple[TaskBasisMicrobatchSelection, ...],
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    complete_coefficient_pdf_runtime: object,
    *,
    maximum_rows_per_cover: int,
) -> PreparedTaskBasisMicrobatch:
    """Lower one heterogeneous ragged physical microbatch in one data call."""

    group_preparations = []
    document_member_names = []
    for group in task_basis_microbatch_source_groups(selections):
        member = task_basis_source_member_by_name(
            source_members,
            group.member_name,
        )
        planned = plan_task_basis_source(
            member.source_case,
            sources[member.name],
            model_configuration,
            member.source_configuration,
            device,
            group.source_identities,
        )
        realized = realize_task_basis_source(
            member,
            sources[member.name],
            planned,
            selection_preparation,
            selection_replay_seed,
            complete_coefficient_pdf_runtime,
            device,
            maximum_rows_per_cover=maximum_rows_per_cover,
        )
        prepared = prepare_realized_task_basis_source_autoencoding(
            realized,
            selection_preparation,
            selection_replay_seed,
            member.coefficient_preconditioning,
            device=device,
        )
        group_preparations.append(prepared)
        document_member_names.extend(
            member.name
            for _ in range(
                prepared.encoder.rows.layout.document_offsets.shape[0] - 1
            )
        )
    packed = pack_basis_encoder_packets(
        tuple(prepared.encoder for prepared in group_preparations)
    )
    return PreparedTaskBasisMicrobatch(
        source_authorities=tuple(
            prepared.source_authority for prepared in group_preparations
        ),
        packed=packed,
        document_member_names=tuple(document_member_names),
    )


def plan_task_basis_source(
    source_case: TaskBasisSourceCase,
    source: object,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> object:
    descriptor_width = int(
        model_configuration["metadata_rvq"]["descriptor_width"]
    )
    operands = (
        source,
        source_case,
        descriptor_width,
        sample_ids,
    )
    match source_case:
        case AudioChirpletConfig():
            return plan_audio_chirplet_source(
                source,
                source_case,
                descriptor_width,
                source_configuration,
                device,
                sample_ids,
            )
        case HaarTaskBasisConfig():
            return plan_haar_task_basis_source(*operands)
        case MotionChirpletConfig():
            return plan_motion_chirplet_source(*operands, device)
        case PulseEchoConfig():
            return plan_pulse_echo_source(*operands, device)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def _task_basis_source_complete_layout(
    source_case: TaskBasisSourceCase,
    planned: object,
) -> CompleteTaskBasisDocumentLayout:
    match source_case, planned:
        case AudioChirpletConfig(), PlannedAudioChirpletSource() as plan:
            return plan.complete_layout
        case HaarTaskBasisConfig(), HaarTaskBasisSourcePlan() as plan:
            return plan.complete_layout
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductSourceDocumentPlan() as plan,
        ):
            return plan.task_basis.complete_layout
        case unsupported:
            raise TypeError(f"unsupported planned task-basis source {unsupported!r}")


def _task_basis_source_identities(
    source_case: TaskBasisSourceCase,
    planned: object,
) -> torch.Tensor:
    """Project source identities through the one planned-source match."""

    match source_case, planned:
        case AudioChirpletConfig(), PlannedAudioChirpletSource() as plan:
            return plan.selection.source_schedule.sample_ids
        case HaarTaskBasisConfig(), HaarTaskBasisSourcePlan() as plan:
            return plan.source_identities
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductSourceDocumentPlan() as plan,
        ):
            return plan.source_identities
        case unsupported:
            raise TypeError(f"unsupported planned task-basis source {unsupported!r}")


def _task_basis_source_coefficient_row_boundary(
    source_case: TaskBasisSourceCase,
    complete_rows,
):
    """Resolve the source-authored population foreign-key boundary once."""

    match source_case:
        case AudioChirpletConfig():
            return audio_chirplet_coefficient_row_boundary(complete_rows)
        case HaarTaskBasisConfig():
            return haar_coefficient_row_boundary(complete_rows)
        case MotionChirpletConfig() | PulseEchoConfig():
            return finite_product_chirplet_coefficient_row_boundary(
                complete_rows
            )


def complete_epsilon_ztc_edge_field_from_full_frontier(
    estimator_model: TaskBasisSpectralTokenizer,
    source_authority: TaskBasisSourceValueAuthority,
    complete: CompleteTaskBasisDocuments,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
    *,
    device: torch.device,
    physical_row_capacity: int,
) -> PackedBasisGraphField:
    """Evaluate production deep/B once on an exogenous complete frontier.

    Every complete coefficient row is materialized and presented in the one
    ordinary task-basis packet.  Candidate edges are consequently every
    present child edge whose accepted-parent prefix belongs to that complete
    frontier.  The estimator call is parallel over ragged bounded candidate
    spans; no sampled selector output is fed back into this prepass.
    """

    match source_authority:
        case TaskBasisSourceValueAuthority(
            source_case,
            source,
            source_plan,
        ):
            pass
    rows = complete.layout.prepared.rows
    coefficient_row_counts = rows.document_offsets.diff()
    complete_row_positions = torch.arange(
        rows.addresses.shape[0],
        dtype=torch.int64,
        device=rows.addresses.device,
    )
    full_layout = complete_coefficient_row_selection_layout(
        complete.layout,
    )
    match torch.equal(
        full_layout.complete_row_storage_positions,
        complete_row_positions,
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "full-frontier epsilon-ZTC realization did not select every "
                "complete coefficient row in source storage order"
            )
    with torch.no_grad():
        full_frontier, rate = materialize_selected_task_basis_documents(
            complete,
            full_layout,
            materialize_task_basis_source_values(
                source_case,
                source,
                source_plan,
                full_layout.complete_row_storage_positions,
                device,
            ),
            coefficient_row_counts,
        )
        packet = task_basis_encoder_packet(
            full_frontier,
            complete,
            rate.rate_observations,
            bind_configured_coefficient_preconditioning(
                coefficient_preconditioning,
                _task_basis_source_coefficient_row_boundary(
                    source_case,
                    rows,
                ),
                rows.addresses.device,
            ),
        )
    rng_devices = (
        list(range(torch.cuda.device_count()))
        if device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=rng_devices), torch.no_grad():
        encoding = prepare_task_basis_document_encoding(
            estimator_model,
            packet,
        )
        workspace = task_basis_document_execution_workspace(
            estimator_model,
            encoding,
            physical_row_capacity=physical_row_capacity,
        )
        execution = execute_epsilon_ztc_candidate_spans(
            estimator_model,
            encoding,
            workspace.epsilon_ztc_encoder,
            physical_row_capacity=physical_row_capacity,
        )
    candidate_edges = (
        encoding.epsilon_ztc.relation.sequence.candidates.edge_positions
    )
    index = complete.layout.topology.index
    complete_edge_positions = torch.arange(
        index.child_positions.shape[0],
        dtype=torch.int64,
        device=index.child_positions.device,
    )
    match torch.equal(candidate_edges, complete_edge_positions):
        case True:
            pass
        case False:
            raise ValueError(
                "full-frontier epsilon-ZTC realization did not produce every "
                "present edge in complete CSR order"
            )
    return PackedBasisGraphField(
        values=torch.stack(
            (
                execution.deep.log_critical_epsilon,
                execution.deep.positive_precision,
            ),
            dim=1,
        ),
        index=index,
        field_node_positions=index.child_positions,
    )


def epsilon_ztc_complete_coefficient_row_pdf_from_full_frontier(
    estimator_model: TaskBasisSpectralTokenizer,
    source_authority: TaskBasisSourceValueAuthority,
    complete: CompleteTaskBasisDocuments,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
    configured_budget: int | UniformIntegerCoefficientRowBudgetDistribution,
    *,
    device: torch.device,
    physical_row_capacity: int,
) -> torch.Tensor:
    """Integrate a full-frontier production-B field over one budget law."""

    edge_field = complete_epsilon_ztc_edge_field_from_full_frontier(
        estimator_model,
        source_authority,
        complete,
        coefficient_preconditioning,
        device=device,
        physical_row_capacity=physical_row_capacity,
    )
    rate_measure = (
        coefficient_row_budget_distribution_log_epsilon_probability_measure(
            complete.layout.topology,
            complete.intrinsic_critical_epsilon,
            configured_budget,
        )
    )
    return epsilon_ztc_complete_coefficient_row_pdf(
        complete.layout.prepared.rows,
        edge_field,
        rate_measure,
    )


def estimator_epsilon_ztc_complete_coefficient_row_pdf(
    estimator: object,
    source_member: TaskBasisSourceMember,
    source_authority: TaskBasisSourceValueAuthority,
    complete: CompleteTaskBasisDocuments,
    configured_budget: int | UniformIntegerCoefficientRowBudgetDistribution,
    *,
    device: torch.device,
    physical_row_capacity: int,
) -> torch.Tensor:
    """Choose current or frozen estimator authority outside PDF algebra."""

    from codec.frozen_epsilon_ztc_online_runtime import (
        FrozenEpsilonZTCOnlineRuntime,
    )

    match estimator:
        case TaskBasisSpectralTokenizer() as current_model:
            model = current_model
            preconditioning = source_member.coefficient_preconditioning
        case FrozenEpsilonZTCOnlineRuntime(
            model=frozen_model,
            retained_source_members=retained_members,
        ):
            model = frozen_model
            retained_member = task_basis_source_member_by_name(
                retained_members,
                source_member.name,
            )
            match (
                retained_member.source_member_authority_sha256
                == source_member.source_member_authority_sha256
            ):
                case True:
                    preconditioning = (
                        retained_member.coefficient_preconditioning
                    )
                case _:
                    raise ValueError(
                        "frozen epsilon-ZTC retained source authority differs "
                        f"from current source member {source_member.name!r}"
                    )
        case unsupported:
            raise TypeError(
                "unsupported epsilon-ZTC estimator authority "
                f"{unsupported!r}"
            )
    return epsilon_ztc_complete_coefficient_row_pdf_from_full_frontier(
        model,
        source_authority,
        complete,
        preconditioning,
        configured_budget,
        device=device,
        physical_row_capacity=physical_row_capacity,
    )


def materialize_task_basis_source_values(
    source_case: TaskBasisSourceCase,
    source: object,
    planned: object,
    complete_row_storage_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Request arbitrary complete rows through the selected source case."""

    match source_case, planned:
        case AudioChirpletConfig() as chirplet, PlannedAudioChirpletSource() as plan:
            return materialize_planned_audio_chirplet_rows(
                plan,
                request_planned_audio_chirplet_rows(
                    plan,
                    complete_row_storage_positions,
                ),
                chirplet,
                device=device,
            )
        case HaarTaskBasisConfig(), HaarTaskBasisSourcePlan() as plan:
            return materialize_requested_haar_task_basis_values(
                source,
                plan,
                compile_requested_haar_task_basis_values(
                    plan,
                    complete_row_storage_positions,
                ),
            )
        case MotionChirpletConfig(), FiniteProductSourceDocumentPlan() as plan:
            request = compile_requested_finite_product_task_basis_values(
                plan,
                complete_row_storage_positions,
            )
            return materialize_requested_finite_product_task_basis_values(
                plan,
                request,
                acquire_requested_motion_source_values(plan, request, device),
            )
        case PulseEchoConfig(), FiniteProductSourceDocumentPlan() as plan:
            request = compile_requested_finite_product_task_basis_values(
                plan,
                complete_row_storage_positions,
            )
            return materialize_requested_finite_product_task_basis_values(
                plan,
                request,
                acquire_requested_pulse_echo_source_values(
                    source,
                    plan,
                    request,
                    device,
                ),
            )
        case unsupported:
            raise TypeError(f"unsupported planned task-basis source {unsupported!r}")


def _measure_task_basis_source_complete_statistics(
    source_case: TaskBasisSourceCase,
    source: object,
    planned: object,
    device: torch.device,
    maximum_rows_per_cover: int,
):
    """Sweep complete values into the one compact row-energy authority."""

    complete_layout = _task_basis_source_complete_layout(source_case, planned)
    rows = complete_layout.prepared.rows
    row_count = rows.addresses.shape[0]
    row_energy = torch.empty(
        row_count,
        dtype=torch.float32,
        device=rows.addresses.device,
    )
    for begin in range(0, row_count, maximum_rows_per_cover):
        positions = torch.arange(
            begin,
            min(begin + maximum_rows_per_cover, row_count),
            dtype=torch.int64,
            device=rows.addresses.device,
        )
        values = materialize_task_basis_source_values(
            source_case,
            source,
            planned,
            positions,
            device,
        )
        row_energy.index_copy_(
            0,
            positions,
            live_row_energy(
                values,
                rows.valid_counts.index_select(0, positions),
            ),
        )
    return complete_task_basis_coefficient_statistics(
        row_energy,
        complete_layout,
    )


def _realize_task_basis_complete_coefficient_pdf(
    source_member: TaskBasisSourceMember,
    source: object,
    planned: object,
    selection: CoefficientRowSelectionPreparation,
    replay_seed: int,
    complete: object,
    runtime: object,
    device: torch.device,
    maximum_rows_per_cover: int,
) -> tuple[torch.Tensor, object]:
    source_case = source_member.source_case
    complete_layout = complete.layout
    producer = selection.complete_coefficient_pdf_producer
    match producer, source_case, source, planned:
        case UniformCompleteCoefficientRowPDFProducer(), _, _, _:
            return (
                uniform_complete_coefficient_row_pdf(
                    complete_layout.prepared.rows
                ),
                (),
            )
        case (
            FineToCoarseLogLinearCompleteCoefficientRowPDFProducer(),
            _,
            _,
            _,
        ):
            return (
                fine_to_coarse_log_linear_complete_coefficient_row_pdf(
                    complete_layout.prepared.rows,
                    _task_basis_source_identities(source_case, planned),
                    replay_seed=replay_seed,
                ),
                (),
            )
        case (
            OpusRateTelescopeCompleteCoefficientRowPDFProducer(),
            AudioChirpletConfig() as chirplet,
            AudioChirpletRateAuthorityPopulation() as population,
            PlannedAudioChirpletSource() as audio,
        ):
            return realize_planned_audio_chirplet_complete_coefficient_pdf(
                population,
                audio,
                chirplet,
                device,
                maximum_rows_per_cover,
            )
        case (
            FrozenCatalogEpsilonZTCCompleteCoefficientRowPDFProducer(),
            _,
            _,
            _,
        ):
            match runtime:
                case FrozenEpsilonZTCCatalog() as catalog:
                    pass
                case unsupported:
                    raise TypeError(
                        "frozen-catalog coefficient PDF producer requires "
                        "one resolved catalog runtime, got "
                        f"{unsupported!r}"
                    )
            source_identities = _task_basis_source_identities(
                source_case,
                planned,
            )
            document_count = (
                complete_layout.prepared.rows.document_offsets.shape[0] - 1
            )
            match tuple(source_identities.shape):
                case (identity_count,) if identity_count == document_count:
                    pass
                case unsupported:
                    raise ValueError(
                        "frozen-catalog coefficient PDF requires one source "
                        "identity per packed document, got "
                        f"{unsupported!r} for {document_count} documents"
                    )
            host_source_identities = source_identities.to(device="cpu")
            edge_field = bind_frozen_epsilon_ztc_edge_fields(
                catalog,
                source_member_name=source_member.name,
                source_identities=tuple(
                    int(source_identity)
                    for source_identity in host_source_identities
                ),
                source_member_authority_sha256=(
                    source_member.source_member_authority_sha256
                ),
                complete_layout=complete_layout,
                device=device,
            )
            rate_measure = (
                coefficient_row_budget_distribution_log_epsilon_probability_measure(
                    complete_layout.topology,
                    complete.intrinsic_critical_epsilon,
                    selection.coefficient_row_budget,
                )
            )
            return (
                epsilon_ztc_complete_coefficient_row_pdf(
                    complete_layout.prepared.rows,
                    edge_field,
                    rate_measure,
                ),
                (),
            )
        case (
            CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer(),
            _,
            _,
            _,
        ) | (
            FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer(),
            _,
            _,
            _,
        ):
            return (
                estimator_epsilon_ztc_complete_coefficient_row_pdf(
                    runtime,
                    source_member,
                    TaskBasisSourceValueAuthority(
                        source_case,
                        source,
                        planned,
                    ),
                    complete,
                    selection.coefficient_row_budget,
                    device=device,
                    physical_row_capacity=maximum_rows_per_cover,
                ),
                (),
            )
        case unsupported:
            raise TypeError(
                "unsupported complete coefficient-row PDF producer and "
                f"planned source {unsupported!r}"
            )


def realize_task_basis_source(
    source_member: TaskBasisSourceMember,
    source: object,
    planned: object,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    complete_coefficient_pdf_runtime: object,
    device: torch.device,
    *,
    maximum_rows_per_cover: int,
) -> RealizedTaskBasisSource:
    """Realize source statistics and one external prior exactly once."""

    source_case = source_member.source_case
    complete_layout = _task_basis_source_complete_layout(source_case, planned)
    statistics = _measure_task_basis_source_complete_statistics(
        source_case,
        source,
        planned,
        device,
        maximum_rows_per_cover,
    )
    complete = complete_task_basis_documents_from_statistics(
        complete_layout,
        statistics,
    )
    complete_pdf, prior_evidence = _realize_task_basis_complete_coefficient_pdf(
        source_member,
        source,
        planned,
        selection_preparation,
        selection_replay_seed,
        complete,
        complete_coefficient_pdf_runtime,
        device,
        maximum_rows_per_cover,
    )
    return RealizedTaskBasisSource(
        source_authority=TaskBasisSourceValueAuthority(
            source_case,
            source,
            planned,
        ),
        complete=complete,
        complete_coefficient_pdf=complete_pdf,
        prior_evidence=prior_evidence,
    )


def prepare_realized_task_basis_source_autoencoding(
    realized: RealizedTaskBasisSource,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
    *,
    device: torch.device,
) -> PreparedTaskBasisAutoencoding:
    """Draw one scalar budget from an already-realized source authority."""

    match realized:
        case RealizedTaskBasisSource(
            TaskBasisSourceValueAuthority(
                source_case,
                source,
                source_plan,
            ) as source_authority,
            complete,
            complete_coefficient_pdf,
            prior_evidence,
        ):
            pass
    complete_layout = complete.layout
    source_identities = _task_basis_source_identities(
        source_case,
        source_plan,
    )
    budgets = document_coefficient_row_budgets(
        source_identities,
        selection_preparation.coefficient_row_budget,
        replay_seed=selection_replay_seed,
        device=complete_layout.prepared.rows.addresses.device,
    )
    selection = CoefficientRowPDFSelection(
        coefficient_row_budget=budgets,
        complete_coefficient_pdf=complete_coefficient_pdf,
    )
    selected_layout = select_coefficient_row_pdf_budget(
        complete_layout,
        selection,
        source_identities,
        replay_seed=selection_replay_seed,
    )
    target, selection_rate = materialize_selected_task_basis_documents(
        complete,
        selected_layout,
        materialize_task_basis_source_values(
            source_case,
            source,
            source_plan,
            selected_layout.complete_row_storage_positions,
            device,
        ),
        selection.coefficient_row_budget,
    )
    boundary = _task_basis_source_coefficient_row_boundary(
        source_case,
        complete_layout.prepared.rows,
    )
    return PreparedTaskBasisAutoencoding(
        source_authority=source_authority,
        complete_statistics=complete.statistics,
        target=target,
        selection_rate=selection_rate,
        encoder=task_basis_encoder_packet(
            target,
            complete,
            selection_rate.rate_observations,
            bind_configured_coefficient_preconditioning(
                coefficient_preconditioning,
                boundary,
                target.rows.values.device,
            ),
        ),
        prior_evidence=prior_evidence,
    )


def materialize_task_basis_microbatch_values(
    prepared: PreparedTaskBasisMicrobatch,
    complete_row_storage_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Read one packed decoder span from its source-owned planned relations."""

    packet = prepared.packed.encoder
    route = prepared.packed.complete_row_route
    positions = complete_row_storage_positions.to(
        dtype=torch.int64,
        device=packet.rows.values.device,
    )
    overlay = prepare_basis_complete_row_value_overlay(
        packet.rows,
        packet.content_layout,
        positions,
    )
    absent_positions = overlay.absent_complete_row_storage_positions
    absent_values = packet.rows.values.new_zeros(
        (absent_positions.shape[0], packet.rows.values.shape[1])
    )
    source_positions = torch.searchsorted(
        route.source_complete_row_offsets[1:],
        absent_positions,
        right=True,
    )
    for source_position, authority in enumerate(
        prepared.source_authorities
    ):
        member_positions = torch.nonzero(
            source_positions.eq(source_position)
        ).flatten()
        match member_positions.shape[0]:
            case 0:
                pass
            case _:
                match authority:
                    case TaskBasisSourceValueAuthority(
                        source_case,
                        source,
                        source_plan,
                    ):
                        pass
                member_values = materialize_task_basis_source_values(
                    source_case,
                    source,
                    source_plan,
                    absent_positions.index_select(0, member_positions)
                    - route.source_complete_row_offsets[source_position],
                    device,
                )
                absent_values[
                    member_positions,
                    : member_values.shape[1],
                ] = member_values
    return materialize_basis_complete_row_value_overlay_(
        overlay,
        absent_values,
    )


def _materialize_prepared_task_basis_values(
    prepared: PreparedTaskBasisAutoencoding,
    complete_row_storage_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Overlay selected values and acquire only absent source rows."""

    positions = complete_row_storage_positions.to(
        dtype=torch.int64,
        device=prepared.encoder.rows.values.device,
    )
    overlay = prepare_basis_complete_row_value_overlay(
        prepared.encoder.rows,
        prepared.encoder.content_layout,
        positions,
    )
    match prepared.source_authority, overlay.absent_request_positions.shape[0]:
        case _, 0:
            absent_values = prepared.encoder.rows.values.new_empty(
                (0, prepared.encoder.rows.values.shape[1])
            )
        case TaskBasisSourceValueAuthority(
            source_case,
            source,
            source_plan,
        ), _:
            absent_values = materialize_task_basis_source_values(
                source_case,
                source,
                source_plan,
                overlay.absent_complete_row_storage_positions,
                device,
            )
    return materialize_basis_complete_row_value_overlay_(
        overlay,
        absent_values,
    )


class ConditionedTaskBasisMetricAccumulator(NamedTuple):
    """One common metric fold plus one source-owned evaluation fold."""

    coefficient: TaskBasisCoefficientMetricAccumulator
    coordinate_names: tuple[str, ...]
    coordinate_operands: object
    source_identities: torch.Tensor
    source_evaluation: object


class ConditionedTaskBasisEvaluationSummary(NamedTuple):
    """Final common coefficient metrics and opaque source-owned products."""

    coefficient: TaskBasisCoefficientMetricSummary
    source_evaluation: object


def allocate_conditioned_task_basis_metric_accumulator(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    decoded_geometry: object,
    *,
    maximum_rows_per_cover: int,
    device: torch.device,
) -> ConditionedTaskBasisMetricAccumulator:
    """Allocate the one common and one source-owned decoder-span fold."""

    target = prepared.target
    match prepared.source_authority:
        case TaskBasisSourceValueAuthority(
            _,
            _,
            source_plan,
        ):
            pass
    match source_case, source_plan:
        case (
            AudioChirpletConfig(),
            PlannedAudioChirpletSource(selection=selection),
        ):
            source_identities = selection.source_schedule.sample_ids
            functional = recovered_audio_chirplet_functional(target.geometry)
            coordinate_names = (
                "window_family",
                "time",
                "signed_frequency",
                "chirp_rate",
            )
            coordinate_operands = (
                functional,
                audio_chirplet_positions_by_packed_ordinal(
                    functional.window_document_offsets,
                    functional.window_family_ordinals,
                ),
                audio_chirplet_positions_by_packed_ordinal(
                    functional.chirp_rate_document_offsets,
                    functional.chirp_rate_ordinals,
                ),
            )
            source_evaluation = allocate_audio_chirplet_evaluation_accumulator(
                decoded_geometry,
                prepared.encoder.complete_layout,
            )
        case (
            HaarTaskBasisConfig(),
            HaarTaskBasisSourcePlan(source_identities=source_identities),
        ):
            geometry = haar_synthesis_geometry(target.geometry)
            field = geometry.sampled_field
            coordinate_names = (
                "basis_round",
                "row",
                "column",
                "orientation",
            )
            coordinate_operands = torch.stack(
                (
                    geometry.levels.clamp_min(1),
                    field.domain_extents[:, 0].clamp_min(1),
                    field.domain_extents[:, 1].clamp_min(1),
                    torch.full_like(geometry.levels, 3),
                ),
                dim=1,
            )
            source_evaluation = (
                allocate_haar_task_basis_interpretation_accumulator(
                    target.geometry,
                    decoded_geometry,
                )
            )
        case MotionChirpletConfig(), FiniteProductSourceDocumentPlan() as fields:
            source_identities = fields.source_identities
            coordinate_names = (
                "block_ordinal",
                "time_frequency",
                "vertical_frequency",
                "horizontal_frequency",
                "time_chirp_rate_q16",
                "vertical_chirp_rate_q16",
                "horizontal_chirp_rate_q16",
            )
            coordinate_operands = (
                finite_product_chirplet_metric_coordinate_scales(
                    prepared.encoder.complete_layout,
                )
            )
            source_evaluation = (
                allocate_finite_product_chirplet_evaluation_accumulator(
                    fields.source_identities,
                    prepared.encoder.complete_layout,
                    decoded_geometry,
                    support_axis_names=(
                        "time_frame",
                        "vertical",
                        "horizontal",
                    ),
                    temporal_axis_names=("time_frame",),
                )
            )
        case PulseEchoConfig(), FiniteProductSourceDocumentPlan() as fields:
            source_identities = fields.source_identities
            coordinate_names = (
                "block_ordinal",
                "slow_frequency",
                "fast_frequency",
                "elevation_frequency",
                "azimuth_frequency",
                "slow_chirp_rate_q16",
                "fast_chirp_rate_q16",
                "elevation_chirp_rate_q16",
                "azimuth_chirp_rate_q16",
            )
            coordinate_operands = (
                finite_product_chirplet_metric_coordinate_scales(
                    prepared.encoder.complete_layout,
                )
            )
            source_evaluation = (
                allocate_finite_product_chirplet_evaluation_accumulator(
                    fields.source_identities,
                    prepared.encoder.complete_layout,
                    decoded_geometry,
                    support_axis_names=(
                        "slow_time_sample",
                        "fast_time_sample",
                        "elevation",
                        "azimuth",
                    ),
                    temporal_axis_names=(
                        "slow_time_sample",
                        "fast_time_sample",
                    ),
                )
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis metric source case {unsupported!r}"
            )
    accumulator = ConditionedTaskBasisMetricAccumulator(
        allocate_task_basis_coefficient_metric_accumulator(
            target,
            prepared.complete_statistics,
            prepared.encoder.complete_layout,
            prepared.encoder.content_layout,
            coordinate_count=len(coordinate_names),
        ),
        coordinate_names,
        coordinate_operands,
        source_identities,
        source_evaluation,
    )
    complete_layout = prepared.encoder.complete_layout
    row_count = complete_layout.rows.addresses.shape[0]
    for begin in range(0, row_count, maximum_rows_per_cover):
        positions = torch.arange(
            begin,
            min(begin + maximum_rows_per_cover, row_count),
            dtype=torch.int64,
            device=complete_layout.rows.addresses.device,
        )
        target_values = _materialize_prepared_task_basis_values(
            prepared,
            positions,
            device,
        )
        target_layout = select_basis_layout_positions(
            complete_layout,
            positions,
        )
        normalized_coordinates = _normalized_task_basis_metric_coordinates(
            source_case,
            coordinate_operands,
            target_layout,
        )
        accumulate_task_basis_coefficient_metric_baseline_cover_(
            accumulator.coefficient,
            target_values,
            target_layout,
            normalized_coordinates,
        )
        match source_case, source_evaluation:
            case (
                HaarTaskBasisConfig(),
                HaarTaskBasisInterpretationAccumulator() as state,
            ):
                accumulate_haar_task_basis_interpretation_target_cover_(
                    state,
                    target_values,
                    target_layout,
                )
            case _:
                pass
    return accumulator


def _normalized_task_basis_metric_coordinates(
    source_case: TaskBasisSourceCase,
    coordinate_operands: object,
    layout: PackedBasisLayout,
) -> torch.Tensor:
    """Apply the selected task's coordinate functional to one intact layout."""

    rows = layout.rows
    match source_case, coordinate_operands:
        case AudioChirpletConfig(), (functional, window_positions, rate_positions):
            return normalized_audio_chirplet_metric_coordinates(
                functional,
                window_positions,
                rate_positions,
                rows.document_ids,
                rows.addresses,
            )
        case (
            HaarTaskBasisConfig() | MotionChirpletConfig() | PulseEchoConfig(),
            torch.Tensor() as scales,
        ):
            return rows.addresses.to(torch.float64) / (
                scales.index_select(0, rows.document_ids).to(torch.float64)
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis metric coordinate operands {unsupported!r}"
            )


def accumulate_conditioned_task_basis_metric_span_(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    accumulator: ConditionedTaskBasisMetricAccumulator,
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
) -> None:
    """Fold one decoder-owned row span into the common task metric state."""

    target_values = _materialize_prepared_task_basis_values(
        prepared,
        reconstruction_layout.complete_row_storage_positions,
        reconstruction_values.device,
    )
    population_sigmas = coefficient_population_sigmas(
        reconstruction_layout.population_sigma,
        reconstruction_layout.population_sigma_positions,
        target_values,
    )
    cover = basis_coefficient_metric_cover(
        target_values,
        reconstruction_values,
        reconstruction_layout,
        population_sigmas,
    )
    normalized_coordinates = _normalized_task_basis_metric_coordinates(
        source_case,
        accumulator.coordinate_operands,
        cover.layout,
    )
    accumulate_task_basis_coefficient_metric_cover_(
        accumulator.coefficient,
        cover,
        normalized_coordinates,
    )
    match source_case, accumulator.source_evaluation:
        case AudioChirpletConfig(), AudioChirpletEvaluationAccumulator() as state:
            accumulate_audio_chirplet_evaluation_span_(
                state,
                cover,
            )
        case HaarTaskBasisConfig(), HaarTaskBasisInterpretationAccumulator() as state:
            accumulate_haar_task_basis_interpretation_span_(
                state,
                reconstruction_values,
                reconstruction_layout,
            )
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductChirpletEvaluationAccumulator() as state,
        ):
            accumulate_finite_product_chirplet_evaluation_span_(state, cover)
        case unsupported:
            raise TypeError(
                f"unsupported task-basis source evaluation state {unsupported!r}"
            )


def finalize_conditioned_task_basis_metric_accumulator(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    accumulator: ConditionedTaskBasisMetricAccumulator,
) -> ConditionedTaskBasisEvaluationSummary:
    """Finalize both folds without rebuilding a coefficient packet."""

    match source_case, accumulator.source_evaluation:
        case AudioChirpletConfig(), AudioChirpletEvaluationAccumulator() as state:
            source_evaluation = finalize_audio_chirplet_evaluation_accumulator(
                state
            )
        case HaarTaskBasisConfig(), HaarTaskBasisInterpretationAccumulator() as state:
            source_evaluation = finalize_haar_task_basis_interpretation(
                state,
                accumulator.source_identities,
                prepared.complete_statistics.support_rms,
            )
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductChirpletEvaluationAccumulator() as state,
        ):
            source_evaluation = (
                finalize_finite_product_chirplet_evaluation_accumulator(state)
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis source evaluation state {unsupported!r}"
            )
    return ConditionedTaskBasisEvaluationSummary(
        finalize_task_basis_coefficient_metric_accumulator(
            accumulator.coefficient,
            accumulator.coordinate_names,
        ),
        source_evaluation,
    )


def conditioned_task_basis_metric_relation(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    evaluation: ConditionedTaskBasisEvaluationSummary,
) -> TaskMetricRelation:
    target = prepared.target
    conditioning_energy = target.retained_coefficient_energy
    summary = evaluation.coefficient
    source_plan = prepared.source_authority.source_plan
    match source_case, source_plan, evaluation.source_evaluation:
        case (
            AudioChirpletConfig(),
            PlannedAudioChirpletSource(selection=selection),
            AudioChirpletEvaluationSummary() as source,
        ):
            source_identities = selection.source_schedule.sample_ids
            measured = audio_chirplet_task_metric_relation(
                prepared,
                selection,
                conditioning_energy,
                summary,
                source.time_metric,
            )
        case (
            HaarTaskBasisConfig(),
            HaarTaskBasisSourcePlan(source_identities=source_identities),
            TaskBasisInterpretation(),
        ):
            measured = haar_task_metric_relation(
                source_identities,
                summary,
            )
        case (
            MotionChirpletConfig(),
            FiniteProductSourceDocumentPlan(
                source_identities=source_identities,
            ),
            FiniteProductChirpletEvaluationSummary() as source,
        ):
            measured = motion_chirplet_task_metric_relation(
                source_identities,
                summary,
                source,
            )
        case (
            PulseEchoConfig(),
            FiniteProductSourceDocumentPlan(
                source_identities=source_identities,
            ),
            FiniteProductChirpletEvaluationSummary() as source,
        ):
            measured = pulse_echo_task_metric_relation(
                source_identities,
                summary,
                source,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")
    selection_rate = prepared.selection_rate
    return measured._replace(
        tables=(
            *measured.tables,
            realized_coefficient_selection_metric_table(
                source_identities,
                selection_rate,
            ),
            epsilon_rate_observation_metric_table(
                source_identities,
                selection_rate,
            ),
        ),
    )


def task_basis_evaluation_context(
    source_case: TaskBasisSourceCase,
) -> Mapping[str, object]:
    match source_case:
        case AudioChirpletConfig():
            return {
                "secondary_interpretation": (
                    "source_assigned_canonical_dual_audio_chirplet_"
                    "synthesis_v2"
                ),
                "presentation": (
                    "sampled_waveform_amplitude_after_source_assigned_"
                    "chirplet_canonical_dual"
                ),
            }
        case HaarTaskBasisConfig():
            return {
                "secondary_interpretation": (
                    "orthonormal_haar_2d_inverse_synthesis_raster_amplitude"
                ),
                "presentation": (
                    "raster_amplitude_after_orthonormal_haar_2d_"
                    "inverse_synthesis"
                ),
                "transform": "haar",
            }
        case MotionChirpletConfig():
            return {
                "secondary_interpretation": (
                    MOTION_FIELD_SOURCE_FORM_FUNCTIONAL
                ),
                "presentation": MOTION_FIELD_PRESENTATION_FUNCTIONAL,
            }
        case PulseEchoConfig():
            return {
                "secondary_interpretation": (
                    PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL
                ),
                "presentation": (
                    PULSE_ECHO_PROJECTED_PRESENTATION_FUNCTIONAL
                ),
            }
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def interpret_task_basis_output(
    source_case: TaskBasisSourceCase,
    evaluation_configuration: Mapping[str, object],
    source_authority: TaskBasisSourceValueAuthority,
    evaluation: ConditionedTaskBasisEvaluationSummary,
) -> TaskBasisInterpretation:
    match source_case, evaluation.source_evaluation:
        case AudioChirpletConfig(), AudioChirpletEvaluationSummary() as source:
            match source_authority.source_plan:
                case PlannedAudioChirpletSource(selection=selection):
                    target = sample_audio_chirplet_source_clips(
                        selection,
                        device=source.reconstruction.samples.values.device,
                    )
                case unsupported:
                    raise TypeError(
                        "audio interpretation has no planned source "
                        f"{unsupported!r}"
                    )
            return interpret_audio_chirplet_output(
                evaluation_configuration,
                target,
                source,
            )
        case HaarTaskBasisConfig(), TaskBasisInterpretation() as interpretation:
            return interpretation
        case (
            MotionChirpletConfig(),
            FiniteProductChirpletEvaluationSummary() as source,
        ):
            match source_authority.source_plan:
                case FiniteProductSourceDocumentPlan() as plan:
                    target = materialize_motion_evaluation_sampled_fields(
                        plan,
                        source.reconstruction.values.device,
                    )
                case unsupported:
                    raise TypeError(
                        "motion interpretation has no planned source "
                        f"{unsupported!r}"
                    )
            return interpret_finite_product_field_output(
                plan.source_identities,
                target,
                source,
                functional_name=MOTION_FIELD_SOURCE_FORM_FUNCTIONAL,
                temporal_axis_names=("time_frame",),
                temporal_axis_ordinals=(0,),
                support_axis_names=("vertical", "horizontal"),
                support_axis_ordinals=(1, 2),
            )
        case (
            PulseEchoConfig(),
            FiniteProductChirpletEvaluationSummary() as source,
        ):
            match (
                source_authority.source,
                source_authority.source_plan,
            ):
                case (
                    PulseEchoSource() as pulse_source,
                    FiniteProductSourceDocumentPlan() as plan,
                ):
                    target = materialize_pulse_echo_evaluation_sampled_fields(
                        pulse_source,
                        plan,
                        source.reconstruction.values.device,
                    )
                case unsupported:
                    raise TypeError(
                        "pulse-echo interpretation has no planned source "
                        f"{unsupported!r}"
                    )
            return interpret_finite_product_field_output(
                plan.source_identities,
                target,
                source,
                functional_name=PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL,
                temporal_axis_names=(
                    "slow_time_sample",
                    "fast_time_sample",
                ),
                temporal_axis_ordinals=(0, 1),
                support_axis_names=("elevation", "azimuth"),
                support_axis_ordinals=(2, 3),
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def publish_task_basis_evaluation_artifacts(
    source_case: TaskBasisSourceCase,
    source_case_identity: str,
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    operands = (
        device,
        interpretation,
        relation,
        selection_preparation,
        selection_replay_seed,
        representative_source_identities,
        source_case_identity,
        configuration,
    )
    match source_case:
        case AudioChirpletConfig():
            return publish_audio_chirplet_evaluation_artifacts(*operands)
        case HaarTaskBasisConfig():
            return publish_haar_task_basis_evaluation_artifacts(*operands)
        case MotionChirpletConfig():
            return publish_motion_field_evaluation_artifacts(*operands)
        case PulseEchoConfig():
            return publish_pulse_echo_projected_evaluation_artifacts(*operands)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


__all__ = [
    "ConditionedTaskBasisEvaluationSummary",
    "ConditionedTaskBasisMetricAccumulator",
    "accumulate_conditioned_task_basis_metric_span_",
    "allocate_conditioned_task_basis_metric_accumulator",
    "complete_epsilon_ztc_edge_field_from_full_frontier",
    "conditioned_task_basis_metric_relation",
    "epsilon_ztc_complete_coefficient_row_pdf_from_full_frontier",
    "estimator_epsilon_ztc_complete_coefficient_row_pdf",
    "finalize_conditioned_task_basis_metric_accumulator",
    "interpret_task_basis_output",
    "open_task_basis_source",
    "materialize_task_basis_microbatch_values",
    "materialize_task_basis_source_values",
    "plan_task_basis_source",
    "prepare_realized_task_basis_source_autoencoding",
    "prepare_task_basis_autoencoding_microbatch",
    "publish_task_basis_evaluation_artifacts",
    "realize_task_basis_source",
    "task_basis_evaluation_context",
]
