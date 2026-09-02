"""Named operations over the configured pure-data task-basis source case."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch

from codec.audio_chirplet_evaluation import (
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
    audio_chirplet_coefficient_row_boundary,
    compile_requested_audio_chirplet_task_basis_values,
    materialize_requested_audio_chirplet_task_basis_values,
    open_audio_chirplet_source,
    plan_audio_chirplet_source,
    realize_audio_chirplet_complete_coefficient_pdf,
)
from src.data.audio_chirplet_rate_authority import (
    AudioChirpletRateAuthorityPopulation,
    AudioChirpletRateAuthoritySelection,
    sample_audio_chirplet_source_clips,
)
from src.data.audio_chirplet_types import (
    AudioChirpletConfig,
)
from src.data.header import (
    AnalyzedTaskBasisSource,
    CompleteTaskBasisDocumentLayout,
    CoefficientPopulationPreconditioning,
    CoefficientRowSelectionPreparation,
    CoefficientRowPDFSelection,
    CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer,
    FineToCoarseLogLinearCompleteCoefficientRowPDFProducer,
    AudioChirpletSynthesisAccumulator,
    FiniteProductChirpletSynthesisAccumulator,
    FiniteProductSourceDocumentPlan,
    compile_finite_product_task_basis_source_blocks,
    compile_requested_finite_product_task_basis_values,
    PackedBasisLayout,
    PackedBasisGraphField,
    PackedAudioChirpletSynthesis,
    PackedSampledFields,
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisEvaluationMicrobatch,
    PreparedTaskBasisMicrobatch,
    PreparedTaskBasisSourceGroup,
    RealizedTaskBasisSource,
    FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer,
    OpusRateTelescopeCompleteCoefficientRowPDFProducer,
    TaskBasisSourceValueAuthority,
    TaskBasisMicrobatchSelection,
    TaskMetricRelation,
    TaskBasisCoefficientMetricAccumulator,
    TaskBasisCoefficientMetricSummary,
    accumulate_audio_chirplet_synthesis_span_,
    accumulate_task_basis_coefficient_metric_cover_,
    accumulate_task_basis_coefficient_metric_baseline_cover_,
    accumulate_finite_product_chirplet_evaluation_span_,
    allocate_task_basis_coefficient_metric_accumulator,
    allocate_audio_chirplet_synthesis_accumulator,
    allocate_finite_product_chirplet_evaluation_accumulator,
    basis_coefficient_metric_cover,
    coefficient_population_sigmas,
    coefficient_row_budget_distribution_log_epsilon_probability_measure,
    complete_coefficient_row_selection_layout,
    complete_task_basis_coefficient_statistics,
    complete_task_basis_documents_from_statistics,
    bind_configured_coefficient_preconditioning,
    document_coefficient_row_budgets,
    epsilon_ztc_complete_coefficient_row_pdf,
    finalize_task_basis_coefficient_metric_accumulator,
    finalize_audio_chirplet_synthesis_accumulator,
    finalize_finite_product_chirplet_evaluation_accumulator,
    finite_product_chirplet_coefficient_row_boundary,
    fine_to_coarse_log_linear_complete_coefficient_row_pdf,
    live_row_energy,
    materialize_selected_task_basis_documents,
    materialize_basis_complete_row_value_overlay_,
    materialize_requested_finite_product_task_basis_values,
    pack_basis_encoder_packets,
    prepare_basis_complete_row_value_overlay,
    select_basis_layout_positions,
    select_coefficient_row_pdf_budget,
    task_basis_encoder_packet,
    task_basis_coordinate_metric_relation,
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
    materialize_requested_haar_task_basis_values,
    open_haar_task_basis_source,
    plan_haar_task_basis_source,
)
from src.data.motion_chirplet_source_documents import (
    MotionChirpletConfig,
    acquire_requested_motion_source_values,
    materialize_motion_evaluation_sampled_fields,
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

    analyzed_groups = []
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
        analyzed = analyze_task_basis_source(
            member,
            sources[member.name],
            planned,
            device,
            maximum_rows_per_cover=maximum_rows_per_cover,
        )
        analyzed_groups.append((member, analyzed))

    match selection_preparation.complete_coefficient_pdf_producer:
        case (
            CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer()
            | FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer()
        ):
            complete_pdfs = (
                estimator_epsilon_ztc_complete_coefficient_row_pdfs(
                    complete_coefficient_pdf_runtime,
                    tuple(member for member, _ in analyzed_groups),
                    tuple(analyzed for _, analyzed in analyzed_groups),
                    selection_preparation.coefficient_row_budget,
                    device=device,
                    physical_row_capacity=maximum_rows_per_cover,
                )
            )
            realized_groups = tuple(
                (
                    member,
                    RealizedTaskBasisSource(analyzed, complete_pdf, ()),
                )
                for (member, analyzed), complete_pdf in zip(
                    analyzed_groups,
                    complete_pdfs,
                    strict=True,
                )
            )
        case _:
            realized_groups = tuple(
                (
                    member,
                    realize_analyzed_task_basis_source(
                        member,
                        analyzed,
                        selection_preparation,
                        selection_replay_seed,
                        complete_coefficient_pdf_runtime,
                        device,
                        maximum_rows_per_cover=maximum_rows_per_cover,
                    ),
                )
                for member, analyzed in analyzed_groups
            )

    source_groups = []
    for member, realized in realized_groups:
        prepared = prepare_realized_task_basis_source_autoencoding(
            realized,
            selection_preparation,
            selection_replay_seed,
            member.coefficient_preconditioning,
            device=device,
        )
        source_groups.append(
            PreparedTaskBasisSourceGroup(
                member_name=member.name,
                prepared=prepared,
            )
        )
    return pack_prepared_task_basis_autoencodings(
        tuple(source_groups)
    ).microbatch


def pack_prepared_task_basis_autoencodings(
    source_groups: tuple[PreparedTaskBasisSourceGroup, ...],
) -> PreparedTaskBasisEvaluationMicrobatch:
    """Compose prepared source groups into the one heterogeneous model call."""

    document_member_names = tuple(
        source_group.member_name
        for source_group in source_groups
        for _ in range(
            source_group.prepared.encoder.rows.layout.document_offsets.shape[0]
            - 1
        )
    )
    return PreparedTaskBasisEvaluationMicrobatch(
        microbatch=PreparedTaskBasisMicrobatch(
            source_authorities=tuple(
                source_group.prepared.source_authority
                for source_group in source_groups
            ),
            packed=pack_basis_encoder_packets(
                tuple(
                    source_group.prepared.encoder
                    for source_group in source_groups
                )
            ),
            document_member_names=document_member_names,
        ),
        source_groups=source_groups,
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
        case HaarTaskBasisConfig(), HaarTaskBasisSourcePlan() as plan:
            return plan.complete_layout
        case (
            AudioChirpletConfig()
            | MotionChirpletConfig()
            | PulseEchoConfig(),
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
        case HaarTaskBasisConfig(), HaarTaskBasisSourcePlan() as plan:
            return plan.source_identities
        case (
            AudioChirpletConfig()
            | MotionChirpletConfig()
            | PulseEchoConfig(),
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


def _complete_frontier_task_basis_encoder_packet(
    analyzed: AnalyzedTaskBasisSource,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
    device: torch.device,
):
    """Materialize one complete frontier for later heterogeneous packing."""

    match analyzed:
        case AnalyzedTaskBasisSource(
            TaskBasisSourceValueAuthority(
                source_case,
                source,
                source_plan,
            ),
            complete,
            coefficient_row_boundary,
        ):
            pass
    rows = complete.layout.prepared.rows
    complete_row_positions = torch.arange(
        rows.addresses.shape[0],
        dtype=torch.int64,
        device=rows.addresses.device,
    )
    full_layout = complete_coefficient_row_selection_layout(complete.layout)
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
            rows.document_offsets.diff(),
        )
        return task_basis_encoder_packet(
            full_frontier,
            complete,
            rate.rate_observations,
            bind_configured_coefficient_preconditioning(
                coefficient_preconditioning,
                coefficient_row_boundary,
                rows.addresses.device,
            ),
        )


def complete_epsilon_ztc_edge_fields_from_full_frontiers(
    estimator_model: TaskBasisSpectralTokenizer,
    analyzed_sources: tuple[AnalyzedTaskBasisSource, ...],
    coefficient_preconditionings: tuple[
        CoefficientPopulationPreconditioning, ...
    ],
    *,
    device: torch.device,
    physical_row_capacity: int,
) -> tuple[PackedBasisGraphField, ...]:
    """Evaluate production deep/B once over all heterogeneous frontiers.

    Every complete coefficient row is materialized and presented in the one
    ordinary task-basis packet.  Candidate edges are consequently every
    present child edge whose accepted-parent prefix belongs to that complete
    frontier.  The estimator call is parallel over ragged bounded candidate
    spans; no sampled selector output is fed back into this prepass.
    """

    packets = tuple(
        _complete_frontier_task_basis_encoder_packet(
            analyzed,
            preconditioning,
            device,
        )
        for analyzed, preconditioning in zip(
            analyzed_sources,
            coefficient_preconditionings,
            strict=True,
        )
    )
    packet = pack_basis_encoder_packets(packets).encoder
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
    index = packet.complete_layout.topology.index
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
    values = torch.stack(
        (
            execution.deep.log_critical_epsilon,
            execution.deep.positive_precision,
        ),
        dim=1,
    )
    edge_counts = tuple(
        analyzed.complete.layout.topology.index.child_positions.shape[0]
        for analyzed in analyzed_sources
    )
    return tuple(
        PackedBasisGraphField(
            values=field_values,
            index=analyzed.complete.layout.topology.index,
            field_node_positions=(
                analyzed.complete.layout.topology.index.child_positions
            ),
        )
        for analyzed, field_values in zip(
            analyzed_sources,
            torch.split(values, edge_counts),
            strict=True,
        )
    )


def epsilon_ztc_complete_coefficient_row_pdfs_from_full_frontiers(
    estimator_model: TaskBasisSpectralTokenizer,
    analyzed_sources: tuple[AnalyzedTaskBasisSource, ...],
    coefficient_preconditionings: tuple[
        CoefficientPopulationPreconditioning, ...
    ],
    configured_budget: int | UniformIntegerCoefficientRowBudgetDistribution,
    *,
    device: torch.device,
    physical_row_capacity: int,
) -> tuple[torch.Tensor, ...]:
    """Integrate the one packed production-B field over each budget law."""

    edge_fields = complete_epsilon_ztc_edge_fields_from_full_frontiers(
        estimator_model,
        analyzed_sources,
        coefficient_preconditionings,
        device=device,
        physical_row_capacity=physical_row_capacity,
    )
    return tuple(
        epsilon_ztc_complete_coefficient_row_pdf(
            analyzed.complete.layout.prepared.rows,
            edge_field,
            coefficient_row_budget_distribution_log_epsilon_probability_measure(
                analyzed.complete.layout.topology,
                analyzed.complete.intrinsic_critical_epsilon,
                configured_budget,
            ),
        )
        for analyzed, edge_field in zip(
            analyzed_sources,
            edge_fields,
            strict=True,
        )
    )


def estimator_epsilon_ztc_complete_coefficient_row_pdfs(
    estimator: object,
    source_members: tuple[TaskBasisSourceMember, ...],
    analyzed_sources: tuple[AnalyzedTaskBasisSource, ...],
    configured_budget: int | UniformIntegerCoefficientRowBudgetDistribution,
    *,
    device: torch.device,
    physical_row_capacity: int,
) -> tuple[torch.Tensor, ...]:
    """Choose current or frozen estimator authority outside PDF algebra."""

    from codec.frozen_epsilon_ztc_online_runtime import (
        FrozenEpsilonZTCOnlineRuntime,
    )

    match estimator:
        case TaskBasisSpectralTokenizer() as current_model:
            model = current_model
            preconditionings = tuple(
                source_member.coefficient_preconditioning
                for source_member in source_members
            )
        case FrozenEpsilonZTCOnlineRuntime(
            model=frozen_model,
            retained_source_members=retained_members,
        ):
            model = frozen_model
            preconditionings = []
            for source_member in source_members:
                retained_member = task_basis_source_member_by_name(
                    retained_members,
                    source_member.name,
                )
                match (
                    retained_member.source_member_authority_sha256
                    == source_member.source_member_authority_sha256
                ):
                    case True:
                        preconditionings.append(
                            retained_member.coefficient_preconditioning
                        )
                    case _:
                        raise ValueError(
                            "frozen epsilon-ZTC retained source authority differs "
                            f"from current source member {source_member.name!r}"
                        )
            preconditionings = tuple(preconditionings)
        case unsupported:
            raise TypeError(
                "unsupported epsilon-ZTC estimator authority "
                f"{unsupported!r}"
            )
    return epsilon_ztc_complete_coefficient_row_pdfs_from_full_frontiers(
        model,
        analyzed_sources,
        preconditionings,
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
        case (
            AudioChirpletConfig() as chirplet,
            FiniteProductSourceDocumentPlan() as plan,
        ):
            return materialize_requested_audio_chirplet_task_basis_values(
                plan,
                compile_requested_audio_chirplet_task_basis_values(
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
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductSourceDocumentPlan() as plan,
        ):
            request = compile_requested_finite_product_task_basis_values(
                plan,
                complete_row_storage_positions,
            )
            source_blocks = compile_finite_product_task_basis_source_blocks(
                plan,
                request,
            )
            match source_case:
                case MotionChirpletConfig():
                    source_values = acquire_requested_motion_source_values(
                        plan,
                        source_blocks,
                        device,
                    )
                case PulseEchoConfig():
                    source_values = acquire_requested_pulse_echo_source_values(
                        source,
                        plan,
                        source_blocks,
                        device,
                    )
            return materialize_requested_finite_product_task_basis_values(
                plan,
                request,
                source_blocks,
                source_values,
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
    analyzed: AnalyzedTaskBasisSource,
    selection: CoefficientRowSelectionPreparation,
    replay_seed: int,
    runtime: object,
    device: torch.device,
    maximum_rows_per_cover: int,
) -> tuple[torch.Tensor, object]:
    match analyzed:
        case AnalyzedTaskBasisSource(
            TaskBasisSourceValueAuthority(
                source_case,
                source,
                planned,
            ),
            complete,
            _,
        ):
            pass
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
            FiniteProductSourceDocumentPlan() as audio,
        ):
            return realize_audio_chirplet_complete_coefficient_pdf(
                population,
                audio,
                chirplet,
                device,
                maximum_rows_per_cover,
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
                estimator_epsilon_ztc_complete_coefficient_row_pdfs(
                    runtime,
                    (source_member,),
                    (analyzed,),
                    selection.coefficient_row_budget,
                    device=device,
                    physical_row_capacity=maximum_rows_per_cover,
                )[0],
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
    """Analyze one planned source and realize its selected external prior."""

    return realize_analyzed_task_basis_source(
        source_member,
        analyze_task_basis_source(
            source_member,
            source,
            planned,
            device,
            maximum_rows_per_cover=maximum_rows_per_cover,
        ),
        selection_preparation,
        selection_replay_seed,
        complete_coefficient_pdf_runtime,
        device,
        maximum_rows_per_cover=maximum_rows_per_cover,
    )


def analyze_task_basis_source(
    source_member: TaskBasisSourceMember,
    source: object,
    planned: object,
    device: torch.device,
    *,
    maximum_rows_per_cover: int,
) -> AnalyzedTaskBasisSource:
    """Bind selection-invariant layout and complete statistics once."""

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
    return AnalyzedTaskBasisSource(
        source_authority=TaskBasisSourceValueAuthority(
            source_case,
            source,
            planned,
        ),
        complete=complete,
        coefficient_row_boundary=(
            _task_basis_source_coefficient_row_boundary(
                source_case,
                complete_layout.prepared.rows,
            )
        ),
    )


def realize_analyzed_task_basis_source(
    source_member: TaskBasisSourceMember,
    analyzed: AnalyzedTaskBasisSource,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    complete_coefficient_pdf_runtime: object,
    device: torch.device,
    *,
    maximum_rows_per_cover: int,
) -> RealizedTaskBasisSource:
    """Realize one selection-dependent prior over an analyzed source."""

    complete_pdf, prior_evidence = _realize_task_basis_complete_coefficient_pdf(
        source_member,
        analyzed,
        selection_preparation,
        selection_replay_seed,
        complete_coefficient_pdf_runtime,
        device,
        maximum_rows_per_cover,
    )
    return RealizedTaskBasisSource(
        analyzed=analyzed,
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
            AnalyzedTaskBasisSource(
                TaskBasisSourceValueAuthority(
                    source_case,
                    source,
                    source_plan,
                ) as source_authority,
                complete,
                coefficient_row_boundary,
            ),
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
                coefficient_row_boundary,
                target.rows.values.device,
            ),
        ),
        prior_evidence=prior_evidence,
    )


def materialize_task_basis_values(
    prepared: PreparedTaskBasisMicrobatch | PreparedTaskBasisAutoencoding,
    complete_row_storage_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Read rows from the one packed or singleton source-authority relation."""

    match prepared:
        case PreparedTaskBasisMicrobatch(
            packed=packed,
            source_authorities=source_authorities,
        ):
            packet = packed.encoder
            source_complete_row_offsets = (
                packed.complete_row_route.source_complete_row_offsets
            )
        case PreparedTaskBasisAutoencoding(
            source_authority=source_authority,
            encoder=packet,
        ):
            source_authorities = (source_authority,)
            source_complete_row_offsets = torch.stack(
                (
                    packet.complete_layout.rows.document_offsets.new_zeros(()),
                    packet.complete_layout.rows.document_offsets[-1],
                )
            )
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
        source_complete_row_offsets[1:],
        absent_positions,
        right=True,
    )
    for source_position, authority in enumerate(source_authorities):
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
                    - source_complete_row_offsets[source_position],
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


class ConditionedTaskBasisMetricAccumulator(NamedTuple):
    """One common metric fold plus one source-owned evaluation fold."""

    coefficient: TaskBasisCoefficientMetricAccumulator
    source_identities: torch.Tensor
    source_evaluation: object


class ConditionedTaskBasisEvaluationSummary(NamedTuple):
    """Final common coefficient metrics and opaque source-owned products."""

    coefficient: TaskBasisCoefficientMetricSummary
    source_identities: torch.Tensor
    source_evaluation: object


def _allocate_conditioned_task_basis_metric_accumulator(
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
            FiniteProductSourceDocumentPlan(
                source_authority=AudioChirpletRateAuthoritySelection() as selection,
            ),
        ):
            source_identities = selection.source_schedule.sample_ids
            source_evaluation = allocate_audio_chirplet_synthesis_accumulator(
                decoded_geometry,
            )
        case (
            HaarTaskBasisConfig(),
            HaarTaskBasisSourcePlan(source_identities=source_identities),
        ):
            source_evaluation = (
                allocate_haar_task_basis_interpretation_accumulator(
                    target.geometry,
                    decoded_geometry,
                )
            )
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductSourceDocumentPlan() as fields,
        ):
            source_identities = fields.source_identities
            source_evaluation = (
                allocate_finite_product_chirplet_evaluation_accumulator(
                    prepared.encoder.complete_layout,
                    decoded_geometry,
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
        ),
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
        target_values = materialize_task_basis_values(
            prepared,
            positions,
            device,
        )
        target_layout = select_basis_layout_positions(
            complete_layout,
            positions,
        )
        accumulate_task_basis_coefficient_metric_baseline_cover_(
            accumulator.coefficient,
            target_values,
            target_layout,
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


def _accumulate_conditioned_task_basis_metric_span_(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    accumulator: ConditionedTaskBasisMetricAccumulator,
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
) -> None:
    """Fold one decoder-owned row span into the common task metric state."""

    target_values = materialize_task_basis_values(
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
    accumulate_task_basis_coefficient_metric_cover_(
        accumulator.coefficient,
        cover,
    )
    match source_case, accumulator.source_evaluation:
        case AudioChirpletConfig(), AudioChirpletSynthesisAccumulator() as state:
            accumulate_audio_chirplet_synthesis_span_(
                state,
                cover.reconstruction_values,
                cover.layout,
            )
        case HaarTaskBasisConfig(), HaarTaskBasisInterpretationAccumulator() as state:
            accumulate_haar_task_basis_interpretation_span_(
                state,
                reconstruction_values,
                reconstruction_layout,
            )
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductChirpletSynthesisAccumulator() as state,
        ):
            accumulate_finite_product_chirplet_evaluation_span_(state, cover)
        case unsupported:
            raise TypeError(
                f"unsupported task-basis source evaluation state {unsupported!r}"
            )


def _finalize_conditioned_task_basis_metric_accumulator(
    source_case: TaskBasisSourceCase,
    prepared: PreparedTaskBasisAutoencoding,
    accumulator: ConditionedTaskBasisMetricAccumulator,
) -> ConditionedTaskBasisEvaluationSummary:
    """Finalize both folds without rebuilding a coefficient packet."""

    match source_case, accumulator.source_evaluation:
        case AudioChirpletConfig(), AudioChirpletSynthesisAccumulator() as state:
            source_evaluation = finalize_audio_chirplet_synthesis_accumulator(
                state
            )
        case HaarTaskBasisConfig(), HaarTaskBasisInterpretationAccumulator() as state:
            source_evaluation = finalize_haar_task_basis_interpretation(
                state,
                accumulator.source_identities,
            )
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductChirpletSynthesisAccumulator() as state,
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
        ),
        accumulator.source_identities,
        source_evaluation,
    )


def _prepared_source_case(
    source_group: PreparedTaskBasisSourceGroup,
) -> TaskBasisSourceCase:
    match source_group.prepared.source_authority:
        case TaskBasisSourceValueAuthority(source_case, _, _):
            return source_case


def _split_contiguous_packed_descriptor_document_groups(
    rows,
    document_counts: tuple[int, ...],
) -> tuple:
    """Project contiguous source groups without a row-sized routing relation."""

    group_counts = torch.tensor(
        document_counts,
        dtype=torch.int64,
        device=rows.document_row_offsets.device,
    )
    document_group_offsets = torch.cat(
        (
            group_counts.new_zeros(1),
            group_counts.cumsum(0),
        )
    )
    document_and_row_group_offsets = torch.stack(
        (
            document_group_offsets,
            rows.document_row_offsets.index_select(
                0,
                document_group_offsets,
            ),
        )
    ).to(device="cpu").tolist()
    document_group_offsets_host, row_group_offsets = (
        document_and_row_group_offsets
    )
    return tuple(
        rows._replace(
            values=rows.values[row_begin:row_limit],
            document_row_offsets=(
                rows.document_row_offsets[
                    document_begin : document_limit + 1
                ]
                - row_begin
            ),
        )
        for document_begin, document_limit, row_begin, row_limit in zip(
            document_group_offsets_host[:-1],
            document_group_offsets_host[1:],
            row_group_offsets[:-1],
            row_group_offsets[1:],
            strict=True,
        )
    )


def allocate_packed_conditioned_task_basis_metric_accumulators(
    prepared: PreparedTaskBasisEvaluationMicrobatch,
    decoded_geometry: object,
    *,
    maximum_rows_per_cover: int,
    device: torch.device,
) -> tuple[ConditionedTaskBasisMetricAccumulator, ...]:
    """Allocate terminal source-owned folds over one packed model relation."""

    document_counts = tuple(
        source_group.prepared.encoder.rows.layout.document_offsets.shape[0]
        - 1
        for source_group in prepared.source_groups
    )
    decoded_source_geometry = (
        _split_contiguous_packed_descriptor_document_groups(
            decoded_geometry,
            document_counts,
        )
    )
    accumulators = []
    for source_group, source_geometry in zip(
        prepared.source_groups,
        decoded_source_geometry,
        strict=True,
    ):
        source_prepared = source_group.prepared
        accumulators.append(
            _allocate_conditioned_task_basis_metric_accumulator(
                _prepared_source_case(source_group),
                source_prepared,
                source_geometry,
                maximum_rows_per_cover=maximum_rows_per_cover,
                device=device,
            )
        )
    return tuple(accumulators)


def accumulate_packed_conditioned_task_basis_metric_span_(
    prepared: PreparedTaskBasisEvaluationMicrobatch,
    accumulators: tuple[ConditionedTaskBasisMetricAccumulator, ...],
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
) -> None:
    """Partition one packed decoder span only at terminal metric ownership."""

    route = prepared.microbatch.packed.complete_row_route
    complete_positions = reconstruction_layout.complete_row_storage_positions
    source_positions = torch.searchsorted(
        route.source_complete_row_offsets[1:],
        complete_positions,
        right=True,
    )
    for source_position, (source_group, accumulator) in enumerate(
        zip(prepared.source_groups, accumulators, strict=True)
    ):
        span_positions = torch.nonzero(
            source_positions.eq(source_position)
        ).flatten()
        match span_positions.shape[0]:
            case 0:
                pass
            case _:
                source_prepared = source_group.prepared
                local_complete_positions = complete_positions.index_select(
                    0,
                    span_positions,
                ) - route.source_complete_row_offsets[source_position]
                local_layout = select_basis_layout_positions(
                    source_prepared.encoder.complete_layout,
                    local_complete_positions,
                )
                source_value_width = (
                    source_prepared.encoder.rows.values.shape[1]
                )
                _accumulate_conditioned_task_basis_metric_span_(
                    _prepared_source_case(source_group),
                    source_prepared,
                    accumulator,
                    reconstruction_values.index_select(
                        0,
                        span_positions,
                    )[:, :source_value_width],
                    local_layout,
                )


def finalize_packed_conditioned_task_basis_metric_accumulators(
    prepared: PreparedTaskBasisEvaluationMicrobatch,
    accumulators: tuple[ConditionedTaskBasisMetricAccumulator, ...],
) -> tuple[ConditionedTaskBasisEvaluationSummary, ...]:
    """Finalize each terminal source fold after the one packed model call."""

    return tuple(
        _finalize_conditioned_task_basis_metric_accumulator(
            _prepared_source_case(source_group),
            source_group.prepared,
            accumulator,
        )
        for source_group, accumulator in zip(
            prepared.source_groups,
            accumulators,
            strict=True,
        )
    )


def conditioned_task_basis_metric_relation(
    source_case_identity: str,
    evaluation: ConditionedTaskBasisEvaluationSummary,
) -> TaskMetricRelation:
    """Assemble the one source-neutral task-coefficient MSE/KL relation."""

    return task_basis_coordinate_metric_relation(
        evaluation.coefficient,
        evaluation.source_identities,
        basis_name=source_case_identity,
        scalar_axis_name="scalar_lane",
        retained_population_tables=(
            "document",
            "coefficient_component_histogram",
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
    source_authority: TaskBasisSourceValueAuthority,
    evaluation: ConditionedTaskBasisEvaluationSummary,
) -> TaskBasisInterpretation:
    match source_case, evaluation.source_evaluation:
        case AudioChirpletConfig(), PackedAudioChirpletSynthesis() as source:
            match source_authority.source_plan:
                case FiniteProductSourceDocumentPlan(
                    source_authority=(
                        AudioChirpletRateAuthoritySelection() as selection
                    ),
                ):
                    target = sample_audio_chirplet_source_clips(
                        selection,
                        device=source.samples.values.device,
                    )
                case unsupported:
                    raise TypeError(
                        "audio interpretation has no planned source "
                        f"{unsupported!r}"
                    )
            return interpret_audio_chirplet_output(
                target,
                source,
            )
        case HaarTaskBasisConfig(), TaskBasisInterpretation() as interpretation:
            return interpretation
        case (
            MotionChirpletConfig(),
            PackedSampledFields() as source,
        ):
            match source_authority.source_plan:
                case FiniteProductSourceDocumentPlan() as plan:
                    target = materialize_motion_evaluation_sampled_fields(
                        plan,
                        source.values.device,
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
            )
        case (
            PulseEchoConfig(),
            PackedSampledFields() as source,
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
                        source.values.device,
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
    "accumulate_packed_conditioned_task_basis_metric_span_",
    "allocate_packed_conditioned_task_basis_metric_accumulators",
    "analyze_task_basis_source",
    "complete_epsilon_ztc_edge_fields_from_full_frontiers",
    "conditioned_task_basis_metric_relation",
    "epsilon_ztc_complete_coefficient_row_pdfs_from_full_frontiers",
    "estimator_epsilon_ztc_complete_coefficient_row_pdfs",
    "finalize_packed_conditioned_task_basis_metric_accumulators",
    "interpret_task_basis_output",
    "open_task_basis_source",
    "materialize_task_basis_values",
    "materialize_task_basis_source_values",
    "pack_prepared_task_basis_autoencodings",
    "plan_task_basis_source",
    "prepare_realized_task_basis_source_autoencoding",
    "prepare_task_basis_autoencoding_microbatch",
    "publish_task_basis_evaluation_artifacts",
    "realize_task_basis_source",
    "realize_analyzed_task_basis_source",
    "task_basis_evaluation_context",
]
