"""Named operations over the configured pure-data task-basis source case."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import accumulate
from typing import NamedTuple

import torch

from codec.audio_chirplet_evaluation import (
    AUDIO_CHIRPLET_PRESENTATION_FUNCTIONAL,
    AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL,
    interpret_audio_chirplet_output,
    publish_audio_chirplet_evaluation_artifacts,
)
from codec.haar_task_basis_evaluation import (
    HAAR_PRESENTATION_FUNCTIONAL,
    HAAR_SOURCE_FORM_FUNCTIONAL,
    HaarTaskBasisReconstructionAccumulator,
    accumulate_haar_task_basis_reconstruction_span_,
    allocate_haar_task_basis_reconstruction_accumulator,
    finalize_haar_task_basis_reconstruction,
    interpret_haar_task_basis_output,
    publish_haar_task_basis_evaluation_artifacts,
)
from codec.finite_product_field_evaluation import (
    MOTION_FIELD_PRESENTATION_FUNCTIONAL,
    MOTION_FIELD_SOURCE_FORM_FUNCTIONAL,
    PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL,
    PULSE_ECHO_PROJECTED_PRESENTATION_FUNCTIONAL,
    publish_motion_field_evaluation_artifacts,
    publish_pulse_echo_projected_evaluation_artifacts,
)
from codec.field_temporal_metric_relation import (
    packed_field_source_form_interpretation,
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
    BasisAutoembeddingTensorPacket,
    CompleteTaskBasisDocuments,
    CompleteTaskBasisDocumentLayout,
    CoefficientPopulationPreconditioning,
    CoefficientRowSelectionPreparation,
    CoefficientRowPDFSelection,
    CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer,
    FineToCoarseLogLinearCompleteCoefficientRowPDFProducer,
    AudioChirpletSynthesisAccumulator,
    FiniteProductChirpletSynthesisAccumulator,
    FiniteProductSourceDocumentPlan,
    PackedCompactFiniteProductTaskBasisLayout,
    PackedHaarTransform,
    TextHaarTransform,
    accumulate_haar_raster_synthesis_span_,
    allocate_haar_raster_synthesis_accumulator,
    compile_finite_product_task_basis_source_blocks,
    compile_finite_product_task_basis_value_request,
    compile_compact_haar_task_basis_layout,
    compact_coefficient_row_pdf_race_prefix,
    compile_explicit_haar_task_basis_layout,
    complete_haar_document_support,
    fine_to_coarse_log_linear_compact_coefficient_row_pdf,
    PackedCompactHaarTaskBasisLayout,
    select_compact_haar_task_basis_layout,
    select_compact_finite_product_task_basis_layout,
    PackedBasisEncoderPackets,
    PackedBasisRowLayout,
    TaskBasisLayoutSelection,
    PackedBasisLayout,
    PackedBasisGraphField,
    PackedCoefficientPreconditioning,
    PackedAudioChirpletSynthesis,
    PackedSampledFields,
    PackedScalarLaneToRGBPresentation,
    packed_sampled_field_geometry,
    PreparedTaskBasisAutoencoding,
    PreparedTaskBasisEvaluationMicrobatch,
    PreparedTaskBasisMicrobatch,
    PreparedTaskBasisSourceGroup,
    PreparedTaskBasisTarget,
    select_packed_haar_transform_values,
    select_text_haar_transform_values,
    SelectedTaskBasisDocumentLayout,
    RealizedTaskBasisSource,
    FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer,
    SourceOwnedCompleteCoefficientRowPDFProducer,
    TaskBasisSourceValueAuthority,
    TaskBasisTerminalSourceForm,
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisValueMaterializationAuthority,
    TaskBasisMicrobatchSelection,
    TaskMetricRelation,
    TaskBasisCoefficientMetricAccumulator,
    TaskBasisCoefficientMetricSummary,
    accumulate_audio_chirplet_synthesis_span_,
    accumulate_task_basis_coefficient_metric_cover_,
    accumulate_task_basis_coefficient_metric_baseline_cover_,
    allocate_task_basis_coefficient_metric_accumulator,
    allocate_audio_chirplet_synthesis_accumulator,
    basis_coefficient_metric_cover,
    basis_rows_with_values,
    coefficient_population_sigmas,
    coefficient_row_budget_distribution_log_epsilon_probability_measure,
    complete_coefficient_row_selection_layout,
    complete_task_basis_documents_from_row_energy,
    bind_configured_coefficient_preconditioning,
    document_coefficient_row_budgets,
    epsilon_ztc_complete_coefficient_row_pdf,
    finalize_task_basis_coefficient_metric_accumulator,
    identity_scalar_lane_to_rgb_presentation,
    finalize_audio_chirplet_synthesis_accumulator,
    finalize_haar_raster_synthesis_accumulator,
    finite_product_chirplet_coefficient_row_boundary,
    fine_to_coarse_log_linear_complete_coefficient_row_pdf,
    haar_coefficient_row_boundary,
    HaarSynthesisGeometry,
    HaarTaskBasisConfig,
    HaarTaskBasisSourcePlan,
    HaarTaskBasisValueRequest,
    live_row_energy,
    materialize_selected_task_basis_documents,
    materialize_basis_complete_row_value_overlay_,
    materialize_requested_finite_product_task_basis_values,
    allocate_basis_autoembedding_packet,
    pack_basis_encoder_packets,
    prepare_basis_complete_row_value_overlay,
    select_basis_layout_positions,
    select_basis_row_layout_positions,
    slice_basis_layout_selection_document_span,
    select_coefficient_row_pdf_budget,
    task_basis_encoder_packet,
    task_basis_autoembedding_packet,
    task_basis_coordinate_metric_relation,
    task_basis_microbatch_source_groups,
    uniform_complete_coefficient_row_pdf,
    uniform_compact_coefficient_row_pdf,
    UniformCompleteCoefficientRowPDFProducer,
    UniformIntegerCoefficientRowBudgetDistribution,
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
from src.data.sources.dragon import (
    acquire_dragon_haar_transform,
    DragonHaarSourcePlan,
    DragonSource,
    dragon_source_configuration_from_mapping,
    open_source as open_dragon_source,
    plan_dragon_haar_source,
)
from src.data.raster_catalog_source import (
    acquire_raster_catalog_haar_transform,
    RasterCatalogSchedule,
    RasterCatalogSource,
    compile_raster_catalog_schedule,
    open_raster_catalog_source,
    raster_catalog_source_configuration_from_mapping,
    select_raster_catalog_schedule_interval,
)
from src.data.tinystories_source import (
    acquire_tinystories_haar_transform,
    TinyStoriesHaarSourcePlan,
    TinyStoriesSource,
    open_tinystories_source,
    plan_tinystories_haar_source,
    tinystories_source_configuration_from_mapping,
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
    match source_case:
        case AudioChirpletConfig():
            return open_audio_chirplet_source(
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
            )
        case HaarTaskBasisConfig():
            match source_configuration:
                case {
                    "case": (
                        "procedural_dragon_continuous_sheet_sampled_field_v2"
                    )
                }:
                    configuration = dragon_source_configuration_from_mapping(
                        dataset_configuration,
                        source_configuration,
                    )
                    return open_dragon_source(
                        configuration,
                        device=device,
                    )
                case {"case": "tinystories_text_source_v1"}:
                    configuration = tinystories_source_configuration_from_mapping(
                        dataset_configuration,
                        source_configuration,
                    )
                    return open_tinystories_source(
                        configuration,
                        pin_memory=device.type == "cuda",
                        device=device,
                    )
                case {"case": "immutable_raster_catalog_v3"}:
                    configuration = (
                        raster_catalog_source_configuration_from_mapping(
                            dataset_configuration,
                            source_configuration,
                        )
                    )
                    return open_raster_catalog_source(configuration)
                case unsupported:
                    raise TypeError(
                        f"unsupported Haar source configuration {unsupported!r}"
                    )
        case MotionChirpletConfig():
            return open_motion_chirplet_source(
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
            )
        case PulseEchoConfig():
            return open_pulse_echo_source(
                dataset_configuration=dataset_configuration,
                source_configuration=source_configuration,
            )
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
            layout_preparation=CompleteTaskBasisLayoutPreparation(),
        )
        analyzed = analyze_task_basis_source(
            member.source_case,
            sources[member.name],
            planned,
        )
        analyzed_groups.append((member, analyzed))

    realized_groups = tuple(
        zip(
            (member for member, _ in analyzed_groups),
            realize_analyzed_task_basis_sources(
                tuple(member for member, _ in analyzed_groups),
                tuple(analyzed for _, analyzed in analyzed_groups),
                selection_preparation,
                selection_replay_seed,
                complete_coefficient_pdf_runtime,
                device,
                maximum_rows_per_cover=maximum_rows_per_cover,
                retain_terminal_source_form=False,
            ),
            strict=True,
        )
    )

    prepared_groups = []
    for member, realized in realized_groups:
        prepared = prepare_realized_task_basis_source_autoencoding(
            realized,
            member.coefficient_preconditioning,
        )
        prepared_groups.append((member.name, prepared))
    return pack_prepared_task_basis_autoencodings(
        tuple(prepared_groups)
    ).microbatch


class PreparedTaskBasisAutoembeddingMicrobatch(NamedTuple):
    """One selected-only ragged packet and its source metric routing."""

    packet: BasisAutoembeddingTensorPacket
    member_names: tuple[str, ...]
    member_document_offsets: tuple[int, ...]


class CompleteTaskBasisLayoutPreparation(NamedTuple):
    """Request the complete explicit relation for full-frontier consumers."""


class BoundedTaskBasisLayoutPreparation(NamedTuple):
    """Request compact pre-value selection where the source can author it."""


def _complete_frontier_layout_requested(
    preparation: CompleteTaskBasisLayoutPreparation | BoundedTaskBasisLayoutPreparation,
) -> bool:
    match preparation:
        case CompleteTaskBasisLayoutPreparation():
            return True
        case BoundedTaskBasisLayoutPreparation():
            return False


class _PreparedTaskBasisAutoembeddingSourceGroup(NamedTuple):
    """One full source-group selection awaiting bounded value acquisition."""

    member: TaskBasisSourceMember
    planned: object
    selection: TaskBasisLayoutSelection
    preconditioning: PackedCoefficientPreconditioning


def _selected_only_layout_preparation(
    selection: CoefficientRowSelectionPreparation,
) -> CompleteTaskBasisLayoutPreparation | BoundedTaskBasisLayoutPreparation:
    match selection.complete_coefficient_pdf_producer:
        case (
            UniformCompleteCoefficientRowPDFProducer()
            | FineToCoarseLogLinearCompleteCoefficientRowPDFProducer()
            | SourceOwnedCompleteCoefficientRowPDFProducer()
        ):
            return BoundedTaskBasisLayoutPreparation()
        case _:
            return CompleteTaskBasisLayoutPreparation()


def prepare_task_basis_autoembedding_microbatch(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
    selections: tuple[TaskBasisMicrobatchSelection, ...],
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
    *,
    maximum_documents_per_value_acquisition: int,
    maximum_rows_per_cover: int,
) -> PreparedTaskBasisAutoembeddingMicrobatch:
    """Prepare one selection per full group, then acquire only its values in chunks.

    Planning, PDF/budget selection, population binding, metric routing, and
    final packet allocation are group-level relations. The physical capacity
    applies only after those relations exist, when requested coefficient values
    are acquired directly into their final packet rows. This retains one
    heterogeneous ragged 320-document relation without repeating policy work or
    manufacturing shard identities.
    """

    if maximum_documents_per_value_acquisition <= 0:
        raise ValueError("value acquisition document capacity must be positive")
    prepared_groups = []
    member_names = []
    member_document_offsets = [0]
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
            layout_preparation=_selected_only_layout_preparation(
                selection_preparation
            ),
            layout_template_cache=layout_template_cache,
        )
        layout_selection = _select_planned_task_basis_source_layout(
            member.source_case,
            sources[member.name],
            planned,
            selection_preparation,
            selection_replay_seed,
            device,
            maximum_rows_per_cover,
        )
        preconditioning = bind_configured_coefficient_preconditioning(
            member.coefficient_preconditioning,
            _task_basis_source_coefficient_row_boundary(
                member.source_case,
                planned,
                layout_selection.rows,
            ),
            device,
        )
        prepared_groups.append(
            _PreparedTaskBasisAutoembeddingSourceGroup(
                member,
                planned,
                layout_selection,
                preconditioning,
            )
        )
        member_names.append(member.name)
        member_document_offsets.append(
            member_document_offsets[-1] + len(group.source_identities)
        )

    allocation = allocate_basis_autoembedding_packet(
        tuple(group.selection.rows for group in prepared_groups),
        tuple(group.preconditioning for group in prepared_groups),
        value_scalar_capacity=max(
            _task_basis_source_value_scalar_capacity(
                group.member.source_case,
                group.planned,
            )
            for group in prepared_groups
        ),
        value_dtype=torch.float32,
    )
    for group_position, prepared in enumerate(prepared_groups):
        rows = prepared.selection.rows
        document_count = rows.document_offsets.shape[0] - 1
        if document_count <= maximum_documents_per_value_acquisition:
            selected_values = materialize_planned_task_basis_source_values(
                prepared.member.source_case,
                sources[prepared.member.name],
                prepared.planned,
                prepared.selection,
                (0, document_count),
                device,
            )
            destination = slice(
                allocation.group_row_offsets[group_position],
                allocation.group_row_offsets[group_position + 1],
            )
            allocation.packet.values[
                destination,
                : selected_values.shape[1],
            ].copy_(selected_values)
            del selected_values
            continue
        document_row_offsets = rows.document_offsets.to(
            device="cpu"
        ).tolist()
        for begin in range(
            0,
            document_count,
            maximum_documents_per_value_acquisition,
        ):
            limit = min(
                begin + maximum_documents_per_value_acquisition,
                document_count,
            )
            row_begin = document_row_offsets[begin]
            row_limit = document_row_offsets[limit]
            chunk_selection = slice_basis_layout_selection_document_span(
                prepared.selection,
                (begin, limit),
                (row_begin, row_limit),
            )
            selected_values = materialize_planned_task_basis_source_values(
                prepared.member.source_case,
                sources[prepared.member.name],
                prepared.planned,
                chunk_selection,
                (begin, limit),
                device,
            )
            destination = slice(
                allocation.group_row_offsets[group_position] + row_begin,
                allocation.group_row_offsets[group_position] + row_limit,
            )
            allocation.packet.values[
                destination,
                : selected_values.shape[1],
            ].copy_(selected_values)
            del selected_values
    return PreparedTaskBasisAutoembeddingMicrobatch(
        packet=allocation.packet,
        member_names=tuple(member_names),
        member_document_offsets=tuple(member_document_offsets),
    )


def pack_prepared_task_basis_autoencodings(
    prepared_groups: tuple[tuple[str, PreparedTaskBasisAutoencoding], ...],
) -> PreparedTaskBasisEvaluationMicrobatch:
    """Compose prepared source groups into the one heterogeneous model call."""

    member_names = tuple(
        member_name for member_name, _ in prepared_groups
    )
    prepared_autoencodings = tuple(
        prepared for _, prepared in prepared_groups
    )
    document_counts = tuple(
        prepared.encoder.rows.layout.document_offsets.shape[0] - 1
        for prepared in prepared_autoencodings
    )
    document_limits = []
    document_limit = 0
    for document_count in document_counts:
        document_limit += document_count
        document_limits.append(document_limit)
    member_document_offsets = (0, *document_limits)
    packed = pack_basis_encoder_packets(
        tuple(prepared.encoder for prepared in prepared_autoencodings)
    )
    materialization = TaskBasisValueMaterializationAuthority(
        source_authorities=tuple(
            prepared.source_authority
            for prepared in prepared_autoencodings
        ),
        packed=packed,
    )
    source_groups = tuple(
        PreparedTaskBasisSourceGroup(
            member_name=member_name,
            source_authority=prepared.source_authority,
            complete_layout=prepared.encoder.complete_layout,
            complete_statistics=prepared.complete_statistics,
            target=prepared.target,
            document_begin=document_begin,
            document_limit=document_limit,
        )
        for (
            member_name,
            prepared,
            document_begin,
            document_limit,
        ) in zip(
            member_names,
            prepared_autoencodings,
            member_document_offsets[:-1],
            member_document_offsets[1:],
            strict=True,
        )
    )
    return PreparedTaskBasisEvaluationMicrobatch(
        microbatch=PreparedTaskBasisMicrobatch(
            materialization=materialization,
            member_names=member_names,
            member_document_offsets=member_document_offsets,
        ),
        source_groups=source_groups,
    )


def _compile_haar_task_basis_source_layout(
    preparation: (
        CompleteTaskBasisLayoutPreparation
        | BoundedTaskBasisLayoutPreparation
    ),
    source_shapes: torch.Tensor,
    level_counts: int | torch.Tensor,
    runtime_scalar_counts: int | torch.Tensor,
    descriptor_width: int,
    device: torch.device,
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache | None,
) -> CompleteTaskBasisDocumentLayout | PackedCompactHaarTaskBasisLayout:
    """Compile the explicitly requested complete or bounded Haar authority."""

    match preparation, layout_template_cache:
        case CompleteTaskBasisLayoutPreparation(), _:
            document_levels = torch.as_tensor(
                level_counts,
                dtype=torch.int64,
                device=device,
            )
            match document_levels.ndim:
                case 0:
                    document_levels = document_levels.expand(
                        source_shapes.shape[0]
                    )
                case 1:
                    pass
            return compile_explicit_haar_task_basis_layout(
                complete_haar_document_support(
                    source_shapes,
                    document_levels,
                    device,
                ),
                runtime_scalar_counts,
                descriptor_width,
                device,
            )
        case (
            BoundedTaskBasisLayoutPreparation(),
            TaskBasisDocumentLayoutTemplateCache() as shared_templates,
        ):
            return compile_compact_haar_task_basis_layout(
                source_shapes,
                level_counts,
                runtime_scalar_counts,
                device,
                shared_templates,
            )
        case BoundedTaskBasisLayoutPreparation(), unsupported:
            raise TypeError(
                "bounded Haar planning requires the run-owned layout template "
                f"cache, got {unsupported!r}"
            )


def plan_task_basis_source(
    source_case: TaskBasisSourceCase,
    source: object,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    *,
    layout_preparation: (
        CompleteTaskBasisLayoutPreparation
        | BoundedTaskBasisLayoutPreparation
    ),
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache | None = None,
) -> object:
    descriptor_width = int(
        model_configuration["metadata_rvq"]["descriptor_width"]
    )
    match source_case, source:
        case AudioChirpletConfig(), audio:
            return plan_audio_chirplet_source(
                audio,
                source_case,
                descriptor_width,
                source_configuration,
                device,
                sample_ids,
                complete_frontier=_complete_frontier_layout_requested(
                    layout_preparation
                ),
            )
        case HaarTaskBasisConfig(), DragonSource() as dragon:
            identities = tuple(int(value) for value in sample_ids)
            dragon_plan = plan_dragon_haar_source(
                dragon,
                identities,
                levels=dragon.haar.levels,
            )
            source_shapes = dragon_plan.source_shapes
            return HaarTaskBasisSourcePlan(
                source_authority=dragon_plan,
                coefficient_layout=_compile_haar_task_basis_source_layout(
                    layout_preparation,
                    source_shapes,
                    dragon.haar.levels,
                    dragon.authority.channels,
                    descriptor_width,
                    device,
                    layout_template_cache,
                ),
                source_identities=torch.as_tensor(
                    identities,
                    dtype=torch.int64,
                    device=device,
                ),
                source_shapes=source_shapes,
                rgb_presentation=identity_scalar_lane_to_rgb_presentation(
                    len(dragon_plan.documents),
                    device,
                ),
                value_scalar_capacity=dragon.authority.channels,
            )
        case HaarTaskBasisConfig(), TinyStoriesSource() as text:
            identities = torch.as_tensor(
                tuple(int(value) for value in sample_ids),
                dtype=torch.int64,
            )
            text_plan = plan_tinystories_haar_source(
                text,
                identities,
            )
            query = text_plan.schedule.geometry.initial_query
            return HaarTaskBasisSourcePlan(
                source_authority=text_plan,
                coefficient_layout=_compile_haar_task_basis_source_layout(
                    layout_preparation,
                    query.query_grid_sizes,
                    query.query_depths,
                    3,
                    descriptor_width,
                    device,
                    layout_template_cache,
                ),
                source_identities=identities.to(device=device),
                source_shapes=query.query_grid_sizes,
                rgb_presentation=identity_scalar_lane_to_rgb_presentation(
                    identities.shape[0],
                    device,
                ),
                value_scalar_capacity=3,
            )
        case HaarTaskBasisConfig(), RasterCatalogSource() as raster:
            identities = torch.as_tensor(
                tuple(int(value) for value in sample_ids),
                dtype=torch.int64,
            )
            schedule = compile_raster_catalog_schedule(
                raster,
                identities,
                device,
            )
            return HaarTaskBasisSourcePlan(
                source_authority=schedule,
                coefficient_layout=_compile_haar_task_basis_source_layout(
                    layout_preparation,
                    schedule.native_shapes,
                    schedule.query_depths,
                    schedule.runtime_scalar_counts,
                    descriptor_width,
                    device,
                    layout_template_cache,
                ),
                source_identities=identities.to(device=device),
                source_shapes=schedule.native_shapes,
                rgb_presentation=PackedScalarLaneToRGBPresentation(
                    schedule.rgb_presentation.scalar_lane_positions.to(
                        device=device,
                    )
                ),
                value_scalar_capacity=int(
                    schedule.runtime_scalar_counts.max()
                ),
            )
        case MotionChirpletConfig(), motion:
            return plan_motion_chirplet_source(
                motion,
                source_case,
                descriptor_width,
                sample_ids,
                device,
                complete_frontier=_complete_frontier_layout_requested(
                    layout_preparation
                ),
            )
        case PulseEchoConfig(), pulse_echo:
            return plan_pulse_echo_source(
                pulse_echo,
                source_case,
                descriptor_width,
                sample_ids,
                device,
                complete_frontier=_complete_frontier_layout_requested(
                    layout_preparation
                ),
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def _task_basis_source_layout_authority(
    source_case: TaskBasisSourceCase,
    planned: object,
) -> (
    CompleteTaskBasisDocumentLayout
    | PackedCompactHaarTaskBasisLayout
    | PackedCompactFiniteProductTaskBasisLayout
):
    match source_case, planned:
        case HaarTaskBasisConfig(), HaarTaskBasisSourcePlan() as plan:
            return plan.coefficient_layout
        case (
            AudioChirpletConfig()
            | MotionChirpletConfig()
            | PulseEchoConfig(),
            FiniteProductSourceDocumentPlan() as plan,
        ):
            return plan.task_basis.coefficient_layout
        case unsupported:
            raise TypeError(f"unsupported planned task-basis source {unsupported!r}")


def _task_basis_source_value_scalar_capacity(
    source_case: TaskBasisSourceCase,
    planned: object,
) -> int:
    """Return the planning-owned physical coefficient value width once."""

    match source_case, planned:
        case (
            AudioChirpletConfig()
            | MotionChirpletConfig()
            | PulseEchoConfig(),
            FiniteProductSourceDocumentPlan(
                value_scalar_capacity=value_scalar_capacity,
            ),
        ):
            return value_scalar_capacity
        case (
            HaarTaskBasisConfig(),
            HaarTaskBasisSourcePlan(
                value_scalar_capacity=value_scalar_capacity,
            ),
        ):
            return value_scalar_capacity
        case unsupported:
            raise TypeError(
                "coefficient value capacity requires one planned source, got "
                f"{unsupported!r}"
            )


def _select_planned_task_basis_source_layout(
    source_case: TaskBasisSourceCase,
    source: object,
    planned: object,
    selection: CoefficientRowSelectionPreparation,
    replay_seed: int,
    device: torch.device,
    maximum_rows_per_cover: int,
) -> TaskBasisLayoutSelection:
    """Select before value acquisition and retain one explicit source route."""

    layout_authority = _task_basis_source_layout_authority(source_case, planned)
    source_identities = _task_basis_source_identities(source_case, planned)
    match layout_authority:
        case CompleteTaskBasisDocumentLayout() as complete_layout:
            analyzed = analyze_task_basis_source(source_case, source, planned)
            complete_pdf = _realize_task_basis_complete_coefficient_pdf(
                analyzed,
                selection,
                replay_seed,
                device,
                maximum_rows_per_cover,
            )
            budgets, selected_layout = _select_task_basis_source_layout(
                analyzed,
                complete_pdf,
                selection,
                replay_seed,
            )
            return TaskBasisLayoutSelection(
                rows=selected_layout.rows,
                complete_row_storage_positions=(
                    selected_layout.complete_row_storage_positions
                ),
            )
        case PackedCompactHaarTaskBasisLayout() as compact_layout:
            budgets = document_coefficient_row_budgets(
                source_identities,
                selection.coefficient_row_budget,
                replay_seed=replay_seed,
                device=compact_layout.blocks.row_counts.device,
            )
            match selection.complete_coefficient_pdf_producer:
                case UniformCompleteCoefficientRowPDFProducer():
                    compact_pdf = uniform_compact_coefficient_row_pdf(
                        compact_layout.blocks
                    )
                case FineToCoarseLogLinearCompleteCoefficientRowPDFProducer():
                    compact_pdf = (
                        fine_to_coarse_log_linear_compact_coefficient_row_pdf(
                            compact_layout.blocks,
                            source_identities,
                            replay_seed=replay_seed,
                        )
                    )
                case unsupported:
                    raise TypeError(
                        "compact Haar selection requires a realized PDF "
                        f"producer, got {unsupported!r}"
                    )
            race_prefix = compact_coefficient_row_pdf_race_prefix(
                compact_layout.blocks,
                compact_pdf,
                source_identities,
                budgets,
                compact_layout.mandatory_row_counts,
                replay_seed=replay_seed,
            )
            compact_selection = select_compact_haar_task_basis_layout(
                compact_layout,
                race_prefix,
                budgets,
            )
            return compact_selection
        case PackedCompactFiniteProductTaskBasisLayout() as compact_layout:
            budgets = document_coefficient_row_budgets(
                source_identities,
                selection.coefficient_row_budget,
                replay_seed=replay_seed,
                device=compact_layout.blocks.row_counts.device,
            )
            match (
                selection.complete_coefficient_pdf_producer,
                source_case,
                source,
                planned,
            ):
                case UniformCompleteCoefficientRowPDFProducer(), _, _, _:
                    compact_pdf = uniform_compact_coefficient_row_pdf(
                        compact_layout.blocks
                    )
                case (
                    FineToCoarseLogLinearCompleteCoefficientRowPDFProducer(),
                    _,
                    _,
                    _,
                ):
                    compact_pdf = fine_to_coarse_log_linear_compact_coefficient_row_pdf(
                        compact_layout.blocks,
                        source_identities,
                        replay_seed=replay_seed,
                    )
                case (
                    SourceOwnedCompleteCoefficientRowPDFProducer(),
                    AudioChirpletConfig() as chirplet,
                    AudioChirpletRateAuthorityPopulation() as population,
                    FiniteProductSourceDocumentPlan() as audio,
                ):
                    compact_pdf = realize_audio_chirplet_complete_coefficient_pdf(
                        population,
                        audio,
                        chirplet,
                        device,
                        maximum_rows_per_cover,
                    )
                case unsupported:
                    raise TypeError(
                        "compact coefficient selection requires one realized "
                        f"PDF producer, got {unsupported!r}"
                    )
            race_prefix = compact_coefficient_row_pdf_race_prefix(
                compact_layout.blocks,
                compact_pdf,
                source_identities,
                budgets,
                compact_layout.mandatory_row_counts,
                replay_seed=replay_seed,
            )
            return select_compact_finite_product_task_basis_layout(
                compact_layout, race_prefix, budgets
            )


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
    planned: object,
    complete_rows,
):
    """Resolve the source-authored population foreign-key boundary once."""

    match source_case, planned:
        case AudioChirpletConfig(), _:
            return audio_chirplet_coefficient_row_boundary(complete_rows)
        case (
            HaarTaskBasisConfig(population_class_law=population_class_law),
            HaarTaskBasisSourcePlan(source_shapes=source_shapes),
        ):
            return haar_coefficient_row_boundary(
                complete_rows,
                source_shapes,
                population_class_law,
            )
        case (MotionChirpletConfig() | PulseEchoConfig()), _:
            return finite_product_chirplet_coefficient_row_boundary(
                complete_rows
            )


class _MeasuredTaskBasisSource(NamedTuple):
    """One complete-value fold and the explicitly retained row subset."""

    analyzed: AnalyzedTaskBasisSource
    complete: CompleteTaskBasisDocuments
    retained_complete_row_positions: torch.Tensor
    retained_values: torch.Tensor
    terminal_source_form: TaskBasisTerminalSourceForm | None


def _complete_frontier_task_basis_encoder_packet(
    measured: _MeasuredTaskBasisSource,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
):
    """Present an already-folded complete frontier without another read."""

    match measured:
        case _MeasuredTaskBasisSource(
            AnalyzedTaskBasisSource(
                _,
                _,
                coefficient_row_boundary,
            ),
            complete,
            complete_row_positions,
            complete_values,
            _,
        ):
            pass
    rows = complete.layout.prepared.rows
    expected_positions = torch.arange(
        rows.addresses.shape[0],
        dtype=torch.int64,
        device=rows.addresses.device,
    )
    match torch.equal(complete_row_positions, expected_positions):
        case True:
            pass
        case False:
            raise ValueError(
                "full-frontier epsilon-ZTC realization requires the complete "
                "value fold in source storage order"
            )
    full_layout = complete_coefficient_row_selection_layout(complete.layout)
    with torch.no_grad():
        full_frontier, rate_observations = (
            materialize_selected_task_basis_documents(
                complete,
                full_layout,
                complete_values,
                rows.document_offsets.diff(),
            )
        )
        return task_basis_encoder_packet(
            full_frontier,
            complete,
            rate_observations,
            bind_configured_coefficient_preconditioning(
                coefficient_preconditioning,
                coefficient_row_boundary,
                rows.addresses.device,
            ),
        )


def _complete_epsilon_ztc_edge_fields_from_full_frontiers(
    estimator_model: TaskBasisSpectralTokenizer,
    measured_sources: tuple[_MeasuredTaskBasisSource, ...],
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
            measured,
            preconditioning,
        )
        for measured, preconditioning in zip(
            measured_sources,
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
        measured.complete.layout.topology.index.child_positions.shape[0]
        for measured in measured_sources
    )
    return tuple(
        PackedBasisGraphField(
            values=field_values,
            index=measured.complete.layout.topology.index,
            field_node_positions=(
                measured.complete.layout.topology.index.child_positions
            ),
        )
        for measured, field_values in zip(
            measured_sources,
            torch.split(values, edge_counts),
            strict=True,
        )
    )


def _estimator_epsilon_ztc_complete_coefficient_row_pdfs(
    estimator: object,
    source_members: tuple[TaskBasisSourceMember, ...],
    measured_sources: tuple[_MeasuredTaskBasisSource, ...],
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
    edge_fields = _complete_epsilon_ztc_edge_fields_from_full_frontiers(
        model,
        measured_sources,
        preconditionings,
        device=device,
        physical_row_capacity=physical_row_capacity,
    )
    return tuple(
        epsilon_ztc_complete_coefficient_row_pdf(
            measured.complete.layout.prepared.rows,
            edge_field,
            coefficient_row_budget_distribution_log_epsilon_probability_measure(
                measured.complete.layout.topology,
                measured.complete.intrinsic_critical_epsilon,
                configured_budget,
            ),
        )
        for measured, edge_field in zip(
            measured_sources,
            edge_fields,
            strict=True,
        )
    )


def _planned_haar_task_basis_value_request(
    selection: TaskBasisLayoutSelection,
    document_begin: int = 0,
) -> HaarTaskBasisValueRequest:
    """Project one selected relation without re-lowering its row identities."""

    request = HaarTaskBasisValueRequest(
        addresses=selection.rows.addresses,
        document_ids=selection.rows.document_ids,
        complete_row_positions=selection.rows.complete_row_positions,
    )
    match document_begin:
        case 0:
            return request
        case _:
            return request._replace(
                document_ids=request.document_ids - document_begin,
            )


def materialize_planned_task_basis_source_values(
    source_case: TaskBasisSourceCase,
    source: object,
    planned: object,
    selection: TaskBasisLayoutSelection,
    acquisition_document_interval: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Acquire one immutable selected-row product at the source boundary."""

    complete_row_storage_positions = (
        selection.complete_row_storage_positions
    )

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
            transform = _acquire_planned_haar_transform(
                source,
                plan,
                acquisition_document_interval,
                device,
            )
            return _select_planned_haar_transform_values(
                transform,
                _planned_haar_task_basis_value_request(
                    selection,
                    acquisition_document_interval[0],
                ),
            )
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductSourceDocumentPlan() as plan,
        ):
            request = compile_finite_product_task_basis_value_request(
                plan.task_basis.analysis_plan,
                plan.task_basis.coefficient_layout,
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


def _acquire_planned_haar_transform(
    source: object,
    planned: HaarTaskBasisSourcePlan,
    document_interval: tuple[int, int],
    device: torch.device,
) -> PackedHaarTransform | TextHaarTransform:
    """Acquire one post-selection interval through its source-owned operation."""

    match source, planned.source_authority:
        case DragonSource() as dragon, DragonHaarSourcePlan() as dragon_plan:
            return acquire_dragon_haar_transform(
                dragon,
                dragon_plan,
                document_interval,
            )
        case RasterCatalogSource() as raster, RasterCatalogSchedule() as schedule:
            begin, limit = document_interval
            match begin, limit:
                case 0, full_limit if full_limit == (
                    schedule.source_identities.shape[0]
                ):
                    acquisition_schedule = schedule
                case _:
                    acquisition_schedule = select_raster_catalog_schedule_interval(
                        schedule,
                        begin,
                        limit,
                    )
            return acquire_raster_catalog_haar_transform(
                raster,
                acquisition_schedule,
            )
        case TinyStoriesSource() as text, TinyStoriesHaarSourcePlan() as text_plan:
            return acquire_tinystories_haar_transform(
                text,
                text_plan,
                document_interval,
                device,
            )
        case unsupported:
            raise TypeError(f"unsupported acquired Haar source {unsupported!r}")


def _select_planned_haar_transform_values(
    transform: PackedHaarTransform | TextHaarTransform,
    request: HaarTaskBasisValueRequest,
) -> torch.Tensor:
    """Project one common Haar request through its retained source transform."""

    match transform:
        case PackedHaarTransform():
            return select_packed_haar_transform_values(
                transform,
                request.addresses,
                request.document_ids,
            )
        case TextHaarTransform():
            return select_text_haar_transform_values(transform, request)


class _HaarTerminalSourceFormAccumulator(NamedTuple):
    """One packed target populated during the existing bounded acquisition."""

    source_form: PackedSampledFields
    document_value_offsets: tuple[int, ...]
    synthesis: HaarRasterSynthesisAccumulator | None


def _allocate_terminal_source_form_accumulator(
    analyzed: AnalyzedTaskBasisSource,
    retain_terminal_source_form: bool,
    device: torch.device,
) -> _HaarTerminalSourceFormAccumulator | None:
    """Allocate the optional Haar terminal target from source-declared geometry."""

    match retain_terminal_source_form, analyzed:
        case False, _:
            return None
        case (
            True,
            AnalyzedTaskBasisSource(
                TaskBasisSourceValueAuthority(
                    HaarTaskBasisConfig(),
                    _,
                    HaarTaskBasisSourcePlan(
                        source_authority=source_plan,
                        source_shapes=source_shapes,
                        value_scalar_capacity=value_scalar_capacity,
                    ),
                ),
                complete_layout,
                _,
            ),
        ):
            sampled_geometry = packed_sampled_field_geometry(
                source_shapes.to(device=device),
                complete_layout.prepared.runtime_scalar_counts.to(
                    device=device,
                ),
            )
        case True, _:
            return None
    document_value_counts = tuple(
        source_shapes.to(dtype=torch.int64, device="cpu").prod(1).tolist()
    )
    document_value_offsets = tuple(accumulate(document_value_counts, initial=0))
    match source_plan:
        case DragonHaarSourcePlan() | RasterCatalogSchedule():
            source_form = PackedSampledFields(
                values=torch.zeros(
                    document_value_offsets[-1],
                    value_scalar_capacity,
                    dtype=torch.float32,
                    device=device,
                ),
                geometry=sampled_geometry,
            )
            synthesis = None
        case TinyStoriesHaarSourcePlan() as text_plan:
            synthesis = allocate_haar_raster_synthesis_accumulator(
                HaarSynthesisGeometry(
                    sampled_field=sampled_geometry,
                    levels=(
                        text_plan.schedule.geometry.initial_query.query_depths.to(
                            device=device,
                        )
                    ),
                )
            )
            source_form = synthesis.samples
        case unsupported:
            raise TypeError(
                "unsupported retained Haar terminal source form "
                f"{unsupported!r}"
            )
    return _HaarTerminalSourceFormAccumulator(
        source_form,
        document_value_offsets,
        synthesis,
    )


def _retain_terminal_source_form_interval_(
    accumulator: _HaarTerminalSourceFormAccumulator | None,
    transform: PackedHaarTransform | TextHaarTransform,
    document_interval: tuple[int, int],
) -> None:
    """Copy a native interval once; analytic text is folded cover by cover."""

    match accumulator, transform:
        case None, _:
            pass
        case (
            _HaarTerminalSourceFormAccumulator(
                source_form,
                document_value_offsets,
                None,
            ),
            PackedHaarTransform(sampled_fields=sampled_fields),
        ):
            begin, limit = document_interval
            destination = slice(
                document_value_offsets[begin],
                document_value_offsets[limit],
            )
            source_form.values[
                destination,
                : sampled_fields.values.shape[1],
            ].copy_(sampled_fields.values)
        case (
            _HaarTerminalSourceFormAccumulator(
                synthesis=HaarRasterSynthesisAccumulator(),
            ),
            TextHaarTransform(),
        ):
            pass
        case unsupported:
            raise TypeError(
                "terminal source-form retention does not match acquisition "
                f"{unsupported!r}"
            )


def _accumulate_terminal_source_form_cover_(
    accumulator: _HaarTerminalSourceFormAccumulator | None,
    transform: PackedHaarTransform | TextHaarTransform,
    values: torch.Tensor,
    rows: PackedBasisRowLayout,
) -> None:
    """Synthesize analytic text from the complete values already produced."""

    match accumulator, transform:
        case None, _:
            pass
        case (
            _HaarTerminalSourceFormAccumulator(synthesis=None),
            PackedHaarTransform(),
        ):
            pass
        case (
            _HaarTerminalSourceFormAccumulator(
                synthesis=HaarRasterSynthesisAccumulator() as synthesis,
            ),
            TextHaarTransform(),
        ):
            accumulate_haar_raster_synthesis_span_(
                synthesis,
                values,
                rows,
            )
        case unsupported:
            raise TypeError(
                "terminal source-form cover does not match acquisition "
                f"{unsupported!r}"
            )


def _finalize_terminal_source_form_accumulator(
    accumulator: _HaarTerminalSourceFormAccumulator | None,
) -> PackedSampledFields | None:
    """Return the native target or finish the one analytic text inverse."""

    match accumulator:
        case None:
            return None
        case _HaarTerminalSourceFormAccumulator(source_form, _, None):
            return source_form
        case _HaarTerminalSourceFormAccumulator(
            synthesis=HaarRasterSynthesisAccumulator() as synthesis,
        ):
            return finalize_haar_raster_synthesis_accumulator(synthesis)


def task_basis_source_complete_value_covers(
    analyzed: AnalyzedTaskBasisSource,
    device: torch.device,
    maximum_rows_per_cover: int,
    terminal_source_form_accumulator: (
        _HaarTerminalSourceFormAccumulator | None
    ),
) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """Yield bounded covers while retaining each acquired Haar interval once."""

    match analyzed:
        case AnalyzedTaskBasisSource(
            TaskBasisSourceValueAuthority(
                source_case,
                source,
                planned,
            ),
            complete_layout,
            _,
        ):
            pass
    rows = complete_layout.prepared.rows
    document_offsets = rows.document_offsets.to(device="cpu").tolist()
    match planned:
        case HaarTaskBasisSourcePlan():
            document_count = len(document_offsets) - 1
            document_begin = 0
            while document_begin < document_count:
                row_begin = document_offsets[document_begin]
                document_limit = document_begin + 1
                while (
                    document_limit < document_count
                    and document_offsets[document_limit + 1] - row_begin
                    <= maximum_rows_per_cover
                ):
                    document_limit += 1
                transform = _acquire_planned_haar_transform(
                    source,
                    planned,
                    (document_begin, document_limit),
                    device,
                )
                _retain_terminal_source_form_interval_(
                    terminal_source_form_accumulator,
                    transform,
                    (document_begin, document_limit),
                )
                for document in range(document_begin, document_limit):
                    for begin in range(
                        document_offsets[document],
                        document_offsets[document + 1],
                        maximum_rows_per_cover,
                    ):
                        limit = min(
                            begin + maximum_rows_per_cover,
                            document_offsets[document + 1],
                        )
                        positions = torch.arange(
                            begin,
                            limit,
                            dtype=torch.int64,
                            device=rows.addresses.device,
                        )
                        cover_rows = select_basis_row_layout_positions(
                            rows,
                            positions,
                        )
                        cover_selection = TaskBasisLayoutSelection(
                            rows=cover_rows,
                            complete_row_storage_positions=positions,
                        )
                        values = _select_planned_haar_transform_values(
                            transform,
                            _planned_haar_task_basis_value_request(
                                cover_selection,
                                document_begin,
                            ),
                        )
                        _accumulate_terminal_source_form_cover_(
                            terminal_source_form_accumulator,
                            transform,
                            values,
                            cover_rows,
                        )
                        yield begin, limit, positions, values
                del transform
                document_begin = document_limit
        case _:
            for document, (row_begin, row_limit) in enumerate(zip(
                document_offsets[:-1],
                document_offsets[1:],
                strict=True,
            )):
                for begin in range(
                    row_begin,
                    row_limit,
                    maximum_rows_per_cover,
                ):
                    limit = min(begin + maximum_rows_per_cover, row_limit)
                    positions = torch.arange(
                        begin,
                        limit,
                        dtype=torch.int64,
                        device=rows.addresses.device,
                    )
                    yield begin, limit, positions, (
                        materialize_planned_task_basis_source_values(
                            source_case,
                            source,
                            planned,
                            TaskBasisLayoutSelection(
                                rows=select_basis_row_layout_positions(
                                    rows,
                                    positions,
                                ),
                                complete_row_storage_positions=positions,
                            ),
                            (document, document + 1),
                            device,
                        )
                    )


def _fold_task_basis_source_complete_values(
    analyzed: AnalyzedTaskBasisSource,
    retained_complete_row_positions: torch.Tensor,
    device: torch.device,
    maximum_rows_per_cover: int,
    retain_terminal_source_form: bool,
) -> _MeasuredTaskBasisSource:
    """Read each complete row once, retaining only an explicit row subset."""

    match analyzed:
        case AnalyzedTaskBasisSource(
            TaskBasisSourceValueAuthority(
                source_case,
                _,
                planned,
            ),
            complete_layout,
            _,
        ):
            pass
    rows = complete_layout.prepared.rows
    row_count = rows.addresses.shape[0]
    row_energy = torch.empty(
        row_count,
        dtype=torch.float32,
        device=rows.addresses.device,
    )
    scalar_capacity = _task_basis_source_value_scalar_capacity(
        source_case,
        planned,
    )
    retained_values = torch.zeros(
        (retained_complete_row_positions.shape[0], scalar_capacity),
        dtype=torch.float32,
        device=rows.addresses.device,
    )
    terminal_source_form_accumulator = (
        _allocate_terminal_source_form_accumulator(
            analyzed,
            retain_terminal_source_form,
            device,
        )
    )
    for begin, limit, positions, values in task_basis_source_complete_value_covers(
        analyzed,
        device,
        maximum_rows_per_cover,
        terminal_source_form_accumulator,
    ):
        row_energy.index_copy_(
            0,
            positions,
            live_row_energy(
                values,
                rows.valid_counts.index_select(0, positions),
            ),
        )
        retained_indices = torch.nonzero(
            (retained_complete_row_positions >= begin)
            & (retained_complete_row_positions < limit)
        ).flatten()
        match retained_indices.shape[0]:
            case 0:
                pass
            case _:
                requested_positions = retained_complete_row_positions.index_select(
                    0,
                    retained_indices,
                )
                requested_values = values.index_select(
                    0,
                    requested_positions - begin,
                )
                retained_values[
                    retained_indices,
                    : requested_values.shape[1],
                ] = requested_values
    return _MeasuredTaskBasisSource(
        analyzed=analyzed,
        complete=complete_task_basis_documents_from_row_energy(
            complete_layout,
            row_energy,
        ),
        retained_complete_row_positions=retained_complete_row_positions,
        retained_values=retained_values,
        terminal_source_form=_finalize_terminal_source_form_accumulator(
            terminal_source_form_accumulator,
        ),
    )


def _realize_task_basis_complete_coefficient_pdf(
    analyzed: AnalyzedTaskBasisSource,
    selection: CoefficientRowSelectionPreparation,
    replay_seed: int,
    device: torch.device,
    maximum_rows_per_cover: int,
) -> torch.Tensor:
    match analyzed:
        case AnalyzedTaskBasisSource(
            TaskBasisSourceValueAuthority(
                source_case,
                source,
                planned,
            ),
            complete_layout,
            _,
        ):
            pass
    producer = selection.complete_coefficient_pdf_producer
    match producer, source_case, source, planned:
        case UniformCompleteCoefficientRowPDFProducer(), _, _, _:
            return uniform_complete_coefficient_row_pdf(
                complete_layout.prepared.rows
            )
        case (
            FineToCoarseLogLinearCompleteCoefficientRowPDFProducer(),
            _,
            _,
            _,
        ):
            return fine_to_coarse_log_linear_complete_coefficient_row_pdf(
                complete_layout.prepared.rows,
                _task_basis_source_identities(source_case, planned),
                replay_seed=replay_seed,
            )
        case (
            SourceOwnedCompleteCoefficientRowPDFProducer(),
            (
                HaarTaskBasisConfig()
                | MotionChirpletConfig()
                | PulseEchoConfig()
            ),
            _,
            _,
        ):
            raise TypeError(
                "the selected source has no source-owned external prior; "
                "fine-to-coarse is a separate explicit PDF producer"
            )
        case (
            SourceOwnedCompleteCoefficientRowPDFProducer(),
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
        case unsupported:
            raise TypeError(
                "unsupported complete coefficient-row PDF producer and "
                f"planned source {unsupported!r}"
            )


def analyze_task_basis_source(
    source_case: TaskBasisSourceCase,
    source: object,
    planned: object,
) -> AnalyzedTaskBasisSource:
    """Bind selection-invariant value-free layout without acquiring values."""

    match _task_basis_source_layout_authority(source_case, planned):
        case CompleteTaskBasisDocumentLayout() as complete_layout:
            pass
        case unsupported:
            raise TypeError(
                "complete-frontier analysis requires an explicit layout, got "
                f"{unsupported!r}"
            )
    return AnalyzedTaskBasisSource(
        source_authority=TaskBasisSourceValueAuthority(
            source_case,
            source,
            planned,
        ),
        complete_layout=complete_layout,
        coefficient_row_boundary=(
            _task_basis_source_coefficient_row_boundary(
                source_case,
                planned,
                complete_layout.prepared.rows,
            )
        ),
    )


def _select_task_basis_source_layout(
    analyzed: AnalyzedTaskBasisSource,
    complete_coefficient_pdf: torch.Tensor,
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
) -> tuple[torch.Tensor, SelectedTaskBasisDocumentLayout]:
    """Realize the exact PDF+scalar-budget contract without coefficient values."""

    match analyzed:
        case AnalyzedTaskBasisSource(
            TaskBasisSourceValueAuthority(source_case, _, source_plan),
            complete_layout,
            _,
        ):
            pass
    source_identities = _task_basis_source_identities(source_case, source_plan)
    budgets = document_coefficient_row_budgets(
        source_identities,
        selection_preparation.coefficient_row_budget,
        replay_seed=selection_replay_seed,
        device=complete_layout.prepared.rows.addresses.device,
    )
    selected_layout = select_coefficient_row_pdf_budget(
        complete_layout,
        CoefficientRowPDFSelection(
            coefficient_row_budget=budgets,
            complete_coefficient_pdf=complete_coefficient_pdf,
        ),
        source_identities,
        replay_seed=selection_replay_seed,
    )
    return budgets, selected_layout


def _realized_task_basis_source(
    measured: _MeasuredTaskBasisSource,
    complete_coefficient_pdf: torch.Tensor,
    selected_layout: SelectedTaskBasisDocumentLayout,
    coefficient_row_budgets: torch.Tensor,
) -> RealizedTaskBasisSource:
    """Project selected values from the sole cache retained by the fold."""

    retained_positions = measured.retained_complete_row_positions
    selected_positions = selected_layout.complete_row_storage_positions
    retained_indices = torch.searchsorted(
        retained_positions,
        selected_positions,
    )
    match torch.equal(
        retained_positions.index_select(0, retained_indices),
        selected_positions,
    ):
        case True:
            pass
        case False:
            raise ValueError(
                "the complete-value fold did not retain every selected row"
            )
    return RealizedTaskBasisSource(
        analyzed=measured.analyzed,
        complete=measured.complete,
        complete_coefficient_pdf=complete_coefficient_pdf,
        selected_layout=selected_layout,
        coefficient_row_budgets=coefficient_row_budgets,
        selected_values=measured.retained_values.index_select(
            0,
            retained_indices,
        ),
        terminal_source_form=measured.terminal_source_form,
    )


def realize_analyzed_task_basis_sources(
    source_members: tuple[TaskBasisSourceMember, ...],
    analyzed_sources: tuple[AnalyzedTaskBasisSource, ...],
    selection_preparation: CoefficientRowSelectionPreparation,
    selection_replay_seed: int,
    complete_coefficient_pdf_runtime: object,
    device: torch.device,
    *,
    maximum_rows_per_cover: int,
    retain_terminal_source_form: bool,
) -> tuple[RealizedTaskBasisSource, ...]:
    """Select layouts, then perform each source's sole complete-value fold."""

    match selection_preparation.complete_coefficient_pdf_producer:
        case (
            CurrentFullFrontierEpsilonZTCCompleteCoefficientRowPDFProducer()
            | FrozenOnlineEpsilonZTCCompleteCoefficientRowPDFProducer()
        ):
            measured_sources = tuple(
                _fold_task_basis_source_complete_values(
                    analyzed,
                    torch.arange(
                        (
                            analyzed.complete_layout.prepared.rows.addresses
                            .shape[0]
                        ),
                        dtype=torch.int64,
                        device=(
                            analyzed.complete_layout.prepared.rows.addresses.device
                        ),
                    ),
                    device,
                    maximum_rows_per_cover,
                    retain_terminal_source_form,
                )
                for analyzed in analyzed_sources
            )
            complete_pdfs = _estimator_epsilon_ztc_complete_coefficient_row_pdfs(
                complete_coefficient_pdf_runtime,
                source_members,
                measured_sources,
                selection_preparation.coefficient_row_budget,
                device=device,
                physical_row_capacity=maximum_rows_per_cover,
            )
            realized = []
            for measured, complete_pdf in zip(
                measured_sources,
                complete_pdfs,
                strict=True,
            ):
                budgets, selected_layout = _select_task_basis_source_layout(
                    measured.analyzed,
                    complete_pdf,
                    selection_preparation,
                    selection_replay_seed,
                )
                realized.append(
                    _realized_task_basis_source(
                        measured,
                        complete_pdf,
                        selected_layout,
                        budgets,
                    )
                )
            return tuple(realized)
        case _:
            realized = []
            for analyzed in analyzed_sources:
                complete_pdf = _realize_task_basis_complete_coefficient_pdf(
                    analyzed,
                    selection_preparation,
                    selection_replay_seed,
                    device,
                    maximum_rows_per_cover,
                )
                budgets, selected_layout = _select_task_basis_source_layout(
                    analyzed,
                    complete_pdf,
                    selection_preparation,
                    selection_replay_seed,
                )
                measured = _fold_task_basis_source_complete_values(
                    analyzed,
                    selected_layout.complete_row_storage_positions,
                    device,
                    maximum_rows_per_cover,
                    retain_terminal_source_form,
                )
                realized.append(
                    _realized_task_basis_source(
                        measured,
                        complete_pdf,
                        selected_layout,
                        budgets,
                    )
                )
            return tuple(realized)


def prepare_realized_task_basis_source_autoencoding(
    realized: RealizedTaskBasisSource,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    """Build the packet from the already-realized sole selected cache."""

    match realized:
        case RealizedTaskBasisSource(
            AnalyzedTaskBasisSource(
                TaskBasisSourceValueAuthority() as source_authority,
                _,
                coefficient_row_boundary,
            ),
            complete,
            _,
            selected_layout,
            coefficient_row_budgets,
            selected_values,
            terminal_source_form,
        ):
            pass
    target, rate_observations = materialize_selected_task_basis_documents(
        complete,
        selected_layout,
        selected_values,
        coefficient_row_budgets,
    )
    encoder = task_basis_encoder_packet(
        target,
        complete,
        rate_observations,
        bind_configured_coefficient_preconditioning(
            coefficient_preconditioning,
            coefficient_row_boundary,
            target.rows.values.device,
        ),
    )
    return PreparedTaskBasisAutoencoding(
        source_authority=source_authority,
        encoder=encoder,
        complete_statistics=complete.statistics,
        target=PreparedTaskBasisTarget(
            geometry=target.geometry,
            scalar_capacity=target.rows.values.shape[1],
            terminal_source_form=terminal_source_form,
        ),
    )


def materialize_task_basis_values(
    authority: TaskBasisValueMaterializationAuthority,
    complete_row_storage_positions: torch.Tensor,
) -> torch.Tensor:
    """Reuse selected rows and acquire only absent bounded request positions."""

    match authority:
        case TaskBasisValueMaterializationAuthority(
            source_authorities,
            PackedBasisEncoderPackets(packet, route),
        ):
            source_complete_row_offsets = route.source_complete_row_offsets
    device = packet.rows.values.device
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
                member_complete_positions = (
                    absent_positions.index_select(0, member_positions)
                    - source_complete_row_offsets[source_position]
                )
                match _task_basis_source_layout_authority(
                    source_case,
                    source_plan,
                ):
                    case CompleteTaskBasisDocumentLayout() as complete_layout:
                        source_rows = complete_layout.prepared.rows
                    case unsupported:
                        raise TypeError(
                            "complete-row value overlays require an explicit "
                            f"source layout, got {unsupported!r}"
                        )
                member_values = materialize_planned_task_basis_source_values(
                    source_case,
                    source,
                    source_plan,
                    TaskBasisLayoutSelection(
                        rows=select_basis_row_layout_positions(
                            source_rows,
                            member_complete_positions,
                        ),
                        complete_row_storage_positions=(
                            member_complete_positions
                        ),
                    ),
                    (0, source_rows.document_offsets.shape[0] - 1),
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


class ConditionedTaskBasisMetricProduct(NamedTuple):
    """One common metric fold and its opaque source-owned fold or product."""

    coefficient: (
        TaskBasisCoefficientMetricAccumulator | TaskBasisCoefficientMetricSummary
    )
    source_identities: torch.Tensor
    source_evaluation: object


def _allocate_conditioned_task_basis_metric_accumulator(
    source_case: TaskBasisSourceCase,
    source_group: PreparedTaskBasisSourceGroup,
    decoded_geometry: object,
) -> ConditionedTaskBasisMetricProduct:
    """Allocate the one common and one source-owned decoder-span fold."""

    target = source_group.target
    complete_layout = source_group.complete_layout
    match source_group.source_authority:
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
            source_identities = selection.donor_source.schedule.sample_ids
            source_evaluation = allocate_audio_chirplet_synthesis_accumulator(
                decoded_geometry,
            )
        case (
            HaarTaskBasisConfig(),
            HaarTaskBasisSourcePlan(source_identities=source_identities),
        ):
            source_evaluation = (
                allocate_haar_task_basis_reconstruction_accumulator(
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
                allocate_finite_product_chirplet_synthesis_accumulator(
                    decoded_geometry,
                    complete_layout,
                )
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis metric source case {unsupported!r}"
            )
    return ConditionedTaskBasisMetricProduct(
        allocate_task_basis_coefficient_metric_accumulator(
            target.scalar_capacity,
            source_group.complete_statistics,
            complete_layout,
        ),
        source_identities,
        source_evaluation,
    )


def _accumulate_conditioned_task_basis_metric_span_(
    source_case: TaskBasisSourceCase,
    source_group: PreparedTaskBasisSourceGroup,
    materialization: TaskBasisValueMaterializationAuthority,
    accumulator: ConditionedTaskBasisMetricProduct,
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
    global_complete_row_storage_positions: torch.Tensor,
) -> None:
    """Fold one decoder-owned row span into the common task metric state."""

    target_values = materialize_task_basis_values(
        materialization,
        global_complete_row_storage_positions,
    )[:, : source_group.target.scalar_capacity]
    accumulate_task_basis_coefficient_metric_baseline_cover_(
        accumulator.coefficient,
        target_values,
        reconstruction_layout,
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
        case (
            HaarTaskBasisConfig(),
            HaarTaskBasisReconstructionAccumulator() as state,
        ):
            accumulate_haar_task_basis_reconstruction_span_(
                state,
                reconstruction_values,
                reconstruction_layout,
            )
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductChirpletSynthesisAccumulator() as state,
        ):
            accumulate_finite_product_chirplet_synthesis_span_(
                state,
                cover.reconstruction_values,
                cover.layout,
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis source evaluation state {unsupported!r}"
            )


def _finalize_conditioned_task_basis_metric_accumulator(
    source_case: TaskBasisSourceCase,
    accumulator: ConditionedTaskBasisMetricProduct,
) -> ConditionedTaskBasisMetricProduct:
    """Finalize both folds without rebuilding a coefficient packet."""

    match source_case, accumulator.source_evaluation:
        case AudioChirpletConfig(), AudioChirpletSynthesisAccumulator() as state:
            source_evaluation = finalize_audio_chirplet_synthesis_accumulator(
                state
            )
        case (
            HaarTaskBasisConfig(),
            HaarTaskBasisReconstructionAccumulator() as state,
        ):
            source_evaluation = finalize_haar_task_basis_reconstruction(state)
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductChirpletSynthesisAccumulator() as state,
        ):
            source_evaluation = state.reconstructed
        case unsupported:
            raise TypeError(
                f"unsupported task-basis source evaluation state {unsupported!r}"
            )
    return ConditionedTaskBasisMetricProduct(
        finalize_task_basis_coefficient_metric_accumulator(
            accumulator.coefficient,
        ),
        accumulator.source_identities,
        source_evaluation,
    )


def _prepared_source_case(
    source_group: PreparedTaskBasisSourceGroup,
) -> TaskBasisSourceCase:
    match source_group.source_authority:
        case TaskBasisSourceValueAuthority(source_case, _, _):
            return source_case


def _split_contiguous_packed_descriptor_document_groups(
    rows,
    source_groups: tuple[PreparedTaskBasisSourceGroup, ...],
) -> tuple:
    """Project contiguous source groups without a row-sized routing relation."""

    document_group_offsets = torch.tensor(
        tuple(group.document_begin for group in source_groups)
        + tuple(group.document_limit for group in source_groups[-1:]),
        dtype=torch.int64,
        device=rows.document_row_offsets.device,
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
) -> tuple[ConditionedTaskBasisMetricProduct, ...]:
    """Allocate terminal source-owned folds over one packed model relation."""

    decoded_source_geometry = (
        _split_contiguous_packed_descriptor_document_groups(
            decoded_geometry,
            prepared.source_groups,
        )
    )
    accumulators = []
    for source_group, source_geometry in zip(
        prepared.source_groups,
        decoded_source_geometry,
        strict=True,
    ):
        accumulators.append(
            _allocate_conditioned_task_basis_metric_accumulator(
                _prepared_source_case(source_group),
                source_group,
                source_geometry,
            )
        )
    return tuple(accumulators)


def accumulate_packed_conditioned_task_basis_metric_span_(
    prepared: PreparedTaskBasisEvaluationMicrobatch,
    accumulators: tuple[ConditionedTaskBasisMetricProduct, ...],
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
) -> None:
    """Partition one packed decoder span only at terminal metric ownership."""

    route = prepared.microbatch.materialization.packed.complete_row_route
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
                global_complete_positions = complete_positions.index_select(
                    0,
                    span_positions,
                )
                local_complete_positions = (
                    global_complete_positions
                    - route.source_complete_row_offsets[source_position]
                )
                local_layout = select_basis_layout_positions(
                    source_group.complete_layout,
                    local_complete_positions,
                )
                _accumulate_conditioned_task_basis_metric_span_(
                    _prepared_source_case(source_group),
                    source_group,
                    prepared.microbatch.materialization,
                    accumulator,
                    reconstruction_values.index_select(
                        0,
                        span_positions,
                    )[:, : source_group.target.scalar_capacity],
                    local_layout,
                    global_complete_positions,
                )


def finalize_packed_conditioned_task_basis_metric_accumulators(
    prepared: PreparedTaskBasisEvaluationMicrobatch,
    accumulators: tuple[ConditionedTaskBasisMetricProduct, ...],
) -> tuple[ConditionedTaskBasisMetricProduct, ...]:
    """Finalize each terminal source fold after the one packed model call."""

    return tuple(
        _finalize_conditioned_task_basis_metric_accumulator(
            _prepared_source_case(source_group),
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
    evaluation: ConditionedTaskBasisMetricProduct,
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
                    AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL.basis_name
                ),
                "presentation": (
                    AUDIO_CHIRPLET_PRESENTATION_FUNCTIONAL
                ),
            }
        case HaarTaskBasisConfig():
            return {
                "secondary_interpretation": (
                    HAAR_SOURCE_FORM_FUNCTIONAL.basis_name
                ),
                "presentation": (
                    HAAR_PRESENTATION_FUNCTIONAL
                ),
            }
        case MotionChirpletConfig():
            return {
                "secondary_interpretation": (
                    MOTION_FIELD_SOURCE_FORM_FUNCTIONAL.basis_name
                ),
                "presentation": MOTION_FIELD_PRESENTATION_FUNCTIONAL,
            }
        case PulseEchoConfig():
            return {
                "secondary_interpretation": (
                    PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL.basis_name
                ),
                "presentation": (
                    PULSE_ECHO_PROJECTED_PRESENTATION_FUNCTIONAL
                ),
            }
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def interpret_task_basis_output(
    source_case: TaskBasisSourceCase,
    source_group: PreparedTaskBasisSourceGroup,
    evaluation: ConditionedTaskBasisMetricProduct,
) -> TaskBasisInterpretation:
    source_authority = source_group.source_authority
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
        case HaarTaskBasisConfig(), PackedSampledFields() as reconstruction:
            match source_group.target.terminal_source_form:
                case PackedSampledFields() as target:
                    return interpret_haar_task_basis_output(
                        evaluation.source_identities,
                        target,
                        reconstruction,
                        (
                            source_group.source_authority.source_plan
                            .rgb_presentation
                        ),
                    )
                case unsupported:
                    raise TypeError(
                        "Haar evaluation has no retained terminal source form "
                        f"{unsupported!r}"
                    )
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
            return packed_field_source_form_interpretation(
                plan.source_identities,
                target,
                source,
                functional=MOTION_FIELD_SOURCE_FORM_FUNCTIONAL,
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
            return packed_field_source_form_interpretation(
                plan.source_identities,
                target,
                source,
                functional=PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL,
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
    "BoundedTaskBasisLayoutPreparation",
    "CompleteTaskBasisLayoutPreparation",
    "ConditionedTaskBasisMetricProduct",
    "PreparedTaskBasisAutoembeddingMicrobatch",
    "accumulate_packed_conditioned_task_basis_metric_span_",
    "allocate_packed_conditioned_task_basis_metric_accumulators",
    "analyze_task_basis_source",
    "conditioned_task_basis_metric_relation",
    "finalize_packed_conditioned_task_basis_metric_accumulators",
    "interpret_task_basis_output",
    "open_task_basis_source",
    "materialize_planned_task_basis_source_values",
    "task_basis_source_complete_value_covers",
    "materialize_task_basis_values",
    "pack_prepared_task_basis_autoencodings",
    "plan_task_basis_source",
    "prepare_realized_task_basis_source_autoencoding",
    "prepare_task_basis_autoembedding_microbatch",
    "prepare_task_basis_autoencoding_microbatch",
    "publish_task_basis_evaluation_artifacts",
    "realize_analyzed_task_basis_sources",
    "task_basis_evaluation_context",
]
