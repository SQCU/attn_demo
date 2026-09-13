"""Named operations over the configured pure-data task-basis source case."""

from __future__ import annotations

from bisect import bisect_right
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
    materialize_audio_clip_rows,
    materialize_audio_source_rows,
    open_audio_chirplet_source,
    plan_audio_chirplet_source,
)
from src.data.audio_chirplet_rate_authority import (
    AudioRatePopulation,
    AudioRateSelection,
    audio_chirplet_prior,
    sample_audio_chirplet_source_clips,
)
from src.data.audio_chirplet_types import (
    AudioChirpletConfig,
)
from src.data.dataset_service import DecodedTensorCache
from src.data.header import (
    BasisAutoembeddingTensorPacket,
    CompleteTaskBasisDocuments,
    CompleteTaskBasisDocumentLayout,
    CoefficientPopulationPreconditioning,
    FiniteProductStructure,
    Selection,
    EdgeDomain,
    CurrentEpsilonPDF,
    LogLinearPDF,
    AudioChirpletSynthesisAccumulator,
    HaarRasterSynthesisAccumulator,
    FiniteProductSynthesisState,
    FiniteProductSourcePlan,
    FiniteProductPlan,
    CompactFiniteProductLayout,
    PackedHaarTransform,
    TextHaarTransform,
    accumulate_haar_raster_synthesis_span_,
    allocate_haar_raster_synthesis_accumulator,
    compile_finite_product_task_basis_source_blocks,
    compile_finite_product_task_basis_value_request,
    compile_compact_haar_task_basis_layout,
    explicit_edge_domain,
    race_prefix,
    compile_explicit_haar_task_basis_layout,
    log_linear_row_pdf,
    PackedCompactHaarTaskBasisLayout,
    select_compact_haar_task_basis_layout,
    select_compact_finite_product_task_basis_layout,
    PackedBasisCompleteRowRoute,
    PackedBasisEncoderPackets,
    PackedBasisRowLayout,
    PackedBasisRows,
    explicit_finite_product_layout,
    TaskBasisLayoutSelection,
    PackedBasisLayout,
    PackedCoefficientPreconditioning,
    PackedAudioChirpletSynthesis,
    PackedSampledFields,
    PackedScalarLaneToRGBPresentation,
    BytePartition,
    RowRoute,
    byte_partitions,
    packed_sampled_field_geometry,
    TaskBasisMicrobatch,
    TaskBasisSource,
    TaskBasisSourceDocuments,
    TaskBasisSourceSpan,
    TaskBasisTarget,
    select_packed_haar_transform_values,
    row_routes,
    materialize_requested_text_haar_values,
    SelectedTaskBasisDocumentLayout,
    FrozenEpsilonPDF,
    PriorPDF,
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisMicrobatchSelection,
    TaskMetricRelation,
    TaskBasisCoefficientMetricAccumulator,
    TaskBasisCoefficientMetricBaseline,
    TaskBasisCoefficientMetricSummary,
    accumulate_audio_chirplet_synthesis_span_,
    accumulate_finite_product_chirplet_synthesis_span_,
    accumulate_task_basis_coefficient_metric_baseline_,
    accumulate_task_basis_coefficient_metric_cover_,
    allocate_task_basis_coefficient_metric_baseline,
    allocate_task_basis_coefficient_metric_accumulator,
    allocate_audio_chirplet_synthesis_accumulator,
    allocate_finite_product_chirplet_synthesis_accumulator,
    basis_coefficient_metric_cover,
    basis_rows_with_values,
    coefficient_population_sigmas,
    complete_task_basis_documents_from_row_energy,
    bind_configured_coefficient_preconditioning,
    document_coefficient_row_budgets,
    edge_measure,
    epsilon_row_pdf,
    finalize_task_basis_coefficient_metric_accumulator,
    identity_scalar_lane_to_rgb_presentation,
    finalize_audio_chirplet_synthesis_accumulator,
    finalize_haar_raster_synthesis_accumulator,
    finite_product_chirplet_coefficient_row_boundary,
    haar_coefficient_row_boundary,
    HaarSynthesisGeometry,
    HaarTaskBasisConfig,
    HaarTaskBasisSourcePlan,
    HaarTaskBasisValueRequest,
    live_row_energy,
    coefficient_support,
    pack_support_geometry,
    pack_epsilon_ztc_inference_relations,
    prepare_epsilon_ztc_inference_relation,
    materialize_selected_task_basis_documents,
    materialize_basis_complete_row_value_overlay_,
    materialize_requested_finite_product_task_basis_values,
    project_finite_product_target_rows,
    allocate_basis_autoembedding_packet,
    pack_basis_encoder_packets,
    prepare_basis_complete_row_value_overlay,
    select_basis_layout_positions,
    select_basis_row_layout_positions,
    select_nodes,
    task_basis_encoder_packet,
    task_basis_autoembedding_packet,
    task_basis_coordinate_metric_relation,
    task_basis_microbatch_source_groups,
    UniformPDF,
    UniformBudget,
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
    prepare_tinystories_haar_acquisition,
    tinystories_source_configuration_from_mapping,
)
from src.dnn.modules.task_basis_operations import (
    encode_epsilon_ztc_geometry,
    epsilon_ztc_execution_workspace,
    execute_epsilon_ztc_field,
    prepare_epsilon_ztc_inference_input,
)
from src.dnn.modules.task_basis_tokenizer import TaskBasisSpectralTokenizer


def open_task_basis_source(
    source_case: TaskBasisSourceCase,
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    decoded_cache: DecodedTensorCache,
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
                        decoded_cache,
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
                    return open_raster_catalog_source(
                        configuration,
                        decoded_cache,
                    )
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


class CoverPlan(NamedTuple):
    """Compact source plans and byte partitions for one physical cover."""

    sources: tuple[TaskBasisSource, ...]
    partitions: tuple[BytePartition, ...]


def _plan_cover(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
    selections: tuple[TaskBasisMicrobatchSelection, ...],
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
) -> tuple[TaskBasisSource, ...]:
    """Plan one cover without acquiring coefficient values or model state."""

    planned_groups: list[TaskBasisSource] = []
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
            layout_template_cache=layout_template_cache,
        )
        planned_groups.append(
            TaskBasisSource(member, sources[member.name], planned)
        )
    return tuple(planned_groups)


def plan_covers(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
    covers: tuple[tuple[TaskBasisMicrobatchSelection, ...], ...],
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
    value_acquisition_byte_capacity: int,
) -> tuple[CoverPlan, ...]:
    """Plan one optimizer transaction before either cover executes."""

    planned_covers = tuple(
        _plan_cover(
            source_members,
            sources,
            model_configuration,
            device,
            selections,
            layout_template_cache,
        )
        for selections in covers
    )
    group_counts = tuple(len(planned) for planned in planned_covers)
    group_offsets = tuple(accumulate(group_counts, initial=0))
    partitions = acquisition_partitions(
        tuple(
            source.plan
            for planned in planned_covers
            for source in planned
        ),
        value_acquisition_byte_capacity,
        device,
    )
    return tuple(
        CoverPlan(
            planned,
            partitions[group_offsets[position]:group_offsets[position + 1]],
        )
        for position, planned in enumerate(planned_covers)
    )


def prepare_task_basis_autoencoding_microbatch(
    plan: CoverPlan,
    device: torch.device,
    selection: Selection,
    selection_replay_seed: int,
    pdf_runtime: object,
    *,
    maximum_rows_per_cover: int,
    value_acquisition_byte_capacity: int,
) -> TaskBasisMicrobatch:
    """Lower one heterogeneous ragged physical microbatch in one data call."""

    layouts = complete_source_layouts(
        tuple(source.plan for source in plan.sources),
        plan.partitions,
    )
    prepared = prepare_task_basis_sources(
        plan.sources,
        layouts,
        selection,
        selection_replay_seed,
        pdf_runtime,
        device,
        maximum_rows_per_cover=maximum_rows_per_cover,
        value_acquisition_byte_capacity=value_acquisition_byte_capacity,
        retain_terminal_source_form=False,
    )
    return pack_task_basis_sources(prepared)


class AutoembeddingMicrobatch(NamedTuple):
    """One selected-only ragged packet and its source metric routing."""

    packet: BasisAutoembeddingTensorPacket
    member_names: tuple[str, ...]
    member_document_offsets: tuple[int, ...]


class _PreparedSource(NamedTuple):
    """One task document product and its physical acquisition route."""

    documents: TaskBasisSourceDocuments
    row_route: RowRoute


class RoutedLayout(NamedTuple):
    """One complete coefficient layout and its physical row route."""

    complete: CompleteTaskBasisDocumentLayout
    row_route: RowRoute


class _CompleteSource(NamedTuple):
    """One source group's complete domain, rows, values, and population law."""

    domain: EdgeDomain
    layout: TaskBasisLayoutSelection
    values: torch.Tensor
    preconditioning: PackedCoefficientPreconditioning


class _CompleteValues(NamedTuple):
    """One packed complete value relation retained through epsilon selection."""

    packet: BasisAutoembeddingTensorPacket
    sources: tuple[_CompleteSource, ...]
    source_forms: tuple[PackedSampledFields | None, ...]


class _EpsilonSelections(NamedTuple):
    """Selections retaining their one complete estimator value relation."""

    groups: tuple[tuple[Selection, TaskBasisLayoutSelection], ...]
    complete_values: _CompleteValues


class _AcquisitionWorkspace:
    """Immutable interval facts and the one active bounded Haar transform."""

    __slots__ = (
        "source_routes",
        "source_position",
        "interval",
        "transform",
    )

    def __init__(
        self,
        source_routes: tuple[RowRoute, ...],
    ) -> None:
        self.source_routes = source_routes
        self.source_position: int | None = None
        self.interval: tuple[int, int] | None = None
        self.transform: PackedHaarTransform | TextHaarTransform | None = None


def _source_byte_counts(
    plan: HaarTaskBasisSourcePlan | FiniteProductSourcePlan,
) -> torch.Tensor:
    """Project the common source-authored acquisition measure."""

    match plan:
        case (
            HaarTaskBasisSourcePlan(acquisition_byte_counts=byte_counts)
            | FiniteProductSourcePlan(acquisition_byte_counts=byte_counts)
        ):
            return byte_counts
        case unsupported:
            raise TypeError(
                f"unsupported acquisition measure {unsupported!r}"
            )


def acquisition_partitions(
    plans: tuple[HaarTaskBasisSourcePlan | FiniteProductSourcePlan, ...],
    byte_capacity: int,
    device: torch.device,
) -> tuple[BytePartition, ...]:
    """Bind source-authored byte measures through one bulk host transfer."""

    return byte_partitions(
        tuple(_source_byte_counts(plan) for plan in plans),
        byte_capacity,
        device,
    )


def complete_source_layouts(
    plans: tuple[HaarTaskBasisSourcePlan | FiniteProductSourcePlan, ...],
    partitions: tuple[BytePartition, ...],
) -> tuple[RoutedLayout, ...]:
    """Compile complete layouts and bind their retained physical routes."""

    complete = tuple(complete_task_basis_source_layout(plan) for plan in plans)
    routes = row_routes(
        partitions,
        tuple(layout.prepared.rows.document_offsets for layout in complete),
    )
    return tuple(
        RoutedLayout(layout, route)
        for layout, route in zip(complete, routes, strict=True)
    )


def task_basis_acquisition_workspace(
    microbatch: TaskBasisMicrobatch,
) -> _AcquisitionWorkspace:
    """Open one execution workspace over retained physical row routes."""

    return _AcquisitionWorkspace(tuple(
        source_span.row_route for source_span in microbatch.sources
    ))


def release_task_basis_acquisition_workspace_(
    workspace: _AcquisitionWorkspace,
) -> None:
    """Release the active source interval at terminal execution consumption."""

    workspace.source_position = None
    workspace.interval = None
    workspace.transform = None


def _realize_source_acquisition_route(
    source: object,
    plan: HaarTaskBasisSourcePlan | FiniteProductSourcePlan,
    route: RowRoute,
    device: torch.device,
) -> RowRoute:
    """Bind source-authoring counts at the post-selection acquisition boundary."""

    match source, plan:
        case TinyStoriesSource(), HaarTaskBasisSourcePlan(source_authority=TinyStoriesHaarSourcePlan() as text_plan):
            counts = prepare_tinystories_haar_acquisition(
                source, text_plan, device, route.partition.byte_capacity,
            )
            (partition,) = byte_partitions((counts,), route.partition.byte_capacity, "cpu")
            return route._replace(
                partition=partition,
                row_intervals=route.row_intervals.new_tensor(tuple(
                    (route.row_offsets[begin], route.row_offsets[limit])
                    for begin, limit in partition.document_intervals
                )).reshape(-1, 2),
            )
        case _:
            return route


def _acquire_selected_source_values_(
    destination: torch.Tensor,
    source_case: TaskBasisSourceCase,
    source: object,
    plan: HaarTaskBasisSourcePlan | FiniteProductSourcePlan,
    selection: TaskBasisLayoutSelection,
    route: RowRoute,
    device: torch.device,
) -> None:
    """Acquire one selection into final storage through bounded intervals."""

    route = _realize_source_acquisition_route(source, plan, route, device)
    for interval in route.partition.document_intervals:
        document_begin, document_limit = interval
        row_interval = (
            route.row_offsets[document_begin],
            route.row_offsets[document_limit],
        )
        row_begin, row_limit = row_interval
        match row_begin == row_limit:
            case True:
                pass
            case False:
                materialize_planned_task_basis_source_values(
                    source_case, source, plan, selection, interval, device,
                    output=destination[row_begin:row_limit], row_interval=row_interval,
                )


def prepare_task_basis_autoembedding_microbatch(
    plan: CoverPlan,
    device: torch.device,
    selection: Selection,
    selection_replay_seed: int,
    pdf_runtime: object,
    *,
    value_acquisition_byte_capacity: int,
    maximum_rows_per_cover: int,
) -> AutoembeddingMicrobatch:
    """Prepare one selection per full group, then acquire only its values in chunks.

    Planning, PDF/budget selection, population binding, metric routing, and
    final packet allocation are group-level relations. The physical capacity
    applies only after those relations exist, when requested coefficient values
    are acquired directly into their final packet rows. This retains one
    heterogeneous ragged 320-document relation without repeating policy work or
    manufacturing shard identities.
    """

    if value_acquisition_byte_capacity <= 0:
        raise ValueError("value acquisition byte capacity must be positive")
    planned_groups = plan.sources
    partitions = plan.partitions
    member_names = []
    member_document_offsets = [0]
    for group in planned_groups:
        member_names.append(group.member.name)
        member_document_offsets.append(
            member_document_offsets[-1]
            + _source_identities(group.plan).shape[0]
        )

    match selection.pdf:
        case CurrentEpsilonPDF() | FrozenEpsilonPDF():
            edge_layouts = complete_source_layouts(
                tuple(group.plan for group in planned_groups),
                partitions,
            )
        case UniformPDF() | LogLinearPDF() | PriorPDF():
            edge_layouts = ()
        case unsupported:
            raise TypeError(f"unsupported PDF policy {unsupported!r}")
    selected_sources = _select_sources(
        planned_groups,
        selection,
        selection_replay_seed,
        pdf_runtime,
        device,
        maximum_rows_per_cover,
        value_acquisition_byte_capacity,
        edge_layouts,
        False,
    )
    match selected_sources:
        case _EpsilonSelections(groups=selections):
            pass
        case tuple() as selections:
            pass
    selected_layouts = tuple(selected for _, selected in selections)
    preconditionings = tuple(
        bind_configured_coefficient_preconditioning(
            group.member.coefficient_preconditioning,
            task_basis_source_coefficient_row_boundary(
                group.member.source_case,
                group.plan,
                selected.rows,
            ),
            device,
        )
        for group, selected in zip(
            planned_groups,
            selected_layouts,
            strict=True,
        )
    )

    allocation = allocate_basis_autoembedding_packet(
        tuple(selected.rows for selected in selected_layouts),
        preconditionings,
        value_scalar_capacity=max(
            _value_scalar_capacity(group.plan) for group in planned_groups
        ),
        value_dtype=torch.float32,
    )
    match selected_sources:
        case _EpsilonSelections(complete_values=complete_values):
            for group_position, (selected, layout, source_values) in enumerate(
                zip(
                    selected_layouts,
                    edge_layouts,
                    complete_values.sources,
                    strict=True,
                )
            ):
                serialized_positions = (
                    layout.complete.prepared.input_serialized_row_positions.index_select(
                        0,
                        selected.complete_row_storage_positions,
                    )
                )
                destination = allocation.packet.values[
                    allocation.group_row_offsets[group_position]
                    : allocation.group_row_offsets[group_position + 1]
                ]
                selected_values = source_values.values.index_select(
                    0,
                    serialized_positions,
                )
                destination[
                    :, : selected_values.shape[1]
                ].copy_(selected_values)
                del serialized_positions, selected_values
            del source_values, complete_values
        case tuple():
            routes = row_routes(
                partitions,
                tuple(
                    selected.rows.document_offsets
                    for selected in selected_layouts
                ),
            )
            for group_position, (group, selected, route) in enumerate(zip(
                planned_groups,
                selected_layouts,
                routes,
                strict=True,
            )):
                _acquire_selected_source_values_(
                    allocation.packet.values[
                        allocation.group_row_offsets[group_position]
                        : allocation.group_row_offsets[group_position + 1]
                    ],
                    group.member.source_case,
                    group.source,
                    group.plan,
                    selected,
                    route,
                    device,
                )
    del selected_sources
    return AutoembeddingMicrobatch(
        packet=allocation.packet,
        member_names=tuple(member_names),
        member_document_offsets=tuple(member_document_offsets),
    )


def pack_task_basis_sources(
    prepared_sources: tuple[_PreparedSource, ...],
) -> TaskBasisMicrobatch:
    """Compose prepared source groups into the one heterogeneous model call."""

    document_counts = tuple(
        prepared.documents.encoder.rows.layout.document_offsets.shape[0] - 1
        for prepared in prepared_sources
    )
    document_limits = []
    document_limit = 0
    for document_count in document_counts:
        document_limit += document_count
        document_limits.append(document_limit)
    member_document_offsets = (0, *document_limits)
    packed = pack_basis_encoder_packets(
        tuple(prepared.documents.encoder for prepared in prepared_sources)
    )
    source_spans = tuple(
        TaskBasisSourceSpan(
            prepared.documents,
            document_begin,
            document_limit,
            prepared.row_route,
        )
        for (
            prepared,
            document_begin,
            document_limit,
        ) in zip(
            prepared_sources,
            member_document_offsets[:-1],
            member_document_offsets[1:],
            strict=True,
        )
    )
    return TaskBasisMicrobatch(
        sources=source_spans,
        packed=packed,
    )


def plan_task_basis_source(
    source_case: TaskBasisSourceCase,
    source: object,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    *,
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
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
                layout_template_cache,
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
                coefficient_layout=compile_compact_haar_task_basis_layout(
                    source_shapes,
                    dragon.haar.levels,
                    dragon.authority.channels,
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
                descriptor_width=descriptor_width,
                acquisition_byte_counts=dragon_plan.acquisition_byte_counts,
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
                coefficient_layout=compile_compact_haar_task_basis_layout(
                    query.query_grid_sizes,
                    query.query_depths,
                    3,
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
                descriptor_width=descriptor_width,
                acquisition_byte_counts=text_plan.acquisition_byte_counts,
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
                coefficient_layout=compile_compact_haar_task_basis_layout(
                    schedule.native_shapes,
                    schedule.query_depths,
                    schedule.runtime_scalar_counts,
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
                descriptor_width=descriptor_width,
                acquisition_byte_counts=schedule.acquisition_byte_counts,
            )
        case MotionChirpletConfig(), motion:
            return plan_motion_chirplet_source(
                motion,
                source_case,
                descriptor_width,
                sample_ids,
                device,
            )
        case PulseEchoConfig(), pulse_echo:
            return plan_pulse_echo_source(
                pulse_echo,
                source_case,
                descriptor_width,
                sample_ids,
                device,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def _coefficient_layout(
    planned: object,
) -> (
    PackedCompactHaarTaskBasisLayout
    | CompactFiniteProductLayout
):
    match planned:
        case HaarTaskBasisSourcePlan() as plan:
            return plan.coefficient_layout
        case FiniteProductSourcePlan() as plan:
            return plan.task_basis.coefficient_layout
        case unsupported:
            raise TypeError(f"unsupported planned task-basis source {unsupported!r}")


def complete_task_basis_source_layout(
    planned: object,
) -> CompleteTaskBasisDocumentLayout:
    """Expand the compact authority once for decoder targets and metrics."""

    match planned:
        case HaarTaskBasisSourcePlan(
            coefficient_layout=PackedCompactHaarTaskBasisLayout() as compact,
            descriptor_width=descriptor_width,
        ):
            return compile_explicit_haar_task_basis_layout(
                compact,
                descriptor_width,
            )
        case FiniteProductSourcePlan(
            task_basis=FiniteProductPlan(
                analysis_plan=FiniteProductStructure() as compact,
                coefficient_layout=CompactFiniteProductLayout() as layout,
            )
        ):
            return explicit_finite_product_layout(
                compact,
                layout,
            )
        case unsupported:
            raise TypeError(
                f"explicit layout requires one compact source plan, got {unsupported!r}"
            )


def _value_scalar_capacity(
    planned: object,
) -> int:
    """Return the planning-owned physical coefficient value width once."""

    match planned:
        case (
            HaarTaskBasisSourcePlan(
                value_scalar_capacity=value_scalar_capacity,
            )
            | FiniteProductSourcePlan(
                value_scalar_capacity=value_scalar_capacity,
            )
        ):
            return value_scalar_capacity
        case unsupported:
            raise TypeError(
                "coefficient value capacity requires one planned source, got "
                f"{unsupported!r}"
            )


def _edge_input_layout(
    layout: CompleteTaskBasisDocumentLayout,
) -> TaskBasisLayoutSelection:
    """Retain the complete causal rows and their original source identity."""

    return TaskBasisLayoutSelection(
        rows=layout.prepared.rows,
        complete_row_storage_positions=(
            layout.prepared.serialized_input_row_positions
        ),
    )


def _edge_input_geometry(
    inputs: tuple[_CompleteSource, ...],
) -> object:
    """Pack exact geometry metadata beside input-derived support scale."""

    return pack_support_geometry(tuple(
        coefficient_support(
            prepared.layout.rows,
            prepared.domain.topology,
            prepared.domain.geometry,
            prepared.domain.runtime_scalar_counts,
            prepared.domain.address_column_counts,
            live_row_energy(
                prepared.values,
                prepared.layout.rows.valid_counts,
            ),
        )
        for prepared in inputs
    ))


def _resolved_epsilon_ztc_authority(
    estimator: object,
    members: tuple[TaskBasisSourceMember, ...],
) -> tuple[
    TaskBasisSpectralTokenizer,
    tuple[CoefficientPopulationPreconditioning, ...],
]:
    """Resolve current or frozen model state before shared edge execution."""

    from codec.frozen_epsilon_ztc_online_runtime import (
        FrozenEpsilonZTCOnlineRuntime,
    )

    match estimator:
        case TaskBasisSpectralTokenizer() as model:
            return model, tuple(
                member.coefficient_preconditioning for member in members
            )
        case FrozenEpsilonZTCOnlineRuntime(
            model=model,
            retained_source_members=retained_members,
        ):
            preconditionings = []
            for member in members:
                retained = task_basis_source_member_by_name(
                    retained_members,
                    member.name,
                )
                match (
                    retained.source_member_authority_sha256
                    == member.source_member_authority_sha256
                ):
                    case True:
                        preconditionings.append(
                            retained.coefficient_preconditioning
                        )
                    case False:
                        raise ValueError(
                            "frozen epsilon-ZTC source authority differs from "
                            f"current source member {member.name!r}"
                        )
            return model, tuple(preconditionings)
        case unsupported:
            raise TypeError(
                "unsupported epsilon-ZTC runtime authority "
                f"{unsupported!r}"
            )


def _prepare_edge_inputs(
    groups: tuple[TaskBasisSource, ...],
    preconditionings: tuple[CoefficientPopulationPreconditioning, ...],
    layouts: tuple[RoutedLayout, ...],
    device: torch.device,
    maximum_rows_per_cover: int,
    retain_terminal_source_form: bool,
) -> _CompleteValues:
    """Acquire complete values directly into the sole estimator packet."""

    domains = tuple(
        explicit_edge_domain(layout.complete) for layout in layouts
    )
    input_layouts = tuple(
        _edge_input_layout(layout.complete) for layout in layouts
    )
    routes = tuple(layout.row_route for layout in layouts)
    bound_preconditionings = tuple(
        bind_configured_coefficient_preconditioning(
            configured_preconditioning,
            task_basis_source_coefficient_row_boundary(
                group.member.source_case,
                group.plan,
                input_layout.rows,
            ),
            device,
        )
        for group, configured_preconditioning, input_layout in zip(
            groups,
            preconditionings,
            input_layouts,
            strict=True,
        )
    )
    allocation = allocate_basis_autoembedding_packet(
        tuple(input_layout.rows for input_layout in input_layouts),
        bound_preconditionings,
        value_scalar_capacity=max(
            _value_scalar_capacity(group.plan) for group in groups
        ),
        value_dtype=torch.float32,
    )
    prepared = []
    source_forms = []
    for group, preconditioning, domain, input_layout, route in zip(
        groups,
        bound_preconditionings,
        domains,
        input_layouts,
        routes,
        strict=True,
    ):
        group_position = len(prepared)
        values = allocation.packet.values[
            allocation.group_row_offsets[group_position]
            : allocation.group_row_offsets[group_position + 1],
            : _value_scalar_capacity(group.plan),
        ]
        terminal_source_form_accumulator = _prepare_terminal_source_form(
            group,
            layouts[group_position].complete,
            retain_terminal_source_form,
            device,
        )
        route = _realize_source_acquisition_route(group.source, group.plan, route, device)
        covers = row_covers(route, maximum_rows_per_cover)
        for begin, limit, _, cover_values in task_basis_source_complete_value_covers(
            group,
            layouts[group_position].complete,
            device,
            covers,
            terminal_source_form_accumulator,
        ):
            values[begin:limit, : cover_values.shape[1]].copy_(cover_values)
            del cover_values
        prepared.append(_CompleteSource(
            domain,
            input_layout,
            values,
            preconditioning,
        ))
        source_forms.append(
            _finalize_terminal_source_form_accumulator(
                terminal_source_form_accumulator,
            )
        )
    return _CompleteValues(
        allocation.packet,
        tuple(prepared),
        tuple(source_forms),
    )


def _epsilon_ztc_pdfs(
    estimator_model: TaskBasisSpectralTokenizer,
    complete_values: _CompleteValues,
    configured_budget: int | UniformBudget,
    *,
    physical_row_capacity: int,
) -> tuple[torch.Tensor, ...]:
    """Evaluate one packed edge field and lower it to source PDFs."""

    inputs = complete_values.sources
    geometry = _edge_input_geometry(inputs)
    geometry_tokens = encode_epsilon_ztc_geometry(estimator_model, geometry)
    token_counts = geometry_tokens.document_offsets.diff()
    document_base = 0
    relations = []
    edge_counts = []
    for prepared in inputs:
        index = prepared.domain.topology.index
        document_count = prepared.layout.rows.document_offsets.shape[0] - 1
        edge_count = index.child_positions.shape[0]
        relations.append(prepare_epsilon_ztc_inference_relation(
            index,
            prepared.layout.rows.refinement_node_positions,
            prepared.layout.rows.document_offsets,
            token_counts[document_base:document_base + document_count],
            torch.arange(
                edge_count,
                dtype=torch.int64,
                device=index.child_positions.device,
            ),
        ))
        edge_counts.append(edge_count)
        document_base += document_count
    sequence = pack_epsilon_ztc_inference_relations(tuple(relations))
    inference = prepare_epsilon_ztc_inference_input(
        estimator_model,
        sequence,
        geometry_tokens.token_ids,
        complete_values.packet,
        physical_row_capacity=physical_row_capacity,
    )
    with torch.no_grad():
        execution = execute_epsilon_ztc_field(
            estimator_model,
            inference,
            epsilon_ztc_execution_workspace(
                estimator_model,
                inference,
                physical_row_capacity=physical_row_capacity,
            ),
        )
    fields = tuple(torch.split(
        torch.stack((
            execution.deep.log_critical_epsilon,
            execution.deep.positive_precision,
        ), dim=1),
        edge_counts,
    ))
    return tuple(
        epsilon_row_pdf(
            prepared.domain.row_segments,
            field,
            edge_measure(prepared.domain, field, configured_budget),
        )
        for prepared, field in zip(inputs, fields, strict=True)
    )


def _select_source(
    source_case: TaskBasisSourceCase,
    source: object,
    planned: object,
    selection: Selection,
    replay_seed: int,
    device: torch.device,
    maximum_rows_per_cover: int,
    value_acquisition_byte_capacity: int,
    pdf: object,
) -> tuple[Selection, TaskBasisLayoutSelection]:
    """Realize one PDF and budget, then lower its sole compact race."""

    layout = _coefficient_layout(planned)
    source_identities = _source_identities(planned)
    budgets = document_coefficient_row_budgets(
        source_identities,
        selection.budget,
        replay_seed=replay_seed,
        device=layout.blocks.row_counts.device,
    )
    match pdf, layout, source_case, source, planned:
        case torch.Tensor() as pdf, _, _, _, _:
            pass
        case UniformPDF() as pdf, _, _, _, _:
            pass
        case LogLinearPDF(), _, _, _, _:
            pdf = log_linear_row_pdf(
                layout.blocks,
                source_identities,
                replay_seed=replay_seed,
            )
        case (
            PriorPDF(),
            CompactFiniteProductLayout(),
            AudioChirpletConfig(),
            AudioRatePopulation() as population,
            FiniteProductSourcePlan() as audio,
        ):
            pdf = audio_chirplet_prior(
                population,
                audio,
                device=device,
                maximum_rows_per_cover=maximum_rows_per_cover,
                value_acquisition_byte_capacity=(
                    value_acquisition_byte_capacity
                ),
            )
        case unsupported:
            raise TypeError(f"unsupported compact selection {unsupported!r}")
    realized = Selection(pdf, budgets)
    prefix = race_prefix(
        layout.blocks,
        realized,
        source_identities,
        layout.mandatory_row_counts,
        replay_seed=replay_seed,
    )
    match layout, planned:
        case PackedCompactHaarTaskBasisLayout(), HaarTaskBasisSourcePlan():
            selected = select_compact_haar_task_basis_layout(
                layout, prefix, budgets
            )
        case (
            CompactFiniteProductLayout(),
            FiniteProductSourcePlan(
                task_basis=FiniteProductPlan(
                    analysis_plan=FiniteProductStructure() as compact
                )
            ),
        ):
            selected = select_compact_finite_product_task_basis_layout(
                compact, layout, prefix, budgets
            )
        case unsupported:
            raise TypeError(f"unsupported compact layout {unsupported!r}")
    return realized, selected


def _select_sources(
    groups: tuple[TaskBasisSource, ...],
    policy: Selection,
    replay_seed: int,
    pdf_runtime: object,
    device: torch.device,
    maximum_rows_per_cover: int,
    value_acquisition_byte_capacity: int,
    edge_layouts: tuple[RoutedLayout, ...],
    retain_terminal_source_form: bool,
) -> tuple[tuple[Selection, TaskBasisLayoutSelection], ...] | _EpsilonSelections:
    """Resolve one PDF policy and apply the shared compact selector."""

    match policy.pdf:
        case CurrentEpsilonPDF() | FrozenEpsilonPDF():
            model, preconditionings = _resolved_epsilon_ztc_authority(
                pdf_runtime,
                tuple(group.member for group in groups),
            )
            complete_values = _prepare_edge_inputs(
                groups,
                preconditionings,
                edge_layouts,
                device,
                maximum_rows_per_cover,
                retain_terminal_source_form,
            )
            pdfs = _epsilon_ztc_pdfs(
                model,
                complete_values,
                policy.budget,
                physical_row_capacity=maximum_rows_per_cover,
            )
        case UniformPDF() | LogLinearPDF() | PriorPDF():
            pdfs = (policy.pdf,) * len(groups)
        case unsupported:
            raise TypeError(f"unsupported PDF policy {unsupported!r}")
    selections = tuple(
        _select_source(
            group.member.source_case,
            group.source,
            group.plan,
            policy,
            replay_seed,
            device,
            maximum_rows_per_cover,
            value_acquisition_byte_capacity,
            pdf,
        )
        for group, pdf in zip(groups, pdfs, strict=True)
    )
    match policy.pdf:
        case CurrentEpsilonPDF() | FrozenEpsilonPDF():
            return _EpsilonSelections(selections, complete_values)
        case UniformPDF() | LogLinearPDF() | PriorPDF():
            return selections
        case unsupported:
            raise TypeError(f"unsupported PDF policy {unsupported!r}")


def _source_identities(
    planned: object,
) -> torch.Tensor:
    """Project source identities through the one planned-source match."""

    match planned:
        case (
            HaarTaskBasisSourcePlan()
            | FiniteProductSourcePlan()
        ) as plan:
            return plan.source_identities
        case unsupported:
            raise TypeError(f"unsupported planned task-basis source {unsupported!r}")


def task_basis_source_coefficient_row_boundary(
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
        case unsupported:
            raise TypeError(
                "unsupported coefficient-row boundary "
                f"{unsupported!r}"
            )


def _planned_haar_task_basis_value_request(
    selection: TaskBasisLayoutSelection,
    document_begin: int = 0,
    row_interval: tuple[int, int] | None = None,
) -> HaarTaskBasisValueRequest:
    """Project one selected relation without re-lowering its row identities."""

    rows = slice(None) if row_interval is None else slice(*row_interval)
    request = HaarTaskBasisValueRequest(
        addresses=selection.rows.addresses[rows],
        document_ids=selection.rows.document_ids[rows],
        complete_row_positions=selection.rows.complete_row_positions[rows],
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
    *,
    output: torch.Tensor | None = None,
    row_interval: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Acquire one immutable selected-row product at the source boundary."""

    complete_row_storage_positions = (
        selection.complete_row_storage_positions[
            slice(None) if row_interval is None else slice(*row_interval)
        ]
    )

    match source_case, planned:
        case (
            AudioChirpletConfig(),
            FiniteProductSourcePlan() as plan,
        ):
            values = materialize_audio_source_rows(
                plan,
                complete_row_storage_positions,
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
                    row_interval,
                ),
                output,
            )
        case (
            MotionChirpletConfig() | PulseEchoConfig(),
            FiniteProductSourcePlan() as plan,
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
            values = materialize_requested_finite_product_task_basis_values(
                plan,
                request,
                source_blocks,
                source_values,
            )
        case unsupported:
            raise TypeError(f"unsupported planned task-basis source {unsupported!r}")

    if output is None:
        return values
    destination = output[:, :values.shape[1]]
    destination.copy_(values)
    return destination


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
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project one common Haar request through its retained source transform."""

    match transform:
        case PackedHaarTransform():
            width = transform.sampled_fields.values.shape[1]
        case TextHaarTransform():
            width = transform.solid_rgb_uint8.shape[1]
    destination = (
        torch.empty((request.addresses.shape[0], width), dtype=torch.float32, device=request.addresses.device)
        if output is None else output[:, :width]
    )
    match transform:
        case PackedHaarTransform():
            return select_packed_haar_transform_values(
                transform,
                request.addresses,
                request.document_ids,
                destination,
            )
        case TextHaarTransform():
            return materialize_requested_text_haar_values(*transform, request, destination)


class _HaarTerminalSourceFormAccumulator(NamedTuple):
    """One packed target populated during the existing bounded acquisition."""

    source_form: PackedSampledFields
    document_value_offsets: tuple[int, ...]
    synthesis: HaarRasterSynthesisAccumulator | None


def _prepare_terminal_source_form(
    task_source: TaskBasisSource,
    complete_layout: CompleteTaskBasisDocumentLayout,
    retain_terminal_source_form: bool,
    device: torch.device,
) -> _HaarTerminalSourceFormAccumulator | PackedSampledFields | None:
    """Acquire or allocate the evaluation-only terminal target once."""

    match retain_terminal_source_form, task_source:
        case False, _:
            return None
        case (
            True,
            TaskBasisSource(
                TaskBasisSourceMember(source_case=HaarTaskBasisConfig()),
                _,
                HaarTaskBasisSourcePlan(
                    source_authority=source_plan,
                    source_shapes=source_shapes,
                    value_scalar_capacity=value_scalar_capacity,
                ),
            ),
        ):
            sampled_geometry = packed_sampled_field_geometry(
                source_shapes.to(device=device),
                complete_layout.prepared.runtime_scalar_counts.to(
                    device=device,
                ),
            )
        case (
            True,
            TaskBasisSource(
                TaskBasisSourceMember(source_case=AudioChirpletConfig()),
                _,
                FiniteProductSourcePlan(
                    source_authority=AudioRateSelection() as selection,
                ),
            ),
        ):
            return sample_audio_chirplet_source_clips(
                selection,
                device=device,
            ).samples
        case (
            True,
            TaskBasisSource(
                TaskBasisSourceMember(source_case=MotionChirpletConfig()),
                _,
                FiniteProductSourcePlan() as plan,
            ),
        ):
            return materialize_motion_evaluation_sampled_fields(plan, device)
        case (
            True,
            TaskBasisSource(
                TaskBasisSourceMember(source_case=PulseEchoConfig()),
                PulseEchoSource() as source,
                FiniteProductSourcePlan() as plan,
            ),
        ):
            return materialize_pulse_echo_evaluation_sampled_fields(
                source,
                plan,
                device,
            )
        case unsupported:
            raise TypeError(
                "unsupported terminal source-form preparation "
                f"{unsupported!r}"
            )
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
    accumulator: (
        _HaarTerminalSourceFormAccumulator
        | PackedSampledFields
        | None
    ),
    transform: PackedHaarTransform | TextHaarTransform,
    document_interval: tuple[int, int],
) -> None:
    """Copy a native interval once; analytic text is folded cover by cover."""

    match accumulator, transform:
        case None, _:
            pass
        case PackedSampledFields(), _:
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
    accumulator: (
        _HaarTerminalSourceFormAccumulator
        | PackedSampledFields
        | None
    ),
    transform: PackedHaarTransform | TextHaarTransform,
    values: torch.Tensor,
    rows: PackedBasisRowLayout,
) -> None:
    """Synthesize analytic text from the complete values already produced."""

    match accumulator, transform:
        case None, _:
            pass
        case PackedSampledFields(), _:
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
    accumulator: (
        _HaarTerminalSourceFormAccumulator
        | PackedSampledFields
        | None
    ),
) -> PackedSampledFields | None:
    """Return the native target or finish the one analytic text inverse."""

    match accumulator:
        case None:
            return None
        case PackedSampledFields() as source_form:
            return source_form
        case _HaarTerminalSourceFormAccumulator(source_form, _, None):
            return source_form
        case _HaarTerminalSourceFormAccumulator(
            synthesis=HaarRasterSynthesisAccumulator() as synthesis,
        ):
            return finalize_haar_raster_synthesis_accumulator(synthesis)


class RowCover(NamedTuple):
    """One bounded document interval and its complete serialized row span."""

    documents: tuple[int, int]
    rows: tuple[int, int]


def row_covers(
    route: RowRoute,
    maximum_rows_per_cover: int,
) -> tuple[RowCover, ...]:
    """Partition one retained complete row route without device inspection."""

    document_offsets = route.row_offsets
    row_count = document_offsets[-1]
    acquisition_intervals = route.partition.document_intervals
    acquisition_position = 0
    begin = 0
    covers = []
    while begin < row_count:
        while begin >= document_offsets[
            acquisition_intervals[acquisition_position][1]
        ]:
            acquisition_position += 1
        acquisition_interval = acquisition_intervals[acquisition_position]
        acquisition_row_limit = document_offsets[acquisition_interval[1]]
        capacity_limit = min(begin + maximum_rows_per_cover, row_count)
        boundary = document_offsets[
            bisect_right(document_offsets, capacity_limit) - 1
        ]
        limit = min(
            boundary if boundary > begin else capacity_limit,
            acquisition_row_limit,
        )
        covers.append(RowCover(acquisition_interval, (begin, limit)))
        begin = limit
    return tuple(covers)


def task_basis_source_complete_value_covers(
    task_source: TaskBasisSource,
    complete_layout: CompleteTaskBasisDocumentLayout,
    device: torch.device,
    covers: tuple[RowCover, ...],
    terminal_source_form_accumulator: (
        _HaarTerminalSourceFormAccumulator
        | PackedSampledFields
        | None
    ),
) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """Yield bounded heterogeneous row covers from one prepared source plan."""

    match task_source:
        case TaskBasisSource(
            TaskBasisSourceMember(source_case=source_case),
            source,
            planned,
        ):
            pass
    rows = complete_layout.prepared.rows
    retained_haar_interval = None
    retained_haar_transform = None
    for cover in covers:
        acquisition_document_begin, acquisition_document_limit = (
            cover.documents
        )
        begin, limit = cover.rows
        positions = torch.arange(
            begin,
            limit,
            dtype=torch.int64,
            device=rows.addresses.device,
        )
        cover_rows = select_basis_row_layout_positions(rows, positions)
        cover_selection = TaskBasisLayoutSelection(
            rows=cover_rows,
            complete_row_storage_positions=(
                complete_layout.prepared.serialized_input_row_positions.index_select(
                    0,
                    positions,
                )
            ),
        )
        match source_case, planned, terminal_source_form_accumulator:
            case (
                HaarTaskBasisConfig(),
                HaarTaskBasisSourcePlan(),
                _,
            ):
                acquisition_interval = (
                    acquisition_document_begin,
                    acquisition_document_limit,
                )
                match acquisition_interval == retained_haar_interval:
                    case True:
                        transform = retained_haar_transform
                    case False:
                        retained_haar_interval = None
                        retained_haar_transform = None
                        transform = None
                        transform = _acquire_planned_haar_transform(
                            source,
                            planned,
                            acquisition_interval,
                            device,
                        )
                        retained_haar_interval = acquisition_interval
                        retained_haar_transform = transform
                        _retain_terminal_source_form_interval_(
                            terminal_source_form_accumulator,
                            transform,
                            acquisition_interval,
                        )
                match transform:
                    case PackedHaarTransform() | TextHaarTransform():
                        values = _select_planned_haar_transform_values(
                            transform,
                            _planned_haar_task_basis_value_request(
                                cover_selection,
                                acquisition_document_begin,
                            ),
                        )
                        _accumulate_terminal_source_form_cover_(
                            terminal_source_form_accumulator,
                            transform,
                            values,
                            cover_rows,
                        )
                    case unsupported:
                        raise TypeError(
                            f"unsupported retained Haar transform {unsupported!r}"
                        )
            case (
                AudioChirpletConfig(),
                FiniteProductSourcePlan() as plan,
                PackedSampledFields() as clips,
            ):
                values = materialize_audio_clip_rows(
                    plan,
                    cover_selection.complete_row_storage_positions,
                    clips,
                )
            case (
                MotionChirpletConfig() | PulseEchoConfig(),
                FiniteProductSourcePlan() as plan,
                PackedSampledFields() as target,
            ):
                values = project_finite_product_target_rows(
                    plan,
                    cover_selection.complete_row_storage_positions,
                    target,
                )
            case (
                AudioChirpletConfig()
                | MotionChirpletConfig()
                | PulseEchoConfig(),
                FiniteProductSourcePlan(),
                None,
            ):
                values = materialize_planned_task_basis_source_values(
                    source_case,
                    source,
                    planned,
                    cover_selection,
                    (
                        acquisition_document_begin,
                        acquisition_document_limit,
                    ),
                    device,
                )
            case unsupported:
                raise TypeError(
                    f"unsupported complete source cover {unsupported!r}"
                )
        yield begin, limit, positions, values
        del positions, values, cover_rows, cover_selection
    del retained_haar_transform


def _packet_value_covers(
    values: torch.Tensor,
    maximum_rows_per_cover: int,
) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """Expose one retained tensor through the common bounded cover relation."""

    row_count = values.shape[0]
    for begin in range(0, row_count, maximum_rows_per_cover):
        limit = min(begin + maximum_rows_per_cover, row_count)
        positions = torch.arange(
            begin,
            limit,
            dtype=torch.int64,
            device=values.device,
        )
        yield begin, limit, positions, values[begin:limit]


def _fold_complete_values(
    complete_layout: CompleteTaskBasisDocumentLayout,
    preconditioning: PackedCoefficientPreconditioning,
    covers: Iterator[tuple[int, int, torch.Tensor, torch.Tensor]],
    scalar_capacity: int,
) -> tuple[CompleteTaskBasisDocuments, TaskBasisCoefficientMetricBaseline]:
    """Fold row energy and the FP64 target baseline from bounded covers."""

    rows = complete_layout.prepared.rows
    row_energy = torch.empty(
        rows.addresses.shape[0],
        dtype=torch.float32,
        device=rows.addresses.device,
    )
    metric_baseline = allocate_task_basis_coefficient_metric_baseline(
        scalar_capacity,
        rows,
    )
    for _, _, positions, values in covers:
        accumulate_task_basis_coefficient_metric_baseline_(
            metric_baseline,
            values,
            rows,
            positions,
            preconditioning,
        )
        row_energy.index_copy_(
            0,
            positions,
            live_row_energy(
                values,
                rows.valid_counts.index_select(0, positions),
            ),
        )
    return (
        complete_task_basis_documents_from_row_energy(
            complete_layout,
            row_energy,
        ),
        metric_baseline,
    )


def _retain_complete_value_covers(
    covers: Iterator[tuple[int, int, torch.Tensor, torch.Tensor]],
    retained_positions: torch.Tensor,
    retained_offsets: tuple[int, ...],
    retained_values: torch.Tensor,
) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """Gather each requested cover span through one retained bound relation."""

    for cover_position, cover in enumerate(covers):
        begin, limit, _, values = cover
        retained_begin = retained_offsets[cover_position]
        retained_limit = retained_offsets[cover_position + 1]
        requested_positions = retained_positions[
            retained_begin:retained_limit
        ]
        requested_values = values.index_select(
            0,
            requested_positions - begin,
        )
        retained_values[
            retained_begin:retained_limit,
            : requested_values.shape[1],
        ] = requested_values
        yield cover


def _complete_source_values(
    task_source: TaskBasisSource,
    complete_layout: CompleteTaskBasisDocumentLayout,
    preconditioning: PackedCoefficientPreconditioning,
    retained_complete_row_positions: torch.Tensor,
    device: torch.device,
    maximum_rows_per_cover: int,
    route: RowRoute,
    retain_terminal_source_form: bool,
) -> tuple[
    CompleteTaskBasisDocuments,
    torch.Tensor,
    TaskBasisCoefficientMetricBaseline,
    PackedSampledFields | None,
]:
    """Read each complete row once, retaining only an explicit row subset."""

    planned = task_source.plan
    rows = complete_layout.prepared.rows
    scalar_capacity = _value_scalar_capacity(planned)
    retained_values = torch.zeros(
        (retained_complete_row_positions.shape[0], scalar_capacity),
        dtype=torch.float32,
        device=rows.addresses.device,
    )
    terminal_source_form_accumulator = _prepare_terminal_source_form(
        task_source,
        complete_layout,
        retain_terminal_source_form,
        device,
    )
    cover_route = row_covers(
        route,
        maximum_rows_per_cover,
    )
    cover_limits = retained_complete_row_positions.new_tensor(
        tuple(cover.rows[1] for cover in cover_route),
    )
    retained_offsets = (0, *torch.searchsorted(
        retained_complete_row_positions,
        cover_limits,
    ).to(device="cpu").tolist())
    covers = _retain_complete_value_covers(
        task_basis_source_complete_value_covers(
            task_source,
            complete_layout,
            device,
            cover_route,
            terminal_source_form_accumulator,
        ),
        retained_complete_row_positions,
        retained_offsets,
        retained_values,
    )
    complete, metric_baseline = _fold_complete_values(
        complete_layout,
        preconditioning,
        covers,
        scalar_capacity,
    )
    return (
        complete,
        retained_values,
        metric_baseline,
        _finalize_terminal_source_form_accumulator(
            terminal_source_form_accumulator,
        ),
    )


def prepare_task_basis_sources(
    groups: tuple[TaskBasisSource, ...],
    layouts: tuple[RoutedLayout, ...],
    policy: Selection,
    selection_replay_seed: int,
    pdf_runtime: object,
    device: torch.device,
    *,
    maximum_rows_per_cover: int,
    value_acquisition_byte_capacity: int,
    retain_terminal_source_form: bool,
) -> tuple[_PreparedSource, ...]:
    """Lower compact source plans directly into final encoder authorities."""

    selected_sources = _select_sources(
        groups,
        policy,
        selection_replay_seed,
        pdf_runtime,
        device,
        maximum_rows_per_cover,
        value_acquisition_byte_capacity,
        layouts,
        retain_terminal_source_form,
    )
    match selected_sources:
        case _EpsilonSelections(groups=selections):
            pass
        case tuple() as selections:
            pass
    prepared_sources = []
    for group_position, (
        group,
        (selection, compact_selection),
        layout,
    ) in enumerate(zip(
        groups,
        selections,
        layouts,
        strict=True,
    )):
        complete_layout = layout.complete
        route = _realize_source_acquisition_route(group.source, group.plan, layout.row_route, device)
        complete_row_storage_positions = (
            complete_layout.prepared.input_serialized_row_positions.index_select(
                0,
                compact_selection.complete_row_storage_positions,
            )
        )
        retained_nodes = torch.zeros_like(
            complete_layout.topology.node_mandatory
        )
        retained_nodes.index_fill_(
            0,
            complete_layout.prepared.rows.refinement_node_positions.index_select(
                0,
                complete_row_storage_positions,
            ),
            True,
        )
        selected_layout = select_nodes(complete_layout, retained_nodes)
        match selected_sources:
            case _EpsilonSelections(complete_values=complete_values):
                retained_source = complete_values.sources[group_position]
                source_values = retained_source.values
                preconditioning = retained_source.preconditioning
                complete, metric_baseline = _fold_complete_values(
                    complete_layout,
                    preconditioning,
                    _packet_value_covers(
                        source_values,
                        maximum_rows_per_cover,
                    ),
                    _value_scalar_capacity(group.plan),
                )
                selected_values = source_values.index_select(
                    0,
                    selected_layout.complete_row_storage_positions,
                )
                terminal_source_form = (
                    complete_values.source_forms[group_position]
                )
            case tuple():
                preconditioning = bind_configured_coefficient_preconditioning(
                    group.member.coefficient_preconditioning,
                    task_basis_source_coefficient_row_boundary(
                        group.member.source_case,
                        group.plan,
                        complete_layout.prepared.rows,
                    ),
                    device,
                )
                (
                    complete,
                    selected_values,
                    metric_baseline,
                    terminal_source_form,
                ) = _complete_source_values(
                    group,
                    complete_layout,
                    preconditioning,
                    selected_layout.complete_row_storage_positions,
                    device,
                    maximum_rows_per_cover,
                    route,
                    retain_terminal_source_form,
                )
        target, rate_observations = materialize_selected_task_basis_documents(
            complete,
            selected_layout,
            selected_values,
            selection.budget,
        )
        encoder = task_basis_encoder_packet(
            target,
            complete,
            rate_observations,
            preconditioning,
        )
        prepared_sources.append(_PreparedSource(
            TaskBasisSourceDocuments(
                group,
                complete,
                encoder,
                TaskBasisTarget(
                    target.geometry,
                    target.rows.values.shape[1],
                    metric_baseline,
                    terminal_source_form,
                ),
            ),
            route,
        ))
    match selected_sources:
        case _EpsilonSelections(complete_values=complete_values):
            del source_values, retained_source, complete_values
        case tuple():
            pass
    del selected_sources
    return tuple(prepared_sources)


def _source_interval_bounds(
    route: PackedBasisCompleteRowRoute,
    complete_row_storage_positions: torch.Tensor,
) -> tuple[int, ...]:
    """Locate retained contiguous source intervals without row-sized owners."""

    return tuple(
        torch.searchsorted(
            complete_row_storage_positions,
            route.source_complete_row_offsets,
        ).to(device="cpu").tolist()
    )


def _haar_interval_transform(
    workspace: _AcquisitionWorkspace,
    source_position: int,
    source: object,
    plan: HaarTaskBasisSourcePlan,
    interval: tuple[int, int],
    device: torch.device,
) -> PackedHaarTransform | TextHaarTransform:
    """Release then acquire through the sole active source/interval owner."""

    match (
        workspace.source_position == source_position
        and workspace.interval == interval
    ), workspace.transform:
        case True, (PackedHaarTransform() | TextHaarTransform()) as transform:
            return transform
        case False, _:
            release_task_basis_acquisition_workspace_(workspace)
            transform = _acquire_planned_haar_transform(
                source,
                plan,
                interval,
                device,
            )
            workspace.source_position = source_position
            workspace.interval = interval
            workspace.transform = transform
            return transform
        case unsupported:
            raise TypeError(f"unsupported Haar acquisition state {unsupported!r}")


def _materialize_haar_values(
    workspace: _AcquisitionWorkspace,
    source_position: int,
    source: object,
    plan: HaarTaskBasisSourcePlan,
    source_layout: CompleteTaskBasisDocumentLayout,
    complete_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Project ordered sparse rows through bounded monotone transform lifetimes."""

    rows = source_layout.prepared.rows
    values = rows.addresses.new_zeros(
        (complete_positions.shape[0], plan.value_scalar_capacity),
        dtype=torch.float32,
    )
    for interval, request_begin, request_limit, selection in (
        _source_interval_requests(
            workspace,
            source_position,
            source_layout,
            complete_positions,
        )
    ):
        _select_planned_haar_transform_values(
            _haar_interval_transform(
                workspace,
                source_position,
                source,
                plan,
                interval,
                device,
            ),
            _planned_haar_task_basis_value_request(
                selection,
                interval[0],
            ),
            values[request_begin:request_limit],
        )
    return values


def _source_interval_requests(
    workspace: _AcquisitionWorkspace,
    source_position: int,
    source_layout: CompleteTaskBasisDocumentLayout,
    complete_positions: torch.Tensor,
) -> Iterator[
    tuple[tuple[int, int], int, int, TaskBasisLayoutSelection]
]:
    """Yield each nonempty request projection under one shared interval law."""

    rows = source_layout.prepared.rows
    route = workspace.source_routes[source_position]
    intervals = route.partition.document_intervals
    request_bounds = torch.searchsorted(
        complete_positions,
        route.row_intervals.reshape(-1),
    ).to(device="cpu").tolist()
    for interval, request_begin, request_limit in zip(
        intervals,
        request_bounds[0::2],
        request_bounds[1::2],
        strict=True,
    ):
        match request_begin == request_limit:
            case True:
                pass
            case False:
                interval_positions = complete_positions[
                    request_begin:request_limit
                ]
                yield (
                    interval,
                    request_begin,
                    request_limit,
                    TaskBasisLayoutSelection(
                        rows=select_basis_row_layout_positions(
                            rows,
                            interval_positions,
                        ),
                        complete_row_storage_positions=(
                            source_layout.prepared.serialized_input_row_positions
                            .index_select(0, interval_positions)
                        ),
                    ),
                )


def _materialize_finite_values(
    workspace: _AcquisitionWorkspace,
    source_position: int,
    source_case: TaskBasisSourceCase,
    source: object,
    plan: FiniteProductSourcePlan,
    source_layout: CompleteTaskBasisDocumentLayout,
    complete_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Acquire finite-product requests through the shared byte partition."""

    release_task_basis_acquisition_workspace_(workspace)
    rows = source_layout.prepared.rows
    values = rows.addresses.new_zeros(
        (complete_positions.shape[0], plan.value_scalar_capacity),
        dtype=torch.float32,
    )
    for interval, request_begin, request_limit, selection in (
        _source_interval_requests(
            workspace,
            source_position,
            source_layout,
            complete_positions,
        )
    ):
        materialize_planned_task_basis_source_values(
            source_case,
            source,
            plan,
            selection,
            interval,
            device,
            output=values[request_begin:request_limit],
        )
    return values


def materialize_task_basis_values(
    microbatch: TaskBasisMicrobatch,
    workspace: _AcquisitionWorkspace,
    complete_row_storage_positions: torch.Tensor,
) -> torch.Tensor:
    """Reuse selected rows and acquire only absent bounded request positions."""

    match microbatch:
        case TaskBasisMicrobatch(
            source_spans,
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
        route.selected_membership,
        positions,
    )
    absent_positions = overlay.absent_complete_row_storage_positions
    absent_values = packet.rows.values.new_zeros(
        (absent_positions.shape[0], packet.rows.values.shape[1])
    )
    source_position_bounds = _source_interval_bounds(route, absent_positions)
    for source_position, (source_span, member_begin, member_limit) in enumerate(
        zip(
            source_spans,
            source_position_bounds[:-1],
            source_position_bounds[1:],
            strict=True,
        )
    ):
        match member_begin == member_limit:
            case True:
                pass
            case False:
                match source_span.source:
                    case TaskBasisSourceDocuments(
                        TaskBasisSource(
                            TaskBasisSourceMember(source_case=source_case),
                            source,
                            source_plan,
                        ),
                        CompleteTaskBasisDocuments(layout=source_layout),
                        _,
                        _,
                    ):
                        pass
                member_complete_positions = (
                    absent_positions[member_begin:member_limit]
                    - source_complete_row_offsets[source_position]
                )
                match source_case, source_plan:
                    case (
                        HaarTaskBasisConfig(),
                        HaarTaskBasisSourcePlan() as haar_plan,
                    ):
                        member_values = _materialize_haar_values(
                            workspace,
                            source_position,
                            source,
                            haar_plan,
                            source_layout,
                            member_complete_positions,
                            device,
                        )
                    case (
                        AudioChirpletConfig()
                        | MotionChirpletConfig()
                        | PulseEchoConfig(),
                        FiniteProductSourcePlan() as finite_plan,
                    ):
                        member_values = _materialize_finite_values(
                            workspace,
                            source_position,
                            source_case,
                            source,
                            finite_plan,
                            source_layout,
                            member_complete_positions,
                            device,
                        )
                    case unsupported:
                        raise TypeError(
                            f"unsupported retained source analysis {unsupported!r}"
                        )
                absent_values[
                    member_begin:member_limit,
                    : member_values.shape[1],
                ] = member_values
    return materialize_basis_complete_row_value_overlay_(
        overlay,
        absent_values,
    )


class TaskBasisMetricAccumulator(NamedTuple):
    """Mutable common and source-owned folds for decoder-span accumulation."""

    coefficient: TaskBasisCoefficientMetricAccumulator
    source_identities: torch.Tensor
    source_evaluation: object


class TaskBasisMetricResult(NamedTuple):
    """Final coefficient summary and source reconstruction for presentation."""

    coefficient: TaskBasisCoefficientMetricSummary
    source_identities: torch.Tensor
    source_evaluation: object


def _allocate_task_basis_metric_accumulator(
    source_span: TaskBasisSourceSpan,
    decoded_geometry: object,
) -> TaskBasisMetricAccumulator:
    """Allocate the one common and one source-owned decoder-span fold."""

    documents = source_span.source
    target = documents.target
    complete_layout = documents.encoder.complete_layout
    source_case = documents.source.member.source_case
    source_plan = documents.source.plan
    match source_case, source_plan:
        case (
            AudioChirpletConfig(),
            FiniteProductSourcePlan(
                source_authority=AudioRateSelection() as selection,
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
            FiniteProductSourcePlan() as fields,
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
    return TaskBasisMetricAccumulator(
        allocate_task_basis_coefficient_metric_accumulator(
            target.scalar_capacity,
            target.coefficient_metric_baseline,
            complete_layout,
        ),
        source_identities,
        source_evaluation,
    )


def _accumulate_task_basis_metric_span_(
    source_span: TaskBasisSourceSpan,
    microbatch: TaskBasisMicrobatch,
    acquisition_workspace: _AcquisitionWorkspace,
    accumulator: TaskBasisMetricAccumulator,
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
    global_complete_row_storage_positions: torch.Tensor,
) -> None:
    """Fold one decoder-owned row span into the common task metric state."""

    target_values = materialize_task_basis_values(
        microbatch,
        acquisition_workspace,
        global_complete_row_storage_positions,
    )[:, : source_span.source.target.scalar_capacity]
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
    match accumulator.source_evaluation:
        case AudioChirpletSynthesisAccumulator() as state:
            accumulate_audio_chirplet_synthesis_span_(
                state,
                cover.reconstruction_values,
                cover.layout,
            )
        case HaarTaskBasisReconstructionAccumulator() as state:
            accumulate_haar_task_basis_reconstruction_span_(
                state,
                reconstruction_values,
                reconstruction_layout,
            )
        case FiniteProductSynthesisState() as state:
            accumulate_finite_product_chirplet_synthesis_span_(
                state,
                cover.reconstruction_values,
                cover.layout,
            )
        case unsupported:
            raise TypeError(
                f"unsupported task-basis source evaluation state {unsupported!r}"
            )


def _finalize_task_basis_metric_accumulator(
    accumulator: TaskBasisMetricAccumulator,
) -> TaskBasisMetricResult:
    """Finalize both folds without rebuilding a coefficient packet."""

    match accumulator.source_evaluation:
        case AudioChirpletSynthesisAccumulator() as state:
            source_evaluation = finalize_audio_chirplet_synthesis_accumulator(
                state
            )
        case HaarTaskBasisReconstructionAccumulator() as state:
            source_evaluation = finalize_haar_task_basis_reconstruction(state)
        case FiniteProductSynthesisState() as state:
            source_evaluation = state.reconstructed
        case unsupported:
            raise TypeError(
                f"unsupported task-basis source evaluation state {unsupported!r}"
            )
    return TaskBasisMetricResult(
        **accumulator._replace(
            coefficient=finalize_task_basis_coefficient_metric_accumulator(
                accumulator.coefficient,
            ),
            source_evaluation=source_evaluation,
        )._asdict()
    )


def _split_contiguous_packed_descriptor_document_groups(
    rows,
    source_spans: tuple[TaskBasisSourceSpan, ...],
) -> tuple:
    """Project contiguous source groups without a row-sized routing relation."""

    document_group_offsets = torch.tensor(
        tuple(span.document_begin for span in source_spans)
        + tuple(span.document_limit for span in source_spans[-1:]),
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


def allocate_task_basis_metric_accumulators(
    microbatch: TaskBasisMicrobatch,
    decoded_geometry: object,
) -> tuple[TaskBasisMetricAccumulator, ...]:
    """Allocate terminal source-owned folds over one packed model relation."""

    decoded_source_geometry = (
        _split_contiguous_packed_descriptor_document_groups(
            decoded_geometry,
            microbatch.sources,
        )
    )
    accumulators = []
    for source_span, source_geometry in zip(
        microbatch.sources,
        decoded_source_geometry,
        strict=True,
    ):
        accumulators.append(
            _allocate_task_basis_metric_accumulator(
                source_span,
                source_geometry,
            )
        )
    return tuple(accumulators)


def accumulate_task_basis_metric_span_(
    microbatch: TaskBasisMicrobatch,
    acquisition_workspace: _AcquisitionWorkspace,
    accumulators: tuple[TaskBasisMetricAccumulator, ...],
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
) -> None:
    """Partition one packed decoder span only at terminal metric ownership."""

    route = microbatch.packed.complete_row_route
    complete_positions = reconstruction_layout.complete_row_storage_positions
    source_position_bounds = _source_interval_bounds(route, complete_positions)
    for source_position, (
        source_span,
        accumulator,
        span_begin,
        span_limit,
    ) in enumerate(
        zip(
            microbatch.sources,
            accumulators,
            source_position_bounds[:-1],
            source_position_bounds[1:],
            strict=True,
        )
    ):
        match span_begin == span_limit:
            case True:
                pass
            case False:
                global_complete_positions = complete_positions[
                    span_begin:span_limit
                ]
                local_complete_positions = (
                    global_complete_positions
                    - route.source_complete_row_offsets[source_position]
                )
                local_layout = select_basis_layout_positions(
                    source_span.source.encoder.complete_layout,
                    local_complete_positions,
                )
                _accumulate_task_basis_metric_span_(
                    source_span,
                    microbatch,
                    acquisition_workspace,
                    accumulator,
                    reconstruction_values[
                        span_begin:span_limit,
                        : source_span.source.target.scalar_capacity,
                    ],
                    local_layout,
                    global_complete_positions,
                )


def finalize_task_basis_metric_accumulators(
    accumulators: tuple[TaskBasisMetricAccumulator, ...],
) -> tuple[TaskBasisMetricResult, ...]:
    """Finalize each terminal source fold after the one packed model call."""

    return tuple(
        _finalize_task_basis_metric_accumulator(accumulator)
        for accumulator in accumulators
    )


def task_basis_metric_relation(
    source_case_identity: str,
    result: TaskBasisMetricResult,
) -> TaskMetricRelation:
    """Assemble the one source-neutral task-coefficient MSE/KL relation."""

    return task_basis_coordinate_metric_relation(
        result.coefficient,
        result.source_identities,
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
    source_span: TaskBasisSourceSpan,
    result: TaskBasisMetricResult,
) -> TaskBasisInterpretation:
    documents = source_span.source
    source_case = documents.source.member.source_case
    source_plan = documents.source.plan
    match source_case, result.source_evaluation:
        case AudioChirpletConfig(), PackedAudioChirpletSynthesis() as source:
            match (
                source_plan,
                documents.target.terminal_source_form,
            ):
                case FiniteProductSourcePlan(
                    source_authority=(
                        AudioRateSelection() as selection
                    ),
                ), PackedSampledFields() as target:
                    pass
                case unsupported:
                    raise TypeError(
                        "audio interpretation has no retained target "
                        f"{unsupported!r}"
                    )
            return interpret_audio_chirplet_output(
                selection.donor_source.schedule.sample_ids.to(
                    device=source.samples.values.device,
                ),
                selection.media.sample_rate,
                target,
                source,
            )
        case HaarTaskBasisConfig(), PackedSampledFields() as reconstruction:
            match documents.target.terminal_source_form:
                case PackedSampledFields() as target:
                    return interpret_haar_task_basis_output(
                        result.source_identities,
                        target,
                        reconstruction,
                        source_plan.rgb_presentation,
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
            match (
                source_plan,
                documents.target.terminal_source_form,
            ):
                case (
                    FiniteProductSourcePlan() as plan,
                    PackedSampledFields() as target,
                ):
                    pass
                case unsupported:
                    raise TypeError(
                        "motion interpretation has no retained target "
                        f"{unsupported!r}"
                    )
            return packed_field_source_form_interpretation(
                plan.source_identities,
                target,
                source,
                functional=MOTION_FIELD_SOURCE_FORM_FUNCTIONAL,
                additional_compatibility=True,
            )
        case (
            PulseEchoConfig(),
            PackedSampledFields() as source,
        ):
            match (
                source_plan,
                documents.target.terminal_source_form,
            ):
                case (
                    FiniteProductSourcePlan() as plan,
                    PackedSampledFields() as target,
                ):
                    pass
                case unsupported:
                    raise TypeError(
                        "pulse-echo interpretation has no retained target "
                        f"{unsupported!r}"
                    )
            return packed_field_source_form_interpretation(
                plan.source_identities,
                target,
                source,
                functional=PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL,
                additional_compatibility=True,
            )
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def publish_task_basis_evaluation_artifacts(
    source_case: TaskBasisSourceCase,
    source_case_identity: str,
    device: torch.device,
    interpretation: TaskBasisInterpretation,
    relation: TaskMetricRelation,
    selection: Selection,
    selection_replay_seed: int,
    representative_source_identities: tuple[int, ...],
    configuration: Mapping[str, object],
):
    operands = (
        device,
        interpretation,
        relation,
        selection,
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
    "CoverPlan",
    "RoutedLayout",
    "RowCover",
    "TaskBasisMetricAccumulator",
    "TaskBasisMetricResult",
    "AutoembeddingMicrobatch",
    "accumulate_task_basis_metric_span_",
    "allocate_task_basis_metric_accumulators",
    "acquisition_partitions",
    "complete_source_layouts",
    "complete_task_basis_source_layout",
    "finalize_task_basis_metric_accumulators",
    "interpret_task_basis_output",
    "open_task_basis_source",
    "materialize_planned_task_basis_source_values",
    "task_basis_source_complete_value_covers",
    "materialize_task_basis_values",
    "pack_task_basis_sources",
    "plan_covers",
    "plan_task_basis_source",
    "prepare_task_basis_sources",
    "prepare_task_basis_autoembedding_microbatch",
    "prepare_task_basis_autoencoding_microbatch",
    "publish_task_basis_evaluation_artifacts",
    "release_task_basis_acquisition_workspace_",
    "task_basis_acquisition_workspace",
    "task_basis_evaluation_context",
    "task_basis_metric_relation",
    "row_covers",
    "task_basis_source_coefficient_row_boundary",
]
