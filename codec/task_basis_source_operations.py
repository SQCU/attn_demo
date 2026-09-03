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
    materialize_audio_source_rows,
    open_audio_chirplet_source,
    plan_audio_chirplet_source,
)
from src.data.audio_chirplet_rate_authority import (
    AudioChirpletRateAuthorityPopulation,
    AudioChirpletRateAuthoritySelection,
    audio_chirplet_prior,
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
    CompactFiniteProductChirpletStructure,
    Selection,
    EdgeDomain,
    CurrentEpsilonPDF,
    LogLinearPDF,
    AudioChirpletSynthesisAccumulator,
    FiniteProductChirpletSynthesisAccumulator,
    FiniteProductSourceDocumentPlan,
    FiniteProductTaskBasisDocumentPlan,
    PackedCompactFiniteProductTaskBasisLayout,
    PackedHaarTransform,
    TextHaarTransform,
    accumulate_haar_raster_synthesis_span_,
    allocate_haar_raster_synthesis_accumulator,
    compile_finite_product_task_basis_source_blocks,
    compile_finite_product_edge_domain,
    compile_finite_product_task_basis_value_request,
    compile_compact_haar_task_basis_layout,
    compile_haar_edge_domain,
    coefficient_row_pdf_race_prefix,
    compile_explicit_haar_task_basis_layout,
    complete_haar_document_support,
    finite_product_rows,
    log_linear_row_pdf,
    PackedCompactHaarTaskBasisLayout,
    select_compact_haar_task_basis_layout,
    select_compact_finite_product_task_basis_layout,
    unrank_haar_rows,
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
    FrozenEpsilonPDF,
    PriorPDF,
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
    allocate_basis_autoembedding_packet,
    pack_basis_encoder_packets,
    prepare_basis_complete_row_value_overlay,
    select_basis_layout_positions,
    select_basis_row_layout_positions,
    slice_basis_layout_selection_document_span,
    select_rows,
    serialized_row_positions,
    task_basis_encoder_packet,
    task_basis_autoembedding_packet,
    task_basis_coordinate_metric_relation,
    task_basis_microbatch_source_groups,
    uniform_row_pdf,
    UniformPDF,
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
    EpsilonZTCInferenceInput,
    encode_epsilon_ztc_geometry,
    epsilon_ztc_execution_workspace,
    execute_epsilon_ztc_field,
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
    selection: Selection,
    selection_replay_seed: int,
    pdf_runtime: object,
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
    *,
    maximum_rows_per_cover: int,
) -> PreparedTaskBasisMicrobatch:
    """Lower one heterogeneous ragged physical microbatch in one data call."""

    planned_groups = []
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
        planned_groups.append((member, sources[member.name], planned))

    realized_groups = tuple(
        zip(
            (member for member, _, _ in planned_groups),
            realize_task_basis_sources(
                tuple(member for member, _, _ in planned_groups),
                tuple(source for _, source, _ in planned_groups),
                tuple(planned for _, _, planned in planned_groups),
                selection,
                selection_replay_seed,
                pdf_runtime,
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


class _AutoembeddingGroup(NamedTuple):
    """One full source-group selection awaiting bounded value acquisition."""

    member: TaskBasisSourceMember
    planned: object
    selection: TaskBasisLayoutSelection
    preconditioning: PackedCoefficientPreconditioning


class _SourcePlan(NamedTuple):
    """One source group and its sole coefficient plan."""

    member: TaskBasisSourceMember
    source: object
    planned: object


class _EdgeInputSource(NamedTuple):
    """One source group's target-free edge domain and real input rows."""

    domain: EdgeDomain
    layout: TaskBasisLayoutSelection
    values: torch.Tensor
    preconditioning: PackedCoefficientPreconditioning


def prepare_task_basis_autoembedding_microbatch(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
    selections: tuple[TaskBasisMicrobatchSelection, ...],
    selection: Selection,
    selection_replay_seed: int,
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
    pdf_runtime: object,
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
    planned_groups = []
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
            layout_template_cache=layout_template_cache,
        )
        planned_groups.append(_SourcePlan(
            member,
            sources[member.name],
            planned,
        ))
        member_names.append(member.name)
        member_document_offsets.append(
            member_document_offsets[-1] + len(group.source_identities)
        )

    layout_selections = tuple(
        selected
        for _, selected in _select_sources(
            tuple(planned_groups),
            selection,
            selection_replay_seed,
            pdf_runtime,
            device,
            maximum_rows_per_cover,
        )
    )

    prepared_groups = []
    for group, layout_selection in zip(
        planned_groups, layout_selections, strict=True
    ):
        member = group.member
        preconditioning = bind_configured_coefficient_preconditioning(
            member.coefficient_preconditioning,
            _task_basis_source_coefficient_row_boundary(
                member.source_case,
                group.planned,
                layout_selection.rows,
            ),
            device,
        )
        prepared_groups.append(
            _AutoembeddingGroup(
                member,
                group.planned,
                layout_selection,
                preconditioning,
            )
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
    source_groups = tuple(
        PreparedTaskBasisSourceGroup(
            member_name=member_name,
            analyzed=prepared.analyzed,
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
    materialization = TaskBasisValueMaterializationAuthority(
        sources=tuple(group.analyzed for group in source_groups),
        packed=packed,
    )
    return PreparedTaskBasisEvaluationMicrobatch(
        microbatch=PreparedTaskBasisMicrobatch(
            materialization=materialization,
            member_names=member_names,
            member_document_offsets=member_document_offsets,
        ),
        source_groups=source_groups,
    )


def _haar_layout(
    source_shapes: torch.Tensor,
    level_counts: int | torch.Tensor,
    runtime_scalar_counts: int | torch.Tensor,
    descriptor_width: int,
    device: torch.device,
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
) -> PackedCompactHaarTaskBasisLayout:
    """Compile the sole compact Haar authority."""

    return compile_compact_haar_task_basis_layout(
        source_shapes,
        level_counts,
        runtime_scalar_counts,
        device,
        layout_template_cache,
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
                coefficient_layout=_haar_layout(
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
                descriptor_width=descriptor_width,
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
                coefficient_layout=_haar_layout(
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
                descriptor_width=descriptor_width,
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
                coefficient_layout=_haar_layout(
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
                descriptor_width=descriptor_width,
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


def _task_basis_source_layout_authority(
    source_case: TaskBasisSourceCase,
    planned: object,
) -> (
    PackedCompactHaarTaskBasisLayout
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


def _explicit_layout(
    source_case: TaskBasisSourceCase,
    planned: object,
) -> CompleteTaskBasisDocumentLayout:
    """Expand the compact authority once for decoder targets and metrics."""

    match source_case, planned:
        case (
            HaarTaskBasisConfig(),
            HaarTaskBasisSourcePlan(
                coefficient_layout=PackedCompactHaarTaskBasisLayout() as compact,
                descriptor_width=descriptor_width,
            ),
        ):
            return compile_explicit_haar_task_basis_layout(
                complete_haar_document_support(
                    compact.source_shapes,
                    compact.level_counts,
                    compact.source_shapes.device,
                ),
                compact.runtime_scalar_counts,
                descriptor_width,
                compact.source_shapes.device,
            )
        case (
            AudioChirpletConfig()
            | MotionChirpletConfig()
            | PulseEchoConfig(),
            FiniteProductSourceDocumentPlan(
                field_geometry=field_geometry,
                task_basis=FiniteProductTaskBasisDocumentPlan(
                    analysis_plan=CompactFiniteProductChirpletStructure() as compact,
                    coefficient_layout=(
                        PackedCompactFiniteProductTaskBasisLayout() as layout
                    ),
                ),
            ),
        ):
            return explicit_finite_product_layout(
                field_geometry,
                compact,
                layout,
            )
        case unsupported:
            raise TypeError(
                f"explicit layout requires one compact source plan, got {unsupported!r}"
            )


def _descriptor_width(planned: object) -> int:
    match planned:
        case HaarTaskBasisSourcePlan(descriptor_width=width):
            return width
        case FiniteProductSourceDocumentPlan(
            task_basis=FiniteProductTaskBasisDocumentPlan(
                coefficient_layout=(
                    PackedCompactFiniteProductTaskBasisLayout(geometry=geometry)
                )
            )
        ):
            return geometry.descriptor_width
        case unsupported:
            raise TypeError(f"unsupported source plan {unsupported!r}")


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


def _edge_input_layout(
    planned: object,
    layout: PackedCompactHaarTaskBasisLayout
    | PackedCompactFiniteProductTaskBasisLayout,
    domain: EdgeDomain,
) -> TaskBasisLayoutSelection:
    """Unrank the coefficient rows visible to the packed edge queries."""

    document_offsets = layout.document_row_offsets
    storage_positions = (
        domain.topology.index.coefficient_row_positions
    )
    document_ids = torch.searchsorted(
        document_offsets[1:],
        storage_positions,
        right=True,
    )
    local_positions = storage_positions - document_offsets.index_select(
        0, document_ids
    )
    match layout, planned:
        case PackedCompactHaarTaskBasisLayout(), HaarTaskBasisSourcePlan():
            selected = unrank_haar_rows(
                layout,
                document_ids,
                local_positions,
            )
        case (
            PackedCompactFiniteProductTaskBasisLayout(),
            FiniteProductSourceDocumentPlan(
                task_basis=FiniteProductTaskBasisDocumentPlan(
                    analysis_plan=CompactFiniteProductChirpletStructure() as compact
                )
            ),
        ):
            selected = finite_product_rows(
                compact,
                layout,
                storage_positions,
            )
        case unsupported:
            raise TypeError(f"unsupported edge input layout {unsupported!r}")
    return selected._replace(
        rows=selected.rows._replace(
            refinement_node_positions=(
                domain.topology.index.coefficient_node_positions
            ),
        ),
    )


def _edge_input_geometry(
    inputs: tuple[_EdgeInputSource, ...],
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


def _task_basis_source_edge_domain(
    source_case: TaskBasisSourceCase,
    planned: object,
    descriptor_width: int,
) -> EdgeDomain:
    """Compile the source-selected graph only for learned PDF realization."""

    layout = _task_basis_source_layout_authority(source_case, planned)
    match source_case, planned, layout:
        case (
            HaarTaskBasisConfig(),
            HaarTaskBasisSourcePlan(
                coefficient_layout=PackedCompactHaarTaskBasisLayout() as compact
            ),
            PackedCompactHaarTaskBasisLayout(),
        ):
            return compile_haar_edge_domain(compact, descriptor_width)
        case (
            AudioChirpletConfig()
            | MotionChirpletConfig()
            | PulseEchoConfig(),
            FiniteProductSourceDocumentPlan() as plan,
            PackedCompactFiniteProductTaskBasisLayout(),
        ):
            match (
                plan.task_basis.analysis_plan,
                plan.task_basis.coefficient_layout,
            ):
                case (
                    CompactFiniteProductChirpletStructure() as compact,
                    PackedCompactFiniteProductTaskBasisLayout() as layout,
                ):
                    return compile_finite_product_edge_domain(compact, layout)
                case unsupported:
                    raise TypeError(
                        "finite-product epsilon-ZTC requires compact source "
                        f"authority, got {unsupported!r}"
                    )
        case unsupported:
            raise TypeError(
                "epsilon-ZTC requires one compact source plan, got "
                f"{unsupported!r}"
            )


def _prepare_edge_inputs(
    groups: tuple[_SourcePlan, ...],
    preconditionings: tuple[CoefficientPopulationPreconditioning, ...],
    descriptor_width: int,
    device: torch.device,
) -> tuple[_EdgeInputSource, ...]:
    """Acquire the real causal coefficient inputs without target folding."""

    prepared = []
    for group, configured_preconditioning in zip(
        groups, preconditionings, strict=True
    ):
        layout = _task_basis_source_layout_authority(
            group.member.source_case,
            group.planned,
        )
        domain = _task_basis_source_edge_domain(
            group.member.source_case,
            group.planned,
            descriptor_width,
        )
        match layout:
            case (
                PackedCompactHaarTaskBasisLayout()
                | PackedCompactFiniteProductTaskBasisLayout()
            ) as compact:
                input_layout = _edge_input_layout(
                    group.planned,
                    compact,
                    domain,
                )
            case unsupported:
                raise TypeError(f"unsupported edge input {unsupported!r}")
        document_count = input_layout.rows.document_offsets.shape[0] - 1
        values = materialize_planned_task_basis_source_values(
            group.member.source_case,
            group.source,
            group.planned,
            input_layout,
            (0, document_count),
            device,
        )
        preconditioning = bind_configured_coefficient_preconditioning(
            configured_preconditioning,
            _task_basis_source_coefficient_row_boundary(
                group.member.source_case,
                group.planned,
                input_layout.rows,
            ),
            device,
        )
        prepared.append(_EdgeInputSource(
            domain,
            input_layout,
            values,
            preconditioning,
        ))
    return tuple(prepared)


def _epsilon_ztc_pdfs(
    estimator_model: TaskBasisSpectralTokenizer,
    inputs: tuple[_EdgeInputSource, ...],
    configured_budget: int | UniformIntegerCoefficientRowBudgetDistribution,
) -> tuple[torch.Tensor, ...]:
    """Evaluate one packed edge field and lower it to source PDFs."""

    allocation = allocate_basis_autoembedding_packet(
        tuple(prepared.layout.rows for prepared in inputs),
        tuple(prepared.preconditioning for prepared in inputs),
        value_scalar_capacity=max(
            prepared.values.shape[1] for prepared in inputs
        ),
        value_dtype=inputs[0].values.dtype,
    )
    for position, prepared in enumerate(inputs):
        destination = slice(
            allocation.group_row_offsets[position],
            allocation.group_row_offsets[position + 1],
        )
        allocation.packet.values[
            destination,
            :prepared.values.shape[1],
        ].copy_(prepared.values)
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
    inference = EpsilonZTCInferenceInput(
        sequence=pack_epsilon_ztc_inference_relations(tuple(relations)),
        geometry_token_ids=geometry_tokens.token_ids,
        coefficient_rows=allocation.packet,
    )
    with torch.no_grad():
        execution = execute_epsilon_ztc_field(
            estimator_model,
            inference,
            epsilon_ztc_execution_workspace(estimator_model, inference),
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
    pdf_spec: object,
) -> tuple[Selection, TaskBasisLayoutSelection]:
    """Realize one PDF and budget, then lower its sole compact race."""

    layout = _task_basis_source_layout_authority(source_case, planned)
    source_identities = _task_basis_source_identities(source_case, planned)
    budgets = document_coefficient_row_budgets(
        source_identities,
        selection.budget,
        replay_seed=replay_seed,
        device=layout.blocks.row_counts.device,
    )
    match pdf_spec, layout, source_case, source, planned:
        case torch.Tensor() as pdf, _, _, _, _:
            pass
        case UniformPDF(), _, _, _, _:
            pdf = uniform_row_pdf(layout.blocks)
        case LogLinearPDF(), _, _, _, _:
            pdf = log_linear_row_pdf(
                layout.blocks,
                source_identities,
                replay_seed=replay_seed,
            )
        case (
            PriorPDF(),
            PackedCompactFiniteProductTaskBasisLayout(),
            AudioChirpletConfig() as chirplet,
            AudioChirpletRateAuthorityPopulation() as population,
            FiniteProductSourceDocumentPlan() as audio,
        ):
            pdf = audio_chirplet_prior(
                population,
                audio,
                chirplet,
                device=device,
                maximum_rows_per_cover=maximum_rows_per_cover,
            )
        case unsupported:
            raise TypeError(f"unsupported compact selection {unsupported!r}")
    realized = Selection(pdf, budgets)
    prefix = coefficient_row_pdf_race_prefix(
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
            PackedCompactFiniteProductTaskBasisLayout(),
            FiniteProductSourceDocumentPlan(
                task_basis=FiniteProductTaskBasisDocumentPlan(
                    analysis_plan=CompactFiniteProductChirpletStructure() as compact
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
    groups: tuple[_SourcePlan, ...],
    policy: Selection,
    replay_seed: int,
    pdf_runtime: object,
    device: torch.device,
    maximum_rows_per_cover: int,
) -> tuple[tuple[Selection, TaskBasisLayoutSelection], ...]:
    """Resolve one PDF policy and apply the shared compact selector."""

    match policy.pdf:
        case CurrentEpsilonPDF() | FrozenEpsilonPDF():
            model, preconditionings = _resolved_epsilon_ztc_authority(
                pdf_runtime,
                tuple(group.member for group in groups),
            )
            inputs = _prepare_edge_inputs(
                groups,
                preconditionings,
                _descriptor_width(groups[0].planned),
                device,
            )
            pdfs = _epsilon_ztc_pdfs(model, inputs, policy.budget)
        case UniformPDF() | LogLinearPDF() | PriorPDF():
            pdfs = (policy.pdf,) * len(groups)
        case unsupported:
            raise TypeError(f"unsupported PDF policy {unsupported!r}")
    return tuple(
        _select_source(
            group.member.source_case,
            group.source,
            group.planned,
            policy,
            replay_seed,
            device,
            maximum_rows_per_cover,
            pdf,
        )
        for group, pdf in zip(groups, pdfs, strict=True)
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
            return materialize_audio_source_rows(
                plan,
                complete_row_storage_positions,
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
                                complete_row_storage_positions=(
                                    complete_layout.prepared
                                    .serialized_input_row_positions
                                    .index_select(0, positions)
                                ),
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


def analyze_task_basis_source(
    source_case: TaskBasisSourceCase,
    source: object,
    planned: object,
) -> AnalyzedTaskBasisSource:
    """Bind selection-invariant value-free layout without acquiring values."""

    complete_layout = _explicit_layout(source_case, planned)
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


def _realized_task_basis_source(
    measured: _MeasuredTaskBasisSource,
    selection: Selection[torch.Tensor, torch.Tensor],
    selected_layout: SelectedTaskBasisDocumentLayout,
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
        selection=selection,
        selected_layout=selected_layout,
        selected_values=measured.retained_values.index_select(
            0,
            retained_indices,
        ),
        terminal_source_form=measured.terminal_source_form,
    )


def realize_task_basis_sources(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: tuple[object, ...],
    plans: tuple[object, ...],
    policy: Selection,
    selection_replay_seed: int,
    pdf_runtime: object,
    device: torch.device,
    *,
    maximum_rows_per_cover: int,
    retain_terminal_source_form: bool,
) -> tuple[RealizedTaskBasisSource, ...]:
    """Select every layout before the sole target and metric value fold."""

    groups = tuple(
        _SourcePlan(*values)
        for values in zip(source_members, sources, plans, strict=True)
    )
    selections = _select_sources(
        groups,
        policy,
        selection_replay_seed,
        pdf_runtime,
        device,
        maximum_rows_per_cover,
    )
    realized = []
    for group, (selection, compact_selection) in zip(
        groups, selections, strict=True
    ):
        member, source, planned = group
        analyzed = analyze_task_basis_source(
            member.source_case,
            source,
            planned,
        )
        selected_layout = select_rows(
            analyzed.complete_layout,
            serialized_row_positions(
                analyzed.complete_layout.prepared,
                compact_selection.complete_row_storage_positions,
            ),
        )
        measured = _fold_task_basis_source_complete_values(
            analyzed,
            selected_layout.complete_row_storage_positions,
            device,
            maximum_rows_per_cover,
            retain_terminal_source_form,
        )
        realized.append(_realized_task_basis_source(
            measured,
            selection,
            selected_layout,
        ))
    return tuple(realized)


def prepare_realized_task_basis_source_autoencoding(
    realized: RealizedTaskBasisSource,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    """Build the packet from the already-realized sole selected cache."""

    match realized:
        case RealizedTaskBasisSource(
            AnalyzedTaskBasisSource(
                TaskBasisSourceValueAuthority(),
                _,
                coefficient_row_boundary,
            ) as analyzed,
            complete,
            Selection(_, coefficient_row_budgets),
            selected_layout,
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
        analyzed=analyzed,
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
            analyzed_sources,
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
    for source_position, analyzed in enumerate(analyzed_sources):
        member_positions = torch.nonzero(
            source_positions.eq(source_position)
        ).flatten()
        match member_positions.shape[0]:
            case 0:
                pass
            case _:
                match analyzed:
                    case AnalyzedTaskBasisSource(
                        TaskBasisSourceValueAuthority(
                            source_case,
                            source,
                            source_plan,
                        ),
                        source_layout,
                        _,
                    ):
                        pass
                member_complete_positions = (
                    absent_positions.index_select(0, member_positions)
                    - source_complete_row_offsets[source_position]
                )
                source_rows = source_layout.prepared.rows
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
                            source_layout.prepared
                            .serialized_input_row_positions
                            .index_select(0, member_complete_positions)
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
    match source_group.analyzed.source_authority:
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
    match source_group.analyzed.source_authority:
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
    source_authority = source_group.analyzed.source_authority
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
                            source_group.analyzed.source_authority.source_plan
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
    "realize_task_basis_sources",
    "task_basis_evaluation_context",
]
