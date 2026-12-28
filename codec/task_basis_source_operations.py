"""Named operations over the configured pure-data task-basis source case."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import accumulate
import math
from typing import NamedTuple

import torch

from codec.document_presentation import (
    SourceFormArtifactArrival,
    SourceFormAudioPresentation,
    SourceFormImagePresentation,
    SourceFormVideoPresentation,
    publish_source_form_evaluation_artifacts,
)
from codec.field_temporal_metric_relation import (
    SampledFieldSourceFormFunctional,
    TaskBasisInterpretation,
    packed_field_source_form_interpretation,
    selected_representative_packed_field_pairs,
)
from codec.image_source_form_metrics import image_source_form_interpretation
from codec.task_basis_formats import IMAGE_DIFFERENCE_COLOR, TEMPORAL_DIFFERENCE_COLOR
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
from src.data.audio_chirplet_types import AudioChirpletConfig
from src.data.dataset_service import DecodedTensorCache
from src.data.header import (
    AudioChirpletSynthesisAccumulator,
    BasisAutoembeddingTensorPacket,
    BytePartition,
    CoefficientPopulationPreconditioning,
    CompactFiniteProductLayout,
    CompleteTaskBasisDocumentLayout,
    CompleteTaskBasisDocuments,
    CurrentEpsilonPDF,
    EdgeDomain,
    FiniteProductPlan,
    FiniteProductSourcePlan,
    FiniteProductStructure,
    FiniteProductSynthesisState,
    FrozenEpsilonPDF,
    HaarRasterSynthesisAccumulator,
    HaarSynthesisGeometry,
    HaarTaskBasisConfig,
    HaarTaskBasisSourcePlan,
    HaarTaskBasisValueRequest,
    LogLinearPDF,
    PackedAudioChirpletSynthesis,
    PackedBasisCompleteRowRoute,
    PackedBasisLayout,
    PackedBasisRowLayout,
    PackedCoefficientPreconditioning,
    PackedCompactHaarTaskBasisLayout,
    PackedHaarTransform,
    PackedSampledFields,
    PackedScalarLaneToRGBPresentation,
    PriorPDF,
    RowRoute,
    Selection,
    TaskBasisCoefficientMetricAccumulator,
    TaskBasisCoefficientMetricBaseline,
    TaskBasisCoefficientMetricSummary,
    TaskBasisDocumentLayoutTemplateCache,
    TaskBasisLayoutSelection,
    TaskBasisMicrobatch,
    TaskBasisMicrobatchSelection,
    TaskBasisSource,
    TaskBasisSourceDocuments,
    TaskBasisSourceSpan,
    TaskBasisTarget,
    TaskMetricRelation,
    TextHaarTransform,
    UniformBudget,
    UniformPDF,
    accumulate_audio_chirplet_synthesis_span_,
    accumulate_finite_product_chirplet_synthesis_span_,
    accumulate_haar_raster_synthesis_span_,
    accumulate_task_basis_coefficient_metric_baseline_,
    accumulate_task_basis_coefficient_metric_cover_,
    allocate_audio_chirplet_synthesis_accumulator,
    allocate_basis_autoembedding_packet,
    allocate_finite_product_chirplet_synthesis_accumulator,
    allocate_haar_raster_synthesis_accumulator,
    allocate_task_basis_coefficient_metric_accumulator,
    allocate_task_basis_coefficient_metric_baseline,
    basis_coefficient_metric_cover,
    bind_configured_coefficient_preconditioning,
    byte_partitions,
    coefficient_population_sigmas,
    coefficient_support,
    compile_compact_haar_task_basis_layout,
    compile_finite_product_task_basis_source_blocks,
    compile_finite_product_task_basis_value_request,
    complete_task_basis_documents_from_row_energy,
    document_coefficient_row_budgets,
    edge_measure,
    epsilon_row_pdf,
    explicit_edge_domain,
    finalize_audio_chirplet_synthesis_accumulator,
    finalize_haar_raster_synthesis_accumulator,
    finalize_task_basis_coefficient_metric_accumulator,
    finite_product_chirplet_coefficient_row_boundary,
    grouped_sum,
    haar_coefficient_row_boundary,
    haar_synthesis_geometry,
    identity_scalar_lane_to_rgb_presentation,
    live_row_energy,
    log_linear_row_pdf,
    lower_task_basis_source_rows,
    materialize_basis_complete_row_value_overlay_,
    materialize_requested_finite_product_task_basis_values,
    materialize_requested_text_haar_values,
    materialize_selected_task_basis_documents,
    pack_basis_encoder_packets,
    pack_epsilon_ztc_inference_relations,
    pack_support_geometry,
    packed_sampled_field_geometry,
    prepare_basis_complete_row_value_overlay,
    prepare_epsilon_ztc_inference_relation,
    project_finite_product_target_rows,
    race_prefix,
    row_routes,
    sampled_field_domains_equal,
    select_basis_layout_positions,
    select_basis_row_layout_positions,
    select_compact_finite_product_task_basis_layout,
    select_compact_haar_task_basis_layout,
    select_nodes,
    select_packed_haar_transform_values,
    task_basis_coefficient_layout,
    task_basis_coordinate_metric_relation,
    task_basis_encoder_packet,
    task_basis_microbatch_source_groups,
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
from src.data.raster_catalog_source import (
    RasterCatalogSchedule,
    RasterCatalogSource,
    acquire_raster_catalog_haar_transform,
    compile_raster_catalog_schedule,
    open_raster_catalog_source,
    raster_catalog_source_configuration_from_mapping,
    select_raster_catalog_schedule_interval,
)
from src.data.sources.dragon import (
    DragonHaarSourcePlan,
    DragonSource,
    acquire_dragon_haar_transform,
    dragon_source_configuration_from_mapping,
    open_source as open_dragon_source,
    plan_dragon_haar_source,
)
from src.data.task_basis_source_case import (
    TaskBasisSourceCase,
    TaskBasisSourceMember,
    task_basis_source_member_by_name,
)
from src.data.tinystories_source import (
    TinyStoriesHaarSourcePlan,
    TinyStoriesSource,
    acquire_tinystories_haar_transform,
    open_tinystories_source,
    plan_tinystories_haar_source,
    prepare_tinystories_haar_acquisition,
    tinystories_source_configuration_from_mapping,
)
from src.dnn.modules.task_basis_modules import TaskBasisSpectralTokenizer
from src.dnn.modules.task_basis_operations import (
    EpsilonZTCInferenceInput,
    EpsilonZTCInferencePlan,
    encode_epsilon_ztc_geometry,
    epsilon_ztc_candidate_span,
    epsilon_ztc_execution_workspace,
    execute_epsilon_ztc_field,
)


AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL = SampledFieldSourceFormFunctional(
    "source_assigned_canonical_dual_audio_chirplet_synthesis_v2",
    "error_after_source_assigned_chirplet_canonical_dual_mse_v2",
)
AUDIO_CHIRPLET_PRESENTATION_FUNCTIONAL = "sampled_waveform_amplitude_after_source_assigned_chirplet_canonical_dual"
HAAR_SOURCE_FORM_FUNCTIONAL = SampledFieldSourceFormFunctional(
    "source_authored_sampled_field_target_and_orthonormal_haar_2d_inverse_synthesis_reconstruction",
    "error_after_orthonormal_haar_2d_inverse_synthesis_against_source_authored_sampled_field_mse",
)
HAAR_PRESENTATION_FUNCTIONAL = "source_authored_sampled_field_target_and_inverse_haar_reconstruction"
MOTION_FIELD_SOURCE_FORM_FUNCTIONAL = SampledFieldSourceFormFunctional(
    "finite_product_motion_chirplet_exact_dual_chromatic_field",
    "error_after_finite_product_motion_chirplet_exact_dual_chromatic_field_mse",
)
MOTION_FIELD_PRESENTATION_FUNCTIONAL = "chromatic_motion_field"
PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL = SampledFieldSourceFormFunctional(
    "finite_product_pulse_echo_chirplet_exact_dual_receiver_field",
    "error_after_finite_product_pulse_echo_chirplet_exact_dual_receiver_field_mse",
)
PULSE_ECHO_PROJECTED_PRESENTATION_FUNCTIONAL = "slow_time_range_beam_maximum_projection_phase_false_color"


class HaarTaskBasisReconstructionAccumulator(NamedTuple):
    """Mergeable decoder reconstruction in the terminal raster space."""

    reconstruction: HaarRasterSynthesisAccumulator | None


class CoverPlan(NamedTuple):
    """Compact source plans and byte partitions for one physical cover."""

    sources: tuple[TaskBasisSource, ...]
    partitions: tuple[BytePartition, ...]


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


class _EdgeSource(NamedTuple):
    """Complete source metadata and scalar support energy, without value lanes."""

    domain: EdgeDomain
    layout: TaskBasisLayoutSelection
    row_energy: torch.Tensor
    preconditioning: PackedCoefficientPreconditioning


class _HaarTerminalSourceFormAccumulator(NamedTuple):
    """One packed target populated during the existing bounded acquisition."""

    source_form: PackedSampledFields
    document_value_offsets: tuple[int, ...]
    synthesis: HaarRasterSynthesisAccumulator | None


class RowCover(NamedTuple):
    """One bounded document interval and its complete serialized row span."""

    documents: tuple[int, int]
    rows: tuple[int, int]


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


class _AcquisitionWorkspace:
    """Immutable interval facts and the one active bounded Haar transform."""

    __slots__ = ("source_routes", "source_position", "interval", "transform")

    def __init__(self, source_routes: tuple[RowRoute, ...]) -> None:
        self.source_routes = source_routes
        self.source_position: int | None = None
        self.interval: tuple[int, int] | None = None
        self.transform: PackedHaarTransform | TextHaarTransform | None = None


def _source_form_spec(source_case: TaskBasisSourceCase) -> tuple[SampledFieldSourceFormFunctional, str]:
    match source_case:
        case AudioChirpletConfig():
            return AUDIO_CHIRPLET_SOURCE_FORM_FUNCTIONAL, AUDIO_CHIRPLET_PRESENTATION_FUNCTIONAL
        case HaarTaskBasisConfig():
            return HAAR_SOURCE_FORM_FUNCTIONAL, HAAR_PRESENTATION_FUNCTIONAL
        case MotionChirpletConfig():
            return MOTION_FIELD_SOURCE_FORM_FUNCTIONAL, MOTION_FIELD_PRESENTATION_FUNCTIONAL
        case PulseEchoConfig():
            return PULSE_ECHO_FIELD_SOURCE_FORM_FUNCTIONAL, PULSE_ECHO_PROJECTED_PRESENTATION_FUNCTIONAL
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def _source_field(plan: HaarTaskBasisSourcePlan | FiniteProductSourcePlan, attr: str):
    match plan:
        case HaarTaskBasisSourcePlan() | FiniteProductSourcePlan():
            return getattr(plan, attr)
        case unsupported:
            raise TypeError(f"unsupported planned task-basis source {unsupported!r}")


def _coefficient_layout(planned: object) -> PackedCompactHaarTaskBasisLayout | CompactFiniteProductLayout:
    match planned:
        case HaarTaskBasisSourcePlan(coefficient_layout=layout):
            return layout
        case FiniteProductSourcePlan(task_basis=FiniteProductPlan(coefficient_layout=layout)):
            return layout
        case unsupported:
            raise TypeError(f"unsupported planned task-basis source {unsupported!r}")


def _source_byte_counts(plan: object) -> torch.Tensor:
    return _source_field(plan, "acquisition_byte_counts")


def _value_scalar_capacity(planned: object) -> int:
    return _source_field(planned, "value_scalar_capacity")


def _source_identities(planned: object) -> torch.Tensor:
    return _source_field(planned, "source_identities")


def allocate_haar_task_basis_reconstruction_accumulator(
    source_geometry,
    decoded_geometry,
) -> HaarTaskBasisReconstructionAccumulator:
    """Allocate decoder synthesis after one literal domain comparison."""

    target = haar_synthesis_geometry(source_geometry)
    reconstructed = haar_synthesis_geometry(decoded_geometry)
    domains_match = (
        target is not None and reconstructed is not None
        and sampled_field_domains_equal(target.sampled_field, reconstructed.sampled_field)
        and torch.equal(target.levels, reconstructed.levels)
    )
    return HaarTaskBasisReconstructionAccumulator(
        allocate_haar_raster_synthesis_accumulator(reconstructed) if domains_match else None,
    )


def accumulate_haar_task_basis_reconstruction_span_(
    accumulator: HaarTaskBasisReconstructionAccumulator,
    reconstruction_values: torch.Tensor,
    reconstruction_layout: PackedBasisLayout,
) -> None:
    if accumulator.reconstruction is not None:
        accumulate_haar_raster_synthesis_span_(accumulator.reconstruction, reconstruction_values, reconstruction_layout.rows)


def finalize_haar_task_basis_reconstruction(accumulator: HaarTaskBasisReconstructionAccumulator) -> PackedSampledFields:
    if accumulator.reconstruction is None:
        raise ValueError("Haar source-form evaluation requires identical source and decoded synthesis geometry")
    return finalize_haar_raster_synthesis_accumulator(accumulator.reconstruction)


def _pulse_echo_chromatic_range_beam_projection(values: torch.Tensor) -> torch.Tensor:
    spectrum = torch.fft.fftshift(torch.fft.fftn(values.to(torch.float32), dim=(1, 2, 3), norm="ortho"), dim=(1, 2, 3)).mean(-1)
    selected = spectrum.gather(1, spectrum.abs().argmax(1, keepdim=True)).squeeze(1)
    phase = torch.angle(selected)
    return selected.abs()[..., None] * torch.stack(
        (0.5 + 0.5 * torch.cos(phase), 0.5 + 0.5 * torch.cos(phase - 2.0 * math.pi / 3.0), 0.5 + 0.5 * torch.cos(phase + 2.0 * math.pi / 3.0)),
        dim=-1,
    )


def _uses_epsilon_pdf(policy: Selection) -> bool:
    match policy.pdf:
        case CurrentEpsilonPDF() | FrozenEpsilonPDF():
            return True
        case UniformPDF() | LogLinearPDF() | PriorPDF():
            return False
        case unsupported:
            raise TypeError(f"unsupported PDF policy {unsupported!r}")


def _edge_layouts_for_policy(policy: Selection, layouts: Iterable[RoutedLayout]) -> Iterable[RoutedLayout]:
    return tuple(layouts) if _uses_epsilon_pdf(policy) else layouts


def _bind_source_preconditioning(
    group: TaskBasisSource,
    rows: PackedBasisRowLayout,
    device: torch.device,
) -> PackedCoefficientPreconditioning:
    return bind_configured_coefficient_preconditioning(
        group.member.coefficient_preconditioning,
        task_basis_source_coefficient_row_boundary(group.member.source_case, group.plan, rows),
        device,
    )


def open_task_basis_source(
    source_case: TaskBasisSourceCase,
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    decoded_cache: DecodedTensorCache,
) -> object:
    match source_case, source_configuration:
        case AudioChirpletConfig(), _:
            return open_audio_chirplet_source(dataset_configuration=dataset_configuration, source_configuration=source_configuration)
        case HaarTaskBasisConfig(), {"case": "procedural_dragon_continuous_sheet_sampled_field_v2"}:
            return open_dragon_source(dragon_source_configuration_from_mapping(dataset_configuration, source_configuration), device=device)
        case HaarTaskBasisConfig(), {"case": "tinystories_text_source_v1"}:
            return open_tinystories_source(
                tinystories_source_configuration_from_mapping(dataset_configuration, source_configuration),
                decoded_cache, pin_memory=device.type == "cuda", device=device,
            )
        case HaarTaskBasisConfig(), {"case": "immutable_raster_catalog_v3"}:
            return open_raster_catalog_source(
                raster_catalog_source_configuration_from_mapping(dataset_configuration, source_configuration),
                decoded_cache,
            )
        case MotionChirpletConfig(), _:
            return open_motion_chirplet_source(dataset_configuration=dataset_configuration, source_configuration=source_configuration)
        case PulseEchoConfig(), _:
            return open_pulse_echo_source(dataset_configuration=dataset_configuration, source_configuration=source_configuration)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")


def _plan_cover(
    source_members: tuple[TaskBasisSourceMember, ...],
    sources: Mapping[str, object],
    model_configuration: Mapping[str, object],
    device: torch.device,
    selections: tuple[TaskBasisMicrobatchSelection, ...],
    layout_template_cache: TaskBasisDocumentLayoutTemplateCache,
) -> tuple[TaskBasisSource, ...]:
    planned_groups = []
    for group in task_basis_microbatch_source_groups(selections):
        member = task_basis_source_member_by_name(source_members, group.member_name)
        planned = plan_task_basis_source(
            member.source_case, sources[member.name], model_configuration, member.source_configuration,
            device, group.source_identities, layout_template_cache=layout_template_cache,
        )
        planned_groups.append(TaskBasisSource(member, sources[member.name], planned))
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

    planned_covers = tuple(_plan_cover(source_members, sources, model_configuration, device, s, layout_template_cache) for s in covers)
    offsets = tuple(accumulate((len(p) for p in planned_covers), initial=0))
    partitions = acquisition_partitions(tuple(s.plan for p in planned_covers for s in p), value_acquisition_byte_capacity, device)
    return tuple(CoverPlan(p, partitions[offsets[i] : offsets[i + 1]]) for i, p in enumerate(planned_covers))


def acquisition_partitions(
    plans: tuple[HaarTaskBasisSourcePlan | FiniteProductSourcePlan, ...],
    byte_capacity: int,
    device: torch.device,
) -> tuple[BytePartition, ...]:
    """Bind source-authored byte measures through one bulk host transfer."""

    return byte_partitions(tuple(_source_byte_counts(plan) for plan in plans), byte_capacity, device)


def complete_source_layouts(
    plans: tuple[HaarTaskBasisSourcePlan | FiniteProductSourcePlan, ...],
    partitions: tuple[BytePartition, ...],
) -> Iterator[RoutedLayout]:
    """Lower one source group at a time under its precomputed physical route."""

    domains = tuple(_coefficient_layout(plan) for plan in plans)
    row_counts = torch.stack(tuple(d.document_row_offsets[-1] for d in domains)).tolist()
    routes = row_routes(partitions, tuple(d.document_row_offsets for d in domains))
    for plan, domain, count, route in zip(plans, domains, row_counts, routes, strict=True):
        yield RoutedLayout(
            lower_task_basis_source_rows(plan, torch.arange(count, dtype=torch.int64, device=domain.document_row_offsets.device)),
            route,
        )


def task_basis_acquisition_workspace(microbatch: TaskBasisMicrobatch) -> _AcquisitionWorkspace:
    return _AcquisitionWorkspace(tuple(span.row_route for span in microbatch.sources))


def release_task_basis_acquisition_workspace_(workspace: _AcquisitionWorkspace) -> None:
    workspace.source_position = workspace.interval = workspace.transform = None


def _realize_source_acquisition_route(
    source: object,
    plan: HaarTaskBasisSourcePlan | FiniteProductSourcePlan,
    route: RowRoute,
    device: torch.device,
) -> RowRoute:
    match source, plan:
        case TinyStoriesSource(), HaarTaskBasisSourcePlan(source_authority=TinyStoriesHaarSourcePlan() as text_plan):
            counts = prepare_tinystories_haar_acquisition(source, text_plan, device, route.partition.byte_capacity)
            (partition,) = byte_partitions((counts,), route.partition.byte_capacity, "cpu")
            return route._replace(
                partition=partition,
                row_intervals=route.row_intervals.new_tensor(
                    tuple((route.row_offsets[b], route.row_offsets[e]) for b, e in partition.document_intervals),
                ).reshape(-1, 2),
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
    route = _realize_source_acquisition_route(source, plan, route, device)
    for interval in route.partition.document_intervals:
        row_begin, row_limit = route.row_offsets[interval[0]], route.row_offsets[interval[1]]
        if row_begin != row_limit:
            materialize_planned_task_basis_source_values(
                source_case, source, plan, selection, interval, device,
                output=destination[row_begin:row_limit], row_interval=(row_begin, row_limit),
            )


def _acquire_selected_packet(
    groups: tuple[TaskBasisSource, ...],
    selections: tuple[TaskBasisLayoutSelection, ...],
    partitions: tuple[BytePartition, ...],
    preconditionings: tuple[PackedCoefficientPreconditioning, ...],
    device: torch.device,
):
    allocation = allocate_basis_autoembedding_packet(
        tuple(s.rows for s in selections), preconditionings,
        value_scalar_capacity=max(_value_scalar_capacity(g.plan) for g in groups),
        value_dtype=torch.float32,
    )
    routes = row_routes(partitions, tuple(s.rows.document_offsets for s in selections))
    for group, selection, route, begin, limit in zip(
        groups, selections, routes, allocation.group_row_offsets, allocation.group_row_offsets[1:],
    ):
        _acquire_selected_source_values_(
            allocation.packet.values[begin:limit], group.member.source_case,
            group.source, group.plan, selection, route, device,
        )
    return allocation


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

    layouts = complete_source_layouts(tuple(s.plan for s in plan.sources), plan.partitions)
    prepared = prepare_task_basis_sources(
        plan.sources, layouts, selection, selection_replay_seed, pdf_runtime, device,
        maximum_rows_per_cover=maximum_rows_per_cover,
        value_acquisition_byte_capacity=value_acquisition_byte_capacity,
        retain_terminal_source_form=False,
    )
    return pack_task_basis_sources(prepared)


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
    """Prepare one selection per full group, then acquire only its values in chunks."""

    if value_acquisition_byte_capacity <= 0:
        raise ValueError("value acquisition byte capacity must be positive")
    planned_groups = plan.sources
    edge_layouts = (
        tuple(complete_source_layouts(tuple(g.plan for g in planned_groups), plan.partitions))
        if _uses_epsilon_pdf(selection) else ()
    )
    selections = _select_sources(
        planned_groups, selection, selection_replay_seed, pdf_runtime, device,
        maximum_rows_per_cover, value_acquisition_byte_capacity, edge_layouts,
    )
    selected_layouts = tuple(selected for _, selected in selections)
    preconditionings = tuple(_bind_source_preconditioning(g, s.rows, device) for g, s in zip(planned_groups, selected_layouts, strict=True))
    allocation = _acquire_selected_packet(planned_groups, selected_layouts, plan.partitions, preconditionings, device)
    del selections
    return AutoembeddingMicrobatch(
        allocation.packet,
        tuple(g.member.name for g in planned_groups),
        tuple(accumulate((_source_identities(g.plan).shape[0] for g in planned_groups), initial=0)),
    )


def pack_task_basis_sources(prepared_sources: tuple[_PreparedSource, ...]) -> TaskBasisMicrobatch:
    """Compose prepared source groups into the one heterogeneous model call."""

    offsets = tuple(accumulate((p.documents.encoder.rows.layout.document_offsets.shape[0] - 1 for p in prepared_sources), initial=0))
    return TaskBasisMicrobatch(
        tuple(TaskBasisSourceSpan(p.documents, b, e, p.row_route) for p, b, e in zip(prepared_sources, offsets[:-1], offsets[1:], strict=True)),
        pack_basis_encoder_packets(tuple(p.documents.encoder for p in prepared_sources)),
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
    descriptor_width = int(model_configuration["metadata_rvq"]["descriptor_width"])
    match source_case, source:
        case AudioChirpletConfig(), audio:
            return plan_audio_chirplet_source(audio, source_case, descriptor_width, source_configuration, device, sample_ids, layout_template_cache)
        case HaarTaskBasisConfig(), DragonSource() as dragon:
            identities = tuple(int(v) for v in sample_ids)
            authority = plan_dragon_haar_source(dragon, identities, levels=dragon.haar.levels)
            shapes, levels, scalars = authority.source_shapes, dragon.haar.levels, dragon.authority.channels
            id_tensor = torch.as_tensor(identities, dtype=torch.int64, device=device)
            rgb = identity_scalar_lane_to_rgb_presentation(len(authority.documents), device)
            cap = dragon.authority.channels
        case HaarTaskBasisConfig(), TinyStoriesSource() as text:
            identities = torch.as_tensor(tuple(int(v) for v in sample_ids), dtype=torch.int64)
            authority = plan_tinystories_haar_source(text, identities)
            query = authority.schedule.geometry.initial_query
            shapes, levels, scalars = query.query_grid_sizes, query.query_depths, 3
            id_tensor = identities.to(device=device)
            rgb = identity_scalar_lane_to_rgb_presentation(identities.shape[0], device)
            cap = 3
        case HaarTaskBasisConfig(), RasterCatalogSource() as raster:
            identities = torch.as_tensor(tuple(int(v) for v in sample_ids), dtype=torch.int64)
            authority = compile_raster_catalog_schedule(raster, identities, device)
            shapes, levels, scalars = authority.native_shapes, authority.query_depths, authority.runtime_scalar_counts
            id_tensor = identities.to(device=device)
            rgb = PackedScalarLaneToRGBPresentation(authority.rgb_presentation.scalar_lane_positions.to(device=device))
            cap = int(authority.runtime_scalar_counts.max())
        case MotionChirpletConfig(), motion:
            return plan_motion_chirplet_source(motion, source_case, descriptor_width, sample_ids, device)
        case PulseEchoConfig(), pulse_echo:
            return plan_pulse_echo_source(pulse_echo, source_case, descriptor_width, sample_ids, device)
        case unsupported:
            raise TypeError(f"unsupported task-basis source case {unsupported!r}")
    return HaarTaskBasisSourcePlan(
        authority,
        compile_compact_haar_task_basis_layout(shapes, levels, scalars, device, layout_template_cache),
        id_tensor, shapes, rgb, cap, descriptor_width, authority.acquisition_byte_counts,
    )


def _source_acquisition_rows(layout: CompleteTaskBasisDocumentLayout) -> TaskBasisLayoutSelection:
    return TaskBasisLayoutSelection(layout.prepared.rows, layout.prepared.serialized_input_row_positions)


def _edge_input_geometry(inputs: tuple[_EdgeSource, ...]) -> object:
    return pack_support_geometry(tuple(
        coefficient_support(
            p.layout.rows, p.domain.topology, p.domain.geometry,
            p.domain.runtime_scalar_counts, p.domain.address_column_counts,
            grouped_sum(p.row_energy, p.layout.rows.document_ids, p.layout.rows.document_offsets.shape[0] - 1),
        )
        for p in inputs
    ))


def _resolved_epsilon_ztc_authority(
    estimator: object,
    members: tuple[TaskBasisSourceMember, ...],
) -> tuple[TaskBasisSpectralTokenizer, tuple[CoefficientPopulationPreconditioning, ...]]:
    from codec.frozen_epsilon_ztc_online_runtime import FrozenEpsilonZTCOnlineRuntime

    match estimator:
        case TaskBasisSpectralTokenizer() as model:
            return model, tuple(m.coefficient_preconditioning for m in members)
        case FrozenEpsilonZTCOnlineRuntime(model=model, retained_source_members=retained_members):
            preconditionings = []
            for member in members:
                retained = task_basis_source_member_by_name(retained_members, member.name)
                if retained.source_member_authority_sha256 != member.source_member_authority_sha256:
                    raise ValueError(f"frozen epsilon-ZTC source authority differs from current source member {member.name!r}")
                preconditionings.append(retained.coefficient_preconditioning)
            return model, tuple(preconditionings)
        case unsupported:
            raise TypeError(f"unsupported epsilon-ZTC runtime authority {unsupported!r}")


def _prepare_edge_inputs(
    groups: tuple[TaskBasisSource, ...],
    preconditionings: tuple[CoefficientPopulationPreconditioning, ...],
    layouts: tuple[RoutedLayout, ...],
    device: torch.device,
    maximum_rows_per_cover: int,
) -> tuple[_EdgeSource, ...]:
    prepared = []
    for group, configured, layout in zip(groups, preconditionings, layouts, strict=True):
        rows = _source_acquisition_rows(layout.complete)
        conditioning = bind_configured_coefficient_preconditioning(
            configured, task_basis_source_coefficient_row_boundary(group.member.source_case, group.plan, rows.rows), device,
        )
        energy = torch.empty(rows.rows.addresses.shape[0], dtype=torch.float64, device=device)
        route = _realize_source_acquisition_route(group.source, group.plan, layout.row_route, device)
        for begin, limit, _, values in task_basis_source_complete_value_covers(
            group, layout.complete, device, row_covers(route, maximum_rows_per_cover), None,
        ):
            energy[begin:limit].copy_(live_row_energy(values, rows.rows.valid_counts[begin:limit]))
            del values
        prepared.append(_EdgeSource(explicit_edge_domain(layout.complete), rows, energy, conditioning))
    return tuple(prepared)


def _epsilon_ztc_pdfs(
    estimator_model: TaskBasisSpectralTokenizer,
    groups: tuple[TaskBasisSource, ...],
    inputs: tuple[_EdgeSource, ...],
    layouts: tuple[RoutedLayout, ...],
    configured_budget: int | UniformBudget,
) -> tuple[torch.Tensor, ...]:
    geometry_tokens = encode_epsilon_ztc_geometry(estimator_model, _edge_input_geometry(inputs))
    token_counts = geometry_tokens.document_offsets.diff()
    doc_base = 0
    relations, edge_counts = [], []
    for p in inputs:
        index = p.domain.topology.index
        doc_count = p.layout.rows.document_offsets.shape[0] - 1
        edge_count = index.child_positions.shape[0]
        relations.append(prepare_epsilon_ztc_inference_relation(
            index, p.layout.rows.refinement_node_positions, p.layout.rows.document_offsets,
            token_counts[doc_base : doc_base + doc_count],
            torch.arange(edge_count, dtype=torch.int64, device=index.child_positions.device),
        ))
        edge_counts.append(edge_count)
        doc_base += doc_count
    sequence = pack_epsilon_ztc_inference_relations(tuple(relations), tuple(edge_counts))
    inference = EpsilonZTCInferencePlan(sequence, geometry_tokens.token_ids)
    allocation = _acquire_selected_packet(
        groups,
        tuple(p.layout for p in inputs),
        tuple(layout.row_route.partition for layout in layouts),
        tuple(p.preconditioning for p in inputs),
        sequence.sequence_positions.device,
    )
    with torch.no_grad():
        execution = execute_epsilon_ztc_field(
            estimator_model,
            EpsilonZTCInferenceInput(inference, sequence.coefficient_key_positions, allocation.packet),
            epsilon_ztc_candidate_span(inference),
            epsilon_ztc_execution_workspace(estimator_model, inference),
        )
    fields = torch.split(torch.stack((execution.deep.log_critical_epsilon, execution.deep.positive_precision), dim=1), edge_counts)
    return tuple(epsilon_row_pdf(p.domain.row_segments, field, edge_measure(p.domain, field, configured_budget)) for p, field in zip(inputs, fields, strict=True))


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
    layout = _coefficient_layout(planned)
    source_identities = _source_identities(planned)
    budgets = document_coefficient_row_budgets(source_identities, selection.budget, replay_seed=replay_seed, device=layout.blocks.row_counts.device)
    match pdf, layout, source_case, source, planned:
        case torch.Tensor() | UniformPDF(), _, _, _, _:
            pass
        case LogLinearPDF(), _, _, _, _:
            pdf = log_linear_row_pdf(layout.blocks, source_identities, replay_seed=replay_seed)
        case PriorPDF(), CompactFiniteProductLayout(), AudioChirpletConfig(), AudioRatePopulation() as pop, FiniteProductSourcePlan() as audio:
            pdf = audio_chirplet_prior(
                pop, audio, device=device, maximum_rows_per_cover=maximum_rows_per_cover,
                value_acquisition_byte_capacity=value_acquisition_byte_capacity,
            )
        case unsupported:
            raise TypeError(f"unsupported compact selection {unsupported!r}")
    realized = Selection(pdf, budgets)
    prefix = race_prefix(layout.blocks, realized, source_identities, layout.mandatory_row_counts, replay_seed=replay_seed)
    match layout, planned:
        case PackedCompactHaarTaskBasisLayout(), HaarTaskBasisSourcePlan():
            return realized, select_compact_haar_task_basis_layout(layout, prefix, budgets)
        case CompactFiniteProductLayout(), FiniteProductSourcePlan(task_basis=FiniteProductPlan(analysis_plan=FiniteProductStructure() as compact)):
            return realized, select_compact_finite_product_task_basis_layout(compact, layout, prefix, budgets)
        case unsupported:
            raise TypeError(f"unsupported compact layout {unsupported!r}")


def _select_sources(
    groups: tuple[TaskBasisSource, ...],
    policy: Selection,
    replay_seed: int,
    pdf_runtime: object,
    device: torch.device,
    maximum_rows_per_cover: int,
    value_acquisition_byte_capacity: int,
    edge_layouts: tuple[RoutedLayout, ...],
) -> tuple[tuple[Selection, TaskBasisLayoutSelection], ...]:
    if _uses_epsilon_pdf(policy):
        model, preconditionings = _resolved_epsilon_ztc_authority(pdf_runtime, tuple(g.member for g in groups))
        edge_inputs = _prepare_edge_inputs(groups, preconditionings, edge_layouts, device, maximum_rows_per_cover)
        pdfs: tuple[object, ...] = _epsilon_ztc_pdfs(model, groups, edge_inputs, edge_layouts, policy.budget)
    else:
        pdfs = (policy.pdf,) * len(groups)
    return tuple(
        _select_source(g.member.source_case, g.source, g.plan, policy, replay_seed, device, maximum_rows_per_cover, value_acquisition_byte_capacity, pdf)
        for g, pdf in zip(groups, pdfs, strict=True)
    )


def task_basis_source_coefficient_row_boundary(source_case: TaskBasisSourceCase, planned: object, complete_rows):
    match source_case, planned:
        case AudioChirpletConfig(), _:
            return audio_chirplet_coefficient_row_boundary(complete_rows)
        case HaarTaskBasisConfig(population_class_law=law), HaarTaskBasisSourcePlan(source_shapes=shapes):
            return haar_coefficient_row_boundary(complete_rows, shapes, law)
        case MotionChirpletConfig() | PulseEchoConfig(), _:
            return finite_product_chirplet_coefficient_row_boundary(complete_rows)
        case unsupported:
            raise TypeError(f"unsupported coefficient-row boundary {unsupported!r}")


def _planned_haar_task_basis_value_request(
    selection: TaskBasisLayoutSelection,
    document_begin: int = 0,
    row_interval: tuple[int, int] | None = None,
) -> HaarTaskBasisValueRequest:
    rows = slice(None) if row_interval is None else slice(*row_interval)
    doc_ids = selection.rows.document_ids[rows]
    return HaarTaskBasisValueRequest(
        selection.rows.addresses[rows], doc_ids if document_begin == 0 else doc_ids - document_begin, selection.rows.complete_row_positions[rows],
    )


def _acquire_planned_haar_transform(
    source: object,
    planned: HaarTaskBasisSourcePlan,
    document_interval: tuple[int, int],
    device: torch.device,
) -> PackedHaarTransform | TextHaarTransform:
    match source, planned.source_authority:
        case DragonSource() as dragon, DragonHaarSourcePlan() as dragon_plan:
            return acquire_dragon_haar_transform(dragon, dragon_plan, document_interval)
        case RasterCatalogSource() as raster, RasterCatalogSchedule() as schedule:
            begin, limit = document_interval
            acq = schedule if (begin == 0 and limit == schedule.source_identities.shape[0]) else select_raster_catalog_schedule_interval(schedule, begin, limit)
            return acquire_raster_catalog_haar_transform(raster, acq)
        case TinyStoriesSource() as text, TinyStoriesHaarSourcePlan() as text_plan:
            return acquire_tinystories_haar_transform(text, text_plan, document_interval, device)
        case unsupported:
            raise TypeError(f"unsupported acquired Haar source {unsupported!r}")


def _select_planned_haar_transform_values(
    transform: PackedHaarTransform | TextHaarTransform,
    request: HaarTaskBasisValueRequest,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    width = transform.sampled_fields.values.shape[1] if isinstance(transform, PackedHaarTransform) else transform.solid_rgb_uint8.shape[1]
    destination = torch.empty((request.addresses.shape[0], width), dtype=torch.float32, device=request.addresses.device) if output is None else output[:, :width]
    if isinstance(transform, PackedHaarTransform):
        return select_packed_haar_transform_values(transform, request.addresses, request.document_ids, destination)
    return materialize_requested_text_haar_values(*transform, request, destination)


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

    storage_positions = selection.complete_row_storage_positions[slice(None) if row_interval is None else slice(*row_interval)]
    match source_case, planned:
        case AudioChirpletConfig(), FiniteProductSourcePlan() as plan:
            values = materialize_audio_source_rows(plan, storage_positions, device=device)
        case HaarTaskBasisConfig(), HaarTaskBasisSourcePlan() as plan:
            return _select_planned_haar_transform_values(
                _acquire_planned_haar_transform(source, plan, acquisition_document_interval, device),
                _planned_haar_task_basis_value_request(selection, acquisition_document_interval[0], row_interval),
                output,
            )
        case MotionChirpletConfig() | PulseEchoConfig(), FiniteProductSourcePlan() as plan:
            request = compile_finite_product_task_basis_value_request(plan.task_basis.analysis_plan, plan.task_basis.coefficient_layout, storage_positions)
            source_blocks = compile_finite_product_task_basis_source_blocks(plan, request)
            source_values = (
                acquire_requested_motion_source_values(plan, source_blocks, device)
                if isinstance(source_case, MotionChirpletConfig)
                else acquire_requested_pulse_echo_source_values(source, plan, source_blocks, device)
            )
            values = materialize_requested_finite_product_task_basis_values(plan, request, source_blocks, source_values)
        case unsupported:
            raise TypeError(f"unsupported planned task-basis source {unsupported!r}")
    if output is None:
        return values
    destination = output[:, : values.shape[1]]
    destination.copy_(values)
    return destination


def _prepare_terminal_source_form(
    task_source: TaskBasisSource,
    complete_layout: CompleteTaskBasisDocumentLayout,
    retain_terminal_source_form: bool,
    device: torch.device,
) -> _HaarTerminalSourceFormAccumulator | PackedSampledFields | None:
    if not retain_terminal_source_form:
        return None
    match task_source:
        case TaskBasisSource(TaskBasisSourceMember(source_case=HaarTaskBasisConfig()), _, HaarTaskBasisSourcePlan() as plan):
            sampled_geometry = packed_sampled_field_geometry(
                plan.source_shapes.to(device=device), complete_layout.prepared.runtime_scalar_counts.to(device=device),
            )
            offsets = tuple(accumulate(plan.source_shapes.to(dtype=torch.int64, device="cpu").prod(1).tolist(), initial=0))
            match plan.source_authority:
                case DragonHaarSourcePlan() | RasterCatalogSchedule():
                    return _HaarTerminalSourceFormAccumulator(
                        PackedSampledFields(torch.zeros(offsets[-1], plan.value_scalar_capacity, dtype=torch.float32, device=device), sampled_geometry),
                        offsets, None,
                    )
                case TinyStoriesHaarSourcePlan() as text_plan:
                    synthesis = allocate_haar_raster_synthesis_accumulator(HaarSynthesisGeometry(
                        sampled_geometry, text_plan.schedule.geometry.initial_query.query_depths.to(device=device),
                    ))
                    return _HaarTerminalSourceFormAccumulator(synthesis.samples, offsets, synthesis)
                case unsupported:
                    raise TypeError(f"unsupported retained Haar terminal source form {unsupported!r}")
        case TaskBasisSource(TaskBasisSourceMember(source_case=AudioChirpletConfig()), _, FiniteProductSourcePlan(source_authority=AudioRateSelection() as sel)):
            return sample_audio_chirplet_source_clips(sel, device=device).samples
        case TaskBasisSource(TaskBasisSourceMember(source_case=MotionChirpletConfig()), _, FiniteProductSourcePlan() as plan):
            return materialize_motion_evaluation_sampled_fields(plan, device)
        case TaskBasisSource(TaskBasisSourceMember(source_case=PulseEchoConfig()), PulseEchoSource() as source, FiniteProductSourcePlan() as plan):
            return materialize_pulse_echo_evaluation_sampled_fields(source, plan, device)
        case unsupported:
            raise TypeError(f"unsupported terminal source-form preparation {unsupported!r}")


def _finalize_terminal_source_form_accumulator(
    accumulator: _HaarTerminalSourceFormAccumulator | PackedSampledFields | None,
) -> PackedSampledFields | None:
    match accumulator:
        case None | PackedSampledFields():
            return accumulator
        case _HaarTerminalSourceFormAccumulator(source_form, _, None):
            return source_form
        case _HaarTerminalSourceFormAccumulator(synthesis=HaarRasterSynthesisAccumulator() as synthesis):
            return finalize_haar_raster_synthesis_accumulator(synthesis)


def row_covers(route: RowRoute, maximum_rows_per_cover: int) -> tuple[RowCover, ...]:
    """Partition one retained complete row route without device inspection."""

    offsets = route.row_offsets
    row_count = offsets[-1]
    intervals = route.partition.document_intervals
    acq_pos = begin = 0
    covers = []
    while begin < row_count:
        while begin >= offsets[intervals[acq_pos][1]]:
            acq_pos += 1
        interval = intervals[acq_pos]
        capacity_limit = min(begin + maximum_rows_per_cover, row_count)
        boundary = offsets[bisect_right(offsets, capacity_limit) - 1]
        limit = min(boundary if boundary > begin else capacity_limit, offsets[interval[1]])
        covers.append(RowCover(interval, (begin, limit)))
        begin = limit
    return tuple(covers)


def task_basis_source_complete_value_covers(
    task_source: TaskBasisSource,
    complete_layout: CompleteTaskBasisDocumentLayout,
    device: torch.device,
    covers: tuple[RowCover, ...],
    terminal_source_form_accumulator: _HaarTerminalSourceFormAccumulator | PackedSampledFields | None,
) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
    """Yield bounded heterogeneous row covers from one prepared source plan."""

    source_case, source, planned = task_source.member.source_case, task_source.source, task_source.plan
    rows = complete_layout.prepared.rows
    retained_interval = retained_transform = None
    acc = terminal_source_form_accumulator
    for cover in covers:
        acq_begin, acq_limit = cover.documents
        begin, limit = cover.rows
        positions = torch.arange(begin, limit, dtype=torch.int64, device=rows.addresses.device)
        cover_rows = select_basis_row_layout_positions(rows, positions)
        cover_selection = TaskBasisLayoutSelection(cover_rows, complete_layout.prepared.serialized_input_row_positions.index_select(0, positions))
        match source_case, planned, acc:
            case HaarTaskBasisConfig(), HaarTaskBasisSourcePlan(), _:
                interval = (acq_begin, acq_limit)
                if interval != retained_interval:
                    retained_interval = retained_transform = None
                    retained_transform = _acquire_planned_haar_transform(source, planned, interval, device)
                    retained_interval = interval
                    if isinstance(acc, _HaarTerminalSourceFormAccumulator) and acc.synthesis is None:
                        if not isinstance(retained_transform, PackedHaarTransform):
                            raise TypeError(f"terminal source-form retention does not match acquisition {retained_transform!r}")
                        src_vals = retained_transform.sampled_fields.values
                        dst = slice(acc.document_value_offsets[acq_begin], acc.document_value_offsets[acq_limit])
                        acc.source_form.values[dst, : src_vals.shape[1]].copy_(src_vals)
                values = _select_planned_haar_transform_values(retained_transform, _planned_haar_task_basis_value_request(cover_selection, acq_begin))
                if isinstance(acc, _HaarTerminalSourceFormAccumulator) and acc.synthesis is not None:
                    if not isinstance(retained_transform, TextHaarTransform):
                        raise TypeError(f"terminal source-form cover does not match acquisition {retained_transform!r}")
                    accumulate_haar_raster_synthesis_span_(acc.synthesis, values, cover_rows)
            case AudioChirpletConfig(), FiniteProductSourcePlan() as plan, PackedSampledFields() as clips:
                values = materialize_audio_clip_rows(plan, cover_selection.complete_row_storage_positions, clips)
            case MotionChirpletConfig() | PulseEchoConfig(), FiniteProductSourcePlan() as plan, PackedSampledFields() as target:
                values = project_finite_product_target_rows(plan, cover_selection.complete_row_storage_positions, target)
            case AudioChirpletConfig() | MotionChirpletConfig() | PulseEchoConfig(), FiniteProductSourcePlan(), None:
                values = materialize_planned_task_basis_source_values(source_case, source, planned, cover_selection, (acq_begin, acq_limit), device)
            case unsupported:
                raise TypeError(f"unsupported complete source cover {unsupported!r}")
        yield begin, limit, positions, values
        del positions, values, cover_rows, cover_selection
    del retained_transform


def _complete_source_values(
    task_source: TaskBasisSource,
    complete_layout: CompleteTaskBasisDocumentLayout,
    preconditioning: PackedCoefficientPreconditioning,
    retained_complete_row_positions: torch.Tensor,
    device: torch.device,
    maximum_rows_per_cover: int,
    route: RowRoute,
    retain_terminal_source_form: bool,
) -> tuple[CompleteTaskBasisDocuments, torch.Tensor, TaskBasisCoefficientMetricBaseline, PackedSampledFields | None]:
    """Read each complete row once, retaining only an explicit row subset."""

    rows = complete_layout.prepared.rows
    scalar_capacity = _value_scalar_capacity(task_source.plan)
    retained_values = torch.zeros((retained_complete_row_positions.shape[0], scalar_capacity), dtype=torch.float32, device=rows.addresses.device)
    acc = _prepare_terminal_source_form(task_source, complete_layout, retain_terminal_source_form, device)
    cover_route = row_covers(route, maximum_rows_per_cover)
    cover_limits = retained_complete_row_positions.new_tensor(tuple(c.rows[1] for c in cover_route))
    retained_offsets = (0, *torch.searchsorted(retained_complete_row_positions, cover_limits).to(device="cpu").tolist())
    row_energy = torch.empty(rows.addresses.shape[0], dtype=torch.float32, device=rows.addresses.device)
    metric_baseline = allocate_task_basis_coefficient_metric_baseline(scalar_capacity, rows)
    for cover_pos, (begin, _, positions, values) in enumerate(
        task_basis_source_complete_value_covers(task_source, complete_layout, device, cover_route, acc),
    ):
        r0, r1 = retained_offsets[cover_pos], retained_offsets[cover_pos + 1]
        requested = values.index_select(0, retained_complete_row_positions[r0:r1] - begin)
        retained_values[r0:r1, : requested.shape[1]] = requested
        accumulate_task_basis_coefficient_metric_baseline_(metric_baseline, values, rows, positions, preconditioning)
        row_energy.index_copy_(0, positions, live_row_energy(values, rows.valid_counts.index_select(0, positions)))
    return (
        complete_task_basis_documents_from_row_energy(complete_layout, row_energy, metric_baseline.total_squared_error),
        retained_values,
        metric_baseline,
        _finalize_terminal_source_form_accumulator(acc),
    )


def prepare_task_basis_sources(
    groups: tuple[TaskBasisSource, ...],
    layouts: Iterable[RoutedLayout],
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

    layouts = _edge_layouts_for_policy(policy, layouts)
    selected_sources = _select_sources(
        groups, policy, selection_replay_seed, pdf_runtime, device,
        maximum_rows_per_cover, value_acquisition_byte_capacity, layouts,
    )
    prepared_sources = []
    layout_iter = iter(layouts)
    for group, (realized, compact_selection) in zip(groups, selected_sources, strict=True):
        layout = next(layout_iter)
        complete_layout = layout.complete
        route = _realize_source_acquisition_route(group.source, group.plan, layout.row_route, device)
        storage_pos = complete_layout.prepared.input_serialized_row_positions.index_select(0, compact_selection.complete_row_storage_positions)
        selected_layout = select_nodes(
            complete_layout,
            torch.unique(complete_layout.prepared.rows.refinement_node_positions.index_select(0, storage_pos), sorted=True),
        )
        preconditioning = _bind_source_preconditioning(group, complete_layout.prepared.rows, device)
        complete, selected_values, baseline, terminal_form = _complete_source_values(
            group, complete_layout, preconditioning, selected_layout.complete_row_storage_positions,
            device, maximum_rows_per_cover, route, retain_terminal_source_form,
        )
        target, rate_obs = materialize_selected_task_basis_documents(complete, selected_layout, selected_values, realized.budget)
        coefficient_layout = task_basis_coefficient_layout(complete_layout.prepared.rows, preconditioning)
        encoder = task_basis_encoder_packet(target, complete, rate_obs, coefficient_layout)
        prepared_sources.append(_PreparedSource(
            TaskBasisSourceDocuments(
                group, _source_acquisition_rows(complete_layout), encoder,
                TaskBasisTarget(coefficient_layout, target.geometry, target.rows.values.shape[1], baseline, terminal_form),
            ),
            route,
        ))
        del layout, complete_layout, complete, selected_layout, target
    del selected_sources
    return tuple(prepared_sources)


def _source_interval_bounds(route: PackedBasisCompleteRowRoute, positions: torch.Tensor) -> tuple[int, ...]:
    return tuple(torch.searchsorted(positions, route.source_complete_row_offsets).to(device="cpu").tolist())


def _source_interval_requests(
    workspace: _AcquisitionWorkspace,
    source_position: int,
    source_layout: TaskBasisLayoutSelection,
    complete_positions: torch.Tensor,
) -> Iterator[tuple[tuple[int, int], int, int, TaskBasisLayoutSelection]]:
    route = workspace.source_routes[source_position]
    bounds = torch.searchsorted(complete_positions, route.row_intervals.reshape(-1)).to(device="cpu").tolist()
    for interval, req_begin, req_limit in zip(route.partition.document_intervals, bounds[0::2], bounds[1::2], strict=True):
        if req_begin != req_limit:
            pos = complete_positions[req_begin:req_limit]
            yield (
                interval, req_begin, req_limit,
                TaskBasisLayoutSelection(
                    select_basis_row_layout_positions(source_layout.rows, pos),
                    source_layout.complete_row_storage_positions.index_select(0, pos),
                ),
            )


def _haar_interval_transform(
    workspace: _AcquisitionWorkspace,
    source_position: int,
    source: object,
    plan: HaarTaskBasisSourcePlan,
    interval: tuple[int, int],
    device: torch.device,
) -> PackedHaarTransform | TextHaarTransform:
    if workspace.source_position == source_position and workspace.interval == interval and workspace.transform is not None:
        return workspace.transform
    release_task_basis_acquisition_workspace_(workspace)
    transform = _acquire_planned_haar_transform(source, plan, interval, device)
    workspace.source_position, workspace.interval, workspace.transform = source_position, interval, transform
    return transform


def materialize_task_basis_values(
    microbatch: TaskBasisMicrobatch,
    workspace: _AcquisitionWorkspace,
    complete_row_storage_positions: torch.Tensor,
) -> torch.Tensor:
    """Reuse selected rows and acquire only absent bounded request positions."""

    source_spans, (packet, route) = microbatch
    device = packet.rows.values.device
    overlay = prepare_basis_complete_row_value_overlay(
        packet.rows, route.selected_membership, complete_row_storage_positions.to(dtype=torch.int64, device=device),
    )
    absent = overlay.absent_complete_row_storage_positions
    absent_values = packet.rows.values.new_zeros((absent.shape[0], packet.rows.values.shape[1]))
    bounds = _source_interval_bounds(route, absent)
    for src_pos, (span, begin, limit) in enumerate(zip(source_spans, bounds[:-1], bounds[1:], strict=True)):
        if begin == limit:
            continue
        docs = span.source
        case, source, plan = docs.source.member.source_case, docs.source.source, docs.source.plan
        member_positions = absent[begin:limit] - route.source_complete_row_offsets[src_pos]
        member_values = docs.source_layout.rows.addresses.new_zeros((member_positions.shape[0], _value_scalar_capacity(plan)), dtype=torch.float32)
        if not isinstance(plan, HaarTaskBasisSourcePlan):
            release_task_basis_acquisition_workspace_(workspace)
        for interval, r0, r1, selection in _source_interval_requests(workspace, src_pos, docs.source_layout, member_positions):
            match case, plan:
                case HaarTaskBasisConfig(), HaarTaskBasisSourcePlan() as haar_plan:
                    _select_planned_haar_transform_values(
                        _haar_interval_transform(workspace, src_pos, source, haar_plan, interval, device),
                        _planned_haar_task_basis_value_request(selection, interval[0]),
                        member_values[r0:r1],
                    )
                case AudioChirpletConfig() | MotionChirpletConfig() | PulseEchoConfig(), FiniteProductSourcePlan() as finite_plan:
                    materialize_planned_task_basis_source_values(case, source, finite_plan, selection, interval, device, output=member_values[r0:r1])
                case unsupported:
                    raise TypeError(f"unsupported retained source analysis {unsupported!r}")
        absent_values[begin:limit, : member_values.shape[1]] = member_values
    return materialize_basis_complete_row_value_overlay_(overlay, absent_values)


def _split_contiguous_packed_descriptor_document_groups(rows, source_spans: tuple[TaskBasisSourceSpan, ...]) -> tuple:
    group_offsets = torch.tensor(
        tuple(s.document_begin for s in source_spans) + tuple(s.document_limit for s in source_spans[-1:]),
        dtype=torch.int64, device=rows.document_row_offsets.device,
    )
    doc_offsets, row_offsets = torch.stack((group_offsets, rows.document_row_offsets.index_select(0, group_offsets))).to(device="cpu").tolist()
    return tuple(
        rows._replace(values=rows.values[r0:r1], document_row_offsets=rows.document_row_offsets[d0 : d1 + 1] - r0)
        for d0, d1, r0, r1 in zip(doc_offsets[:-1], doc_offsets[1:], row_offsets[:-1], row_offsets[1:], strict=True)
    )


def allocate_task_basis_metric_accumulators(microbatch: TaskBasisMicrobatch, decoded_geometry: object) -> tuple[TaskBasisMetricAccumulator, ...]:
    """Allocate terminal source-owned folds over one packed model relation."""

    source_geometries = _split_contiguous_packed_descriptor_document_groups(decoded_geometry, microbatch.sources)
    accumulators = []
    for span, source_geometry in zip(microbatch.sources, source_geometries, strict=True):
        target = span.source.target
        complete_layout = target.coefficient_layout
        case, plan = span.source.source.member.source_case, span.source.source.plan
        match case, plan:
            case AudioChirpletConfig(), FiniteProductSourcePlan():
                source_eval = allocate_audio_chirplet_synthesis_accumulator(source_geometry)
            case HaarTaskBasisConfig(), HaarTaskBasisSourcePlan():
                source_eval = allocate_haar_task_basis_reconstruction_accumulator(target.geometry, source_geometry)
            case MotionChirpletConfig() | PulseEchoConfig(), FiniteProductSourcePlan():
                source_eval = allocate_finite_product_chirplet_synthesis_accumulator(source_geometry, complete_layout)
            case unsupported:
                raise TypeError(f"unsupported task-basis metric source case {unsupported!r}")
        accumulators.append(TaskBasisMetricAccumulator(
            allocate_task_basis_coefficient_metric_accumulator(target.scalar_capacity, target.coefficient_metric_baseline, complete_layout),
            plan.source_identities,
            source_eval,
        ))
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
    bounds = _source_interval_bounds(route, complete_positions)
    for src_pos, (span, acc, b0, b1) in enumerate(zip(microbatch.sources, accumulators, bounds[:-1], bounds[1:], strict=True)):
        if b0 == b1:
            continue
        global_pos = complete_positions[b0:b1]
        scalar_cap = span.source.target.scalar_capacity
        local_layout = select_basis_layout_positions(span.source.target.coefficient_layout, global_pos - route.source_complete_row_offsets[src_pos])
        recon = reconstruction_values[b0:b1, :scalar_cap]
        target_values = materialize_task_basis_values(microbatch, acquisition_workspace, global_pos)[:, :scalar_cap]
        cover = basis_coefficient_metric_cover(
            target_values, recon, local_layout,
            coefficient_population_sigmas(local_layout.population_sigma, local_layout.population_sigma_positions, target_values),
        )
        accumulate_task_basis_coefficient_metric_cover_(acc.coefficient, cover)
        match acc.source_evaluation:
            case AudioChirpletSynthesisAccumulator() as state:
                accumulate_audio_chirplet_synthesis_span_(state, cover.reconstruction_values, cover.layout)
            case HaarTaskBasisReconstructionAccumulator() as state:
                accumulate_haar_task_basis_reconstruction_span_(state, recon, local_layout)
            case FiniteProductSynthesisState() as state:
                accumulate_finite_product_chirplet_synthesis_span_(state, cover.reconstruction_values, cover.layout)
            case unsupported:
                raise TypeError(f"unsupported task-basis source evaluation state {unsupported!r}")


def finalize_task_basis_metric_accumulators(accumulators: tuple[TaskBasisMetricAccumulator, ...]) -> tuple[TaskBasisMetricResult, ...]:
    results = []
    for acc in accumulators:
        match acc.source_evaluation:
            case AudioChirpletSynthesisAccumulator() as state:
                source_eval = finalize_audio_chirplet_synthesis_accumulator(state)
            case HaarTaskBasisReconstructionAccumulator() as state:
                source_eval = finalize_haar_task_basis_reconstruction(state)
            case FiniteProductSynthesisState() as state:
                source_eval = state.reconstructed
            case unsupported:
                raise TypeError(f"unsupported task-basis source evaluation state {unsupported!r}")
        results.append(TaskBasisMetricResult(**acc._replace(
            coefficient=finalize_task_basis_coefficient_metric_accumulator(acc.coefficient),
            source_evaluation=source_eval,
        )._asdict()))
    return tuple(results)


def task_basis_metric_relation(source_case_identity: str, result: TaskBasisMetricResult) -> TaskMetricRelation:
    return task_basis_coordinate_metric_relation(
        result.coefficient, result.source_identities,
        basis_name=source_case_identity, scalar_axis_name="scalar_lane",
        retained_population_tables=("document", "coefficient_component_histogram"),
    )


def task_basis_evaluation_context(source_case: TaskBasisSourceCase) -> Mapping[str, object]:
    functional, presentation = _source_form_spec(source_case)
    return {"secondary_interpretation": functional.basis_name, "presentation": presentation}


def interpret_task_basis_output(source_span: TaskBasisSourceSpan, result: TaskBasisMetricResult) -> TaskBasisInterpretation:
    docs = source_span.source
    case, plan, target = docs.source.member.source_case, docs.source.plan, docs.target.terminal_source_form
    functional, _ = _source_form_spec(case)
    match case, result.source_evaluation, plan, target:
        case AudioChirpletConfig(), PackedAudioChirpletSynthesis() as source, FiniteProductSourcePlan(source_authority=AudioRateSelection() as sel), PackedSampledFields() as tgt:
            interp = packed_field_source_form_interpretation(
                sel.donor_source.schedule.sample_ids.to(device=source.samples.values.device), tgt, source.samples,
                functional=functional,
                additional_compatibility=torch.equal(source.sample_rates, torch.full_like(source.sample_rates, sel.media.sample_rate)),
            )
            return TaskBasisInterpretation(interp.relation, tgt, source)
        case HaarTaskBasisConfig(), PackedSampledFields() as reconstruction, _, PackedSampledFields() as tgt:
            return image_source_form_interpretation(result.source_identities, tgt, reconstruction, functional=functional, rgb_presentation=plan.rgb_presentation)
        case MotionChirpletConfig() | PulseEchoConfig(), PackedSampledFields() as source, FiniteProductSourcePlan() as fp_plan, PackedSampledFields() as tgt:
            return packed_field_source_form_interpretation(fp_plan.source_identities, tgt, source, functional=functional, additional_compatibility=True)
        case unsupported:
            raise TypeError(f"unsupported task-basis interpretation {unsupported!r}")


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
) -> SourceFormArtifactArrival | None:
    functional, presentation_functional = _source_form_spec(source_case)
    target, reconstruction = interpretation.target, interpretation.reconstruction
    match source_case, target, reconstruction:
        case AudioChirpletConfig(), PackedSampledFields(), PackedAudioChirpletSynthesis():
            recon_fields = reconstruction.samples
            presentation = SourceFormAudioPresentation(
                int(reconstruction.sample_rates[0]), int(configuration["difference_video_frame_count"]),
                int(configuration["difference_video_size"]), int(configuration["difference_video_frame_rate"]),
                TEMPORAL_DIFFERENCE_COLOR,
            )
        case HaarTaskBasisConfig(), PackedSampledFields(), PackedSampledFields():
            recon_fields = reconstruction
            presentation = SourceFormImagePresentation(int(configuration["maximum_display_side"]), IMAGE_DIFFERENCE_COLOR)
        case HaarTaskBasisConfig(), _, _:
            return None
        case MotionChirpletConfig() | PulseEchoConfig(), _, _:
            if target is None or reconstruction is None:
                return None
            if not isinstance(target, PackedSampledFields) or not isinstance(reconstruction, PackedSampledFields):
                raise TypeError(f"finite-product publication requires packed sampled fields, not {(target, reconstruction)!r}")
            recon_fields = reconstruction
            presentation = SourceFormVideoPresentation(int(configuration["video_size"]), int(configuration["video_frame_rate"]), TEMPORAL_DIFFERENCE_COLOR)
        case unsupported:
            raise TypeError(f"unsupported publication operands {unsupported!r}")
    selected, target_fields, reconstruction_fields = selected_representative_packed_field_pairs(
        relation, target, recon_fields, representative_source_identities,
    )
    if isinstance(source_case, PulseEchoConfig):
        target_fields = tuple(_pulse_echo_chromatic_range_beam_projection(f) for f in target_fields)
        reconstruction_fields = tuple(_pulse_echo_chromatic_range_beam_projection(f) for f in reconstruction_fields)
    return publish_source_form_evaluation_artifacts(
        device, selected, target_fields, reconstruction_fields, selection, selection_replay_seed,
        representative_source_identities, source_case_identity, functional.basis_name, presentation_functional, presentation,
    )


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
