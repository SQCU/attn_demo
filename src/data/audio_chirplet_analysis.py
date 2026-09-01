"""Source-assigned multi-window chirplet analysis over ragged audio."""

from __future__ import annotations

from functools import reduce
import math
from typing import NamedTuple

import torch

from .audio_chirplet_types import (
    AudioChirpletConfig,
    CHIRPLET_BOUNDARY_RECORD,
    CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD,
    CHIRPLET_RATE_ASSIGNMENT_RECORD,
    CHIRPLET_RATE_RECORD,
    CHIRPLET_WINDOW_FAMILY_RECORD,
    RECTANGULAR_WINDOW_IDENTIFIER,
    SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER,
    SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_ADDRESS_COLUMN_COUNT,
    SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
    audio_chirplet_demodulations,
    audio_chirplet_window_values,
)
from .audio_media import PackedAudioClips
from .header import (
    AudioChirpletWindowPyramidStructure,
    AudioChirpletWindowSupport,
    CompleteTaskBasisDocuments,
    ExplicitCoefficientDocumentLayout,
    FiniteProductPyramidRequestedValueRelation,
    ImmutableCoefficientDocumentAuthority,
    ImmutableSourceIntervalIdentity,
    PackedCausalRootSpans,
    PackedGeometryPayloadRows,
    PackedSampledFieldGeometry,
    TaskBasisGeometryLayout,
    apply_finite_product_pyramid_requested_values,
    apply_finite_product_pyramid_values,
    audio_chirplet_root_time_extent,
    canonical_immutable_tensor_product_sha256,
    compile_audio_chirplet_window_pyramid_structure,
    compile_audio_chirplet_window_support,
    compile_finite_product_pyramid_requested_values,
    complete_task_basis_document_layout,
    complete_task_basis_documents,
    document_coefficient_row_l2_rms,
    dyadic_product_schedule,
    exclusive_prefix_offsets,
    lexicographic_relation_order,
    live_row_energy,
    lower_declared_document_layout,
    materialize_prepared_source_documents,
    mix_uint64,
    packed_owner_ids,
    refinement_schedule_event_rows,
    source_order_values,
    stacked_axis_records,
    support_rms_log2_q16,
    unsigned_remainder,
)


ZERO_EXTENSION_BOUNDARY_IDENTIFIER = 1
PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER = 2
SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER = 1
AUDIO_CHIRPLET_FRAME_FUNCTIONAL_VERSION = (
    "source_assigned_complex_chirplet_butterfly_pyramid_v1"
)


class _AudioCompleteFrameStructure(NamedTuple):
    """Frame-wide PCM-independent geometry and assignment operands."""

    geometry: PackedSampledFieldGeometry
    runtime_scalar_counts: torch.Tensor
    assignment_phases: torch.Tensor
    root_epoch_samples: int
    common_time_quantum: int
    root_time_extent: int


class AudioCompleteFrameAnalysisPlan(NamedTuple):
    """Value-free generic layout plus audio-owned value synthesis operands."""

    structure: _AudioCompleteFrameStructure
    coefficients: ExplicitCoefficientDocumentLayout
    root_spans: PackedCausalRootSpans
    window_structures: tuple[AudioChirpletWindowPyramidStructure, ...]
    generators: tuple["AudioChirpletFrameGenerator", ...]
    generator_document_offsets: torch.Tensor
    generator_row_offsets: torch.Tensor
    complete_layout_topology_sha256: str


class AudioChirpletFrameGenerator(NamedTuple):
    """One stable document-local generator in source-authored row order."""

    document_position: int
    window_structure_position: int
    window_generator_position: int


class AudioChirpletRequestedGeneratorAnalysis(NamedTuple):
    """One request-local generator projection and its exact PCM support."""

    generator_position: int
    output_request_positions: torch.Tensor
    pyramid_relation: FiniteProductPyramidRequestedValueRelation
    window_positions: torch.Tensor
    window_live_positions: torch.Tensor
    root_window_positions: torch.Tensor
    root_frequencies: torch.Tensor
    source_value_begin: int
    source_value_end: int


class AudioChirpletRequestedAnalysisPlan(NamedTuple):
    """Exact requested coefficient projection before PCM acquisition."""

    source_sample_positions: torch.Tensor
    generators: tuple[AudioChirpletRequestedGeneratorAnalysis, ...]
    request_count: int


class AnalyzedAudioChirpletDocuments(NamedTuple):
    """Shared complete documents plus the donor-analysis row swizzle."""

    complete: CompleteTaskBasisDocuments
    generator_to_serialized_row_positions: torch.Tensor
    complete_layout_topology_sha256: str


def audio_chirplet_coefficient_document_authority(
    source_intervals: tuple[ImmutableSourceIntervalIdentity, ...],
    config: AudioChirpletConfig,
    complete_layout_topology_sha256: str,
    *,
    sample_rate: int,
    channel_count: int,
) -> ImmutableCoefficientDocumentAuthority:
    """Bind immutable PCM intervals to the exact row-generating functional.

    Tensor objects in ``AudioCompleteFrameAnalysisPlan`` are execution data,
    never content identity. ``complete_layout_topology_sha256`` binds the
    compact geometry, sample identities, selected functional operands, and
    version which deterministically compile those values.
    """

    functional_sha256 = canonical_immutable_tensor_product_sha256(
        (
            AUDIO_CHIRPLET_FRAME_FUNCTIONAL_VERSION,
            sample_rate,
            channel_count,
            config,
        )
    )
    return ImmutableCoefficientDocumentAuthority(
        source_intervals=source_intervals,
        basis_functional_configuration_sha256=functional_sha256,
        complete_layout_topology_sha256=complete_layout_topology_sha256,
    )


def _window_law_identifier(law: str) -> int:
    match law:
        case "rectangular_v1":
            return RECTANGULAR_WINDOW_IDENTIFIER
        case "sqrt_hann_periodic_v1":
            return SQRT_HANN_PERIODIC_WINDOW_IDENTIFIER
        case unsupported:
            raise TypeError(f"unsupported chirplet window law {unsupported!r}")


def _first_window_start(length: int, law: str) -> int:
    """Declare the zero-extension origin needed by the selected frame law.

    A periodic square-root Hann window vanishes at local sample zero.  Starting
    that lattice at zero would therefore annihilate global sample zero in every
    atom.  The pre-roll origin makes every source sample lie under the interior
    of at least one overlapping window while leaving the established
    rectangular frame unchanged.
    """

    match law:
        case "rectangular_v1":
            return 0
        case "sqrt_hann_periodic_v1":
            return 1 - length
        case unsupported:
            raise TypeError(f"unsupported chirplet window law {unsupported!r}")


def _gather_packed_windows(
    sample_values: torch.Tensor,
    support: AudioChirpletWindowSupport,
) -> torch.Tensor:
    """Gather PCM only after the complete source-window support is compiled."""

    return _gather_packed_window_positions(
        sample_values,
        support,
        torch.arange(
            support.window_documents.shape[0],
            dtype=torch.int64,
            device=support.window_documents.device,
        ),
    )


def _gather_packed_window_positions(
    sample_values: torch.Tensor,
    support: AudioChirpletWindowSupport,
    window_positions: torch.Tensor,
) -> torch.Tensor:
    """Gather selected windows from an already-materialized complete pack."""

    gathered = sample_values.index_select(
        0,
        support.source_positions.index_select(
            0,
            window_positions,
        ).reshape(-1),
    ).view(
        window_positions.shape[0],
        support.length,
        sample_values.shape[1],
    )
    return torch.where(
        support.source_live.index_select(0, window_positions)[..., None],
        gathered,
        torch.zeros_like(gathered),
    )


def audio_chirplet_rate_assignment_phases(
    sample_ids: torch.Tensor,
    rate_count: int,
) -> torch.Tensor:
    """Derive each document's unsigned rate-population phase."""

    return unsigned_remainder(
        mix_uint64(sample_ids),
        torch.full_like(sample_ids, rate_count),
    )


def _frame_lattice(config: AudioChirpletConfig) -> tuple[int, int, int]:
    root_epoch_samples = max(config.window_lengths)
    common_time_quantum = reduce(
        math.gcd,
        config.window_lengths + config.hop_lengths,
    )
    root_time_extent = audio_chirplet_root_time_extent(
        root_epoch_samples,
        common_time_quantum,
    )
    return root_epoch_samples, common_time_quantum, root_time_extent


def _compile_complete_frame_structure(
    geometry: PackedSampledFieldGeometry,
    sample_ids: torch.Tensor,
    config: AudioChirpletConfig,
) -> _AudioCompleteFrameStructure:
    """Compile frame-wide operands without reading PCM."""

    root_epoch_samples, common_time_quantum, root_time_extent = _frame_lattice(
        config
    )
    return _AudioCompleteFrameStructure(
        geometry=geometry,
        runtime_scalar_counts=(
            geometry.runtime_scalar_counts.to(torch.int64) * 2
        ),
        assignment_phases=audio_chirplet_rate_assignment_phases(
            sample_ids,
            len(config.chirp_rates_hz_per_second),
        ),
        root_epoch_samples=root_epoch_samples,
        common_time_quantum=common_time_quantum,
        root_time_extent=root_time_extent,
    )


def compile_audio_complete_frame_analysis_plan(
    geometry: PackedSampledFieldGeometry,
    sample_ids: torch.Tensor,
    config: AudioChirpletConfig,
) -> AudioCompleteFrameAnalysisPlan:
    """Compile generic explicit rows and audio value operands without PCM."""

    structure = _compile_complete_frame_structure(geometry, sample_ids, config)
    window_structures = tuple(
        compile_audio_chirplet_window_pyramid_structure(
            window,
            root_epoch_samples=structure.root_epoch_samples,
            common_time_quantum=structure.common_time_quantum,
        )
        for window_family, (length, hop) in enumerate(
            zip(config.window_lengths, config.hop_lengths)
        )
        for window in (
            compile_audio_chirplet_window_support(
                structure.geometry,
                structure.assignment_phases,
                window_family=window_family,
                length=length,
                hop=hop,
                first_window_start=_first_window_start(
                    length,
                    config.window_law,
                ),
                window_law_identifier=_window_law_identifier(
                    config.window_law,
                ),
                rate_count=len(config.chirp_rates_hz_per_second),
                root_epoch_samples=structure.root_epoch_samples,
                common_time_quantum=structure.common_time_quantum,
            ),
        )
    )
    address_parts: list[torch.Tensor] = []
    coordinate_parts: list[torch.Tensor] = []
    epoch_parts: list[torch.Tensor] = []
    stage_parts: list[torch.Tensor] = []
    document_parts: list[torch.Tensor] = []
    generators: list[AudioChirpletFrameGenerator] = []
    generator_row_counts: list[int] = []
    generator_document_counts: list[int] = []
    document_count = geometry.domain_extents.shape[0]
    for document in range(document_count):
        document_generator_count = 0
        for window_structure_position, pyramid in enumerate(window_structures):
            window = pyramid.support
            generator_begin = int(
                pyramid.generator_document_offsets[document]
            )
            generator_end = int(
                pyramid.generator_document_offsets[document + 1]
            )
            slot_base = 0
            for window_generator_position in range(
                generator_begin,
                generator_end,
            ):
                generator = pyramid.generators[window_generator_position]
                generators.append(
                    AudioChirpletFrameGenerator(
                        document,
                        window_structure_position,
                        window_generator_position,
                    )
                )
                generator_row_counts.append(
                    sum(
                        emission.coordinates.shape[0]
                        for emission in generator.pyramid.emissions
                    )
                )
                document_generator_count += 1
                representative_rate = window.assigned_rate_indices.index_select(
                    0,
                    generator.coefficient_positions[:1],
                )
                for emission in generator.pyramid.emissions:
                    stage = emission.stage
                    coordinates = emission.coordinates
                    time_column = coordinates[:, 0]
                    frequency_column = coordinates[:, 1]
                    match stage > pyramid.engaged_time_width:
                        case True:
                            time_column = torch.bitwise_right_shift(
                                generator.local_times.index_select(
                                    0,
                                    time_column - generator.time_offset,
                                ),
                                pyramid.declared_time_width - stage,
                            )
                        case False:
                            pass
                    match stage > pyramid.engaged_frequency_width:
                        case True:
                            frequency_column = torch.bitwise_left_shift(
                                frequency_column,
                                stage - pyramid.engaged_frequency_width,
                            )
                        case False:
                            pass
                    node_count = coordinates.shape[0]
                    device = coordinates.device
                    address_parts.append(
                        torch.stack(
                            (
                                torch.full(
                                    (node_count,),
                                    window.window_family,
                                    dtype=torch.int64,
                                    device=device,
                                ),
                                slot_base
                                + torch.arange(
                                    node_count,
                                    dtype=torch.int64,
                                    device=device,
                                ),
                                frequency_column,
                                representative_rate.expand(node_count),
                            ),
                            dim=1,
                        )
                    )
                    coordinate_parts.append(
                        torch.stack((time_column, frequency_column), dim=1)
                    )
                    epoch_parts.append(
                        torch.full(
                            (node_count,),
                            generator.root_epoch,
                            dtype=torch.int64,
                            device=device,
                        )
                    )
                    stage_parts.append(
                        coordinates.new_full((node_count,), stage)
                    )
                    document_parts.append(
                        torch.full(
                            (node_count,),
                            document,
                            dtype=torch.int64,
                            device=device,
                        )
                    )
                    slot_base += node_count
        generator_document_counts.append(document_generator_count)

    addresses = torch.cat(address_parts)
    refinement_coordinates = torch.cat(coordinate_parts)
    root_epochs_by_row = torch.cat(epoch_parts)
    refinement_stages = torch.cat(stage_parts)
    document_ids = torch.cat(document_parts)
    unique_roots, inverse = torch.unique(
        torch.stack((document_ids, root_epochs_by_row), dim=1),
        dim=0,
        sorted=True,
        return_inverse=True,
    )
    root_order = lexicographic_relation_order(unique_roots)
    old_to_new = source_order_values(
        torch.arange(
            root_order.shape[0],
            dtype=torch.int64,
            device=root_order.device,
        ),
        root_order,
    )
    ordered_roots = unique_roots.index_select(0, root_order)
    root_documents = ordered_roots[:, 0]
    root_epochs = ordered_roots[:, 1]
    root_offsets = exclusive_prefix_offsets(
        torch.bincount(root_documents, minlength=document_count)
    )
    root_spans = PackedCausalRootSpans(
        temporal_precedence_key_values=(
            (root_epochs + 1) * structure.root_epoch_samples
        ),
        temporal_precedence_key_offsets=torch.arange(
            root_epochs.shape[0] + 1,
            dtype=torch.int64,
            device=root_epochs.device,
        ),
        source_root_ordinals=root_epochs,
        document_ids=root_documents,
        document_offsets=root_offsets,
    )
    document_offsets = exclusive_prefix_offsets(
        torch.bincount(document_ids, minlength=document_count)
    )
    coefficients = ExplicitCoefficientDocumentLayout(
        addresses=addresses,
        refinement_coordinate_values=refinement_coordinates.reshape(-1),
        refinement_coordinate_offsets=torch.arange(
            0,
            refinement_coordinates.numel() + 1,
            refinement_coordinates.shape[1],
            dtype=torch.int64,
            device=refinement_coordinates.device,
        ),
        root_span_positions=old_to_new.index_select(0, inverse),
        refinement_stages=refinement_stages,
        document_offsets=document_offsets,
        runtime_scalar_counts=structure.runtime_scalar_counts,
        address_column_counts=torch.full(
            (document_count,),
            SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_ADDRESS_COLUMN_COUNT,
            dtype=torch.int64,
            device=addresses.device,
        ),
    )
    generator_document_offsets = exclusive_prefix_offsets(
        torch.tensor(
            generator_document_counts,
            dtype=torch.int64,
            device=addresses.device,
        )
    )
    generator_row_offsets = exclusive_prefix_offsets(
        torch.tensor(
            generator_row_counts,
            dtype=torch.int64,
            device=addresses.device,
        )
    )
    complete_layout_topology_sha256 = canonical_immutable_tensor_product_sha256(
        (
            AUDIO_CHIRPLET_FRAME_FUNCTIONAL_VERSION,
            config,
            geometry,
            sample_ids,
        )
    )
    return AudioCompleteFrameAnalysisPlan(
        structure=structure,
        coefficients=coefficients,
        root_spans=root_spans,
        window_structures=window_structures,
        generators=tuple(generators),
        generator_document_offsets=generator_document_offsets,
        generator_row_offsets=generator_row_offsets,
        complete_layout_topology_sha256=complete_layout_topology_sha256,
    )


def materialize_audio_complete_frame_values(
    sample_values: torch.Tensor,
    sample_rate: int,
    config: AudioChirpletConfig,
    plan: AudioCompleteFrameAnalysisPlan,
) -> tuple[torch.Tensor, ...]:
    """Materialize values in the plan's document-major generator row order."""

    configured_rates = torch.tensor(
        config.chirp_rates_hz_per_second,
        dtype=torch.float32,
        device=sample_values.device,
    )
    family_coefficients = []
    for structure in plan.window_structures:
        window = structure.support
        gathered = _gather_packed_windows(sample_values, window)
        window_values = audio_chirplet_window_values(
            window.length,
            window.window_law_identifier,
            device=sample_values.device,
        )
        demodulations = audio_chirplet_demodulations(
            window.length,
            configured_rates.index_select(
                0,
                window.assigned_rate_indices,
            ),
            sample_rate,
            device=sample_values.device,
        )
        family_coefficients.append(
            torch.fft.fft(
                gathered.to(torch.complex64)
                * window_values[None, :, None]
                * demodulations[:, :, None],
                dim=1,
                norm="ortho",
            )
        )

    document_values: list[torch.Tensor] = []
    document_count = plan.coefficients.document_offsets.shape[0] - 1
    for document in range(document_count):
        value_parts: list[torch.Tensor] = []
        for coefficients, structure in zip(
            family_coefficients,
            plan.window_structures,
            strict=True,
        ):
            pyramid = structure
            generator_begin = int(
                pyramid.generator_document_offsets[document]
            )
            generator_end = int(
                pyramid.generator_document_offsets[document + 1]
            )
            for generator in pyramid.generators[
                generator_begin:generator_end
            ]:
                grid = coefficients.index_select(
                    0,
                    generator.coefficient_positions,
                )
                value_parts.extend(
                    torch.view_as_real(values).reshape(
                        values.shape[0],
                        sample_values.shape[1] * 2,
                    )
                    for values in apply_finite_product_pyramid_values(
                        grid,
                        generator.pyramid,
                    )
                )
        document_values.append(torch.cat(value_parts))
    return tuple(document_values)


def audio_chirplet_generator_requests_from_complete_rows(
    plan: AudioCompleteFrameAnalysisPlan,
    serialized_input_row_positions: torch.Tensor,
    serialized_document_offsets: torch.Tensor,
    requested_document_positions: torch.Tensor,
    requested_complete_row_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower stable complete-row identities to source generator coordinates.

    Inputs and both outputs are request-aligned.  Their order is unchanged and
    repeated complete-row identities remain repeated requests.  This operation
    consumes the value-free source swizzle; it neither reads PCM nor constructs
    coefficient values.
    """

    serialized_positions = (
        serialized_document_offsets.index_select(
            0,
            requested_document_positions,
        )
        + requested_complete_row_positions
    )
    source_positions = serialized_input_row_positions.index_select(
        0,
        serialized_positions,
    )
    generator_positions = torch.searchsorted(
        plan.generator_row_offsets[1:],
        source_positions,
        right=True,
    )
    return (
        generator_positions
        - plan.generator_document_offsets.index_select(
            0,
            requested_document_positions,
        ),
        source_positions
        - plan.generator_row_offsets.index_select(
            0,
            generator_positions,
        ),
    )


def compile_audio_chirplet_requested_analysis_plan(
    plan: AudioCompleteFrameAnalysisPlan,
    document_source_sample_starts: torch.Tensor,
    requested_document_positions: torch.Tensor,
    requested_document_generator_positions: torch.Tensor,
    requested_generator_row_positions: torch.Tensor,
) -> AudioChirpletRequestedAnalysisPlan:
    """Compile exact coefficient requests into source PCM positions.

    Requests are document-local generator and generator-row coordinates from
    the canonical value-free plan.  Repeated coordinates produce repeated
    coefficient requests. The returned source positions name rows of the
    immutable PCM corpus blob, not positions in an already-materialized clip.
    Zero-extension positions are absent from the acquisition request.

    The finite-product exact-dual relation is compiled once here and carried
    intact into value materialization. No complete pyramid support matrix,
    complete coefficient tensor, or PCM value is formed.
    """

    requested_generator_positions = (
        plan.generator_document_offsets.index_select(
            0,
            requested_document_positions,
        )
        + requested_document_generator_positions
    )
    generator_requests: list[AudioChirpletRequestedGeneratorAnalysis] = []
    source_position_parts: list[torch.Tensor] = []
    source_value_cursor = 0
    for generator_position in range(len(plan.generators)):
        output_request_positions = torch.nonzero(
            requested_generator_positions.eq(generator_position)
        ).flatten()
        match output_request_positions.shape[0]:
            case 0:
                continue
            case _:
                pass
        descriptor = plan.generators[generator_position]
        structure = plan.window_structures[
            descriptor.window_structure_position
        ]
        support = structure.support
        generator = structure.generators[
            descriptor.window_generator_position
        ]
        generator_row_positions = requested_generator_row_positions.index_select(
            0,
            output_request_positions,
        )
        pyramid_relation = compile_finite_product_pyramid_requested_values(
            generator.pyramid,
            generator_row_positions,
            1,
        )
        local_window_positions = torch.div(
            pyramid_relation.required_root_positions,
            support.length,
            rounding_mode="floor",
        )
        requested_local_windows = torch.unique(
            local_window_positions,
            sorted=True,
        )
        window_positions = generator.coefficient_positions.index_select(
            0,
            requested_local_windows,
        )
        window_live = support.source_live.index_select(
            0,
            window_positions,
        ).reshape(-1)
        window_live_positions = torch.nonzero(window_live).flatten()
        local_samples = support.local_samples.index_select(
            0,
            window_positions,
        ).reshape(-1)
        source_sample_positions = (
            document_source_sample_starts[descriptor.document_position]
            + local_samples.index_select(0, window_live_positions)
        )
        source_value_end = (
            source_value_cursor + source_sample_positions.shape[0]
        )
        source_position_parts.append(source_sample_positions)
        generator_requests.append(
            AudioChirpletRequestedGeneratorAnalysis(
                generator_position=generator_position,
                output_request_positions=output_request_positions,
                pyramid_relation=pyramid_relation,
                window_positions=window_positions,
                window_live_positions=window_live_positions,
                root_window_positions=torch.searchsorted(
                    requested_local_windows,
                    local_window_positions,
                ),
                root_frequencies=torch.remainder(
                    pyramid_relation.required_root_positions,
                    support.length,
                ),
                source_value_begin=source_value_cursor,
                source_value_end=source_value_end,
            )
        )
        source_value_cursor = source_value_end
    match source_position_parts:
        case []:
            source_sample_positions = requested_generator_row_positions.new_empty(
                0
            )
        case _:
            source_sample_positions = torch.cat(source_position_parts)
    return AudioChirpletRequestedAnalysisPlan(
        source_sample_positions=source_sample_positions,
        generators=tuple(generator_requests),
        request_count=requested_generator_row_positions.shape[0],
    )


def _materialize_audio_chirplet_generator_values(
    packed_source_values: torch.Tensor,
    source_value_alignment: torch.Tensor,
    sample_rate: int,
    config: AudioChirpletConfig,
    plan: AudioCompleteFrameAnalysisPlan,
    request: AudioChirpletRequestedGeneratorAnalysis,
) -> torch.Tensor:
    descriptor = plan.generators[request.generator_position]
    structure = plan.window_structures[
        descriptor.window_structure_position
    ]
    support = structure.support
    gathered = packed_source_values.new_zeros(
        request.window_positions.shape[0] * support.length,
        packed_source_values.shape[1],
    )
    gathered.index_copy_(
        0,
        request.window_live_positions,
        packed_source_values.index_select(
            0,
            source_value_alignment[
                request.source_value_begin : request.source_value_end
            ],
        ),
    )
    gathered = gathered.view(
        request.window_positions.shape[0],
        support.length,
        packed_source_values.shape[1],
    )
    configured_rates = torch.tensor(
        config.chirp_rates_hz_per_second,
        dtype=torch.float32,
        device=packed_source_values.device,
    )
    window_values = audio_chirplet_window_values(
        support.length,
        support.window_law_identifier,
        device=packed_source_values.device,
    )
    demodulations = audio_chirplet_demodulations(
        support.length,
        configured_rates.index_select(
            0,
            support.assigned_rate_indices.index_select(
                0,
                request.window_positions,
            ),
        ),
        sample_rate,
        device=packed_source_values.device,
    )
    window_spectra = torch.fft.fft(
        gathered.to(torch.complex64)
        * window_values[None, :, None]
        * demodulations[:, :, None],
        dim=1,
        norm="ortho",
    )
    root_values = window_spectra[
        request.root_window_positions,
        request.root_frequencies,
    ][:, None, :]
    return apply_finite_product_pyramid_requested_values(
        root_values,
        request.pyramid_relation,
    )


def materialize_audio_chirplet_requested_generator_rows(
    packed_source_values: torch.Tensor,
    source_value_alignment: torch.Tensor,
    sample_rate: int,
    config: AudioChirpletConfig,
    plan: AudioCompleteFrameAnalysisPlan,
    request_plan: AudioChirpletRequestedAnalysisPlan,
) -> torch.Tensor:
    """Analyze only the pre-read request plan and return request-order rows.

    ``packed_source_values`` and ``source_value_alignment`` are the direct
    result of the dataset service's position-row acquisition over
    ``request_plan.source_sample_positions``. Only requested source windows
    are transformed and only the request-local finite-product exact dual is
    reduced. Duplicate coefficient requests and caller order are preserved.

    This primitive does not compute ``support_rms``: the current support law is
    defined over the complete coefficient population and must arrive through a
    separate compact source authority before central pre-read selection can
    use it. Likewise, the target-relative Opus telescope still needs complete
    analysis. Uniform or frozen-external PDFs can use this selective path.
    """

    selected = packed_source_values.new_empty(
        request_plan.request_count,
        packed_source_values.shape[1] * 2,
    )
    for request in request_plan.generators:
        selected.index_copy_(
            0,
            request.output_request_positions,
            _materialize_audio_chirplet_generator_values(
                packed_source_values,
                source_value_alignment,
                sample_rate,
                config,
                plan,
                request,
            ),
        )
    return selected


def _axis_geometry(
    sample_counts: torch.Tensor,
    sample_rate: int,
    maximum_window_length: int,
    common_time_quantum: int,
    root_time_extent: int,
    axis_digit_counts: torch.Tensor,
) -> PackedGeometryPayloadRows:
    document_count = sample_counts.shape[0]
    time_extents = torch.div(
        sample_counts + common_time_quantum - 1,
        common_time_quantum,
        rounding_mode="floor",
    )
    time_axes = stacked_axis_records(
        (
            torch.zeros_like(sample_counts),
            time_extents,
            torch.full_like(sample_counts, root_time_extent),
            torch.zeros_like(sample_counts),
            torch.ones_like(sample_counts),
            torch.full_like(sample_counts, common_time_quantum),
            torch.full_like(sample_counts, sample_rate),
            torch.full_like(sample_counts, ZERO_EXTENSION_BOUNDARY_IDENTIFIER),
            axis_digit_counts[0].expand_as(sample_counts),
        )
    )
    frequency_axes = stacked_axis_records(
        (
            torch.ones_like(sample_counts),
            torch.full_like(sample_counts, maximum_window_length),
            torch.full_like(sample_counts, maximum_window_length),
            -torch.ones_like(sample_counts),
            torch.full_like(sample_counts, 2),
            torch.ones_like(sample_counts),
            torch.full_like(sample_counts, maximum_window_length),
            torch.full_like(
                sample_counts,
                PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER,
            ),
            axis_digit_counts[1].expand_as(sample_counts),
        )
    )
    values = torch.stack((time_axes, frequency_axes), dim=1).reshape(-1, 9)
    return PackedGeometryPayloadRows(
        values=values,
        document_offsets=torch.arange(
            0,
            2 * document_count + 1,
            2,
            dtype=torch.int64,
            device=sample_counts.device,
        ),
    )


def _source_geometry(
    sample_counts: torch.Tensor,
    assignment_phases: torch.Tensor,
    sample_rate: int,
    root_epoch_samples: int,
    common_time_quantum: int,
    window_structures: tuple[AudioChirpletWindowPyramidStructure, ...],
    chirp_rates_hz_per_second: tuple[float, ...],
    device: torch.device,
) -> PackedGeometryPayloadRows:
    document_count = sample_counts.shape[0]
    rate_count = len(chirp_rates_hz_per_second)
    row_width = 8
    header = torch.zeros(row_width, dtype=torch.int64, device=device)
    header[:] = header.new_tensor(
        (
            SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
            root_epoch_samples,
            common_time_quantum,
            sample_rate,
            len(window_structures),
            rate_count,
            0,
            0,
        )
    )
    family_parts: list[torch.Tensor] = []
    for structure in window_structures:
        support = structure.support
        family_parts.append(
            header.new_tensor(
                (
                    CHIRPLET_WINDOW_FAMILY_RECORD,
                    support.window_family,
                    support.length,
                    support.hop,
                    support.window_law_identifier,
                    support.first_window_start,
                    0,
                    0,
                )
            )
        )
    rate_parts: list[torch.Tensor] = []
    for rate_index, chirp_rate in enumerate(chirp_rates_hz_per_second):
        rate_parts.append(
            header.new_tensor(
                (
                    CHIRPLET_RATE_RECORD,
                    rate_index,
                    round(chirp_rate * (1 << 16)),
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            )
        )
    boundary = header.new_tensor(
        (
            CHIRPLET_BOUNDARY_RECORD,
            ZERO_EXTENSION_BOUNDARY_IDENTIFIER,
            PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER,
            0,
            0,
            0,
            0,
            0,
        )
    )
    epoch_buffer = header.new_tensor(
        (
            CHIRPLET_CAUSAL_EPOCH_BUFFER_RECORD,
            root_epoch_samples,
            -1,
            1,
            root_epoch_samples,
            0,
            0,
            0,
        )
    )
    rate_assignment = header.new_tensor(
        (
            CHIRPLET_RATE_ASSIGNMENT_RECORD,
            SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER,
            0,
            0,
            0,
            0,
            0,
            0,
        )
    )
    common_rows = torch.stack(
        (*family_parts, *rate_parts, boundary, epoch_buffer, rate_assignment)
    )
    row_count = common_rows.shape[0] + 1
    document_headers = header[None].repeat(document_count, 1)
    document_headers[:, 6] = sample_counts
    document_headers[:, 7] = assignment_phases
    values = torch.cat(
        tuple(
            torch.cat((document_headers[document : document + 1], common_rows))
            for document in range(document_count)
        )
    )
    return PackedGeometryPayloadRows(
        values=values,
        document_offsets=torch.arange(
            0,
            document_count * row_count + 1,
            row_count,
            dtype=torch.int64,
            device=device,
        ),
    )


def analyze_audio_chirplet_complete_frame(
    clips: PackedAudioClips,
    config: AudioChirpletConfig,
    plan: AudioCompleteFrameAnalysisPlan,
    *,
    descriptor_width: int,
) -> AnalyzedAudioChirpletDocuments:
    """Materialize one already-compiled exact complete-frame plan."""

    match (
        config.window_law,
        config.boundary_law,
        config.support_rms_law,
        config.chirp_rate_assignment_law,
    ):
        case (
            ("rectangular_v1" | "sqrt_hann_periodic_v1"),
            "zero_extension_v1",
            "document_coefficient_row_l2_rms_v1",
            "sample_identity_phase_window_round_robin_v1",
        ):
            pass
        case unsupported:
            raise TypeError(
                f"unsupported complete chirplet-frame functional {unsupported!r}"
            )

    structure = plan.structure
    sample_counts = structure.geometry.domain_extents[:, 0]
    document_count = sample_counts.shape[0]
    root_epoch_samples = structure.root_epoch_samples
    common_time_quantum = structure.common_time_quantum
    root_time_extent = structure.root_time_extent
    selected_schedule = dyadic_product_schedule(
        torch.tensor(
            (root_time_extent, root_epoch_samples),
            dtype=torch.int64,
            device=plan.coefficients.addresses.device,
        ),
        1,
    )
    refinement_event_rows = refinement_schedule_event_rows(selected_schedule)
    refinement_event_count = refinement_event_rows.shape[0]
    refinement_stage_count = selected_schedule.stage_event_offsets.shape[0] - 1
    refinement_stage_counts = torch.full(
        (document_count,),
        refinement_stage_count,
        dtype=torch.int64,
        device=plan.coefficients.addresses.device,
    )
    axis_digit_counts = torch.bincount(
        selected_schedule.stage_event_axis_ids,
        minlength=2,
    )
    refinement_schedule = PackedGeometryPayloadRows(
        values=refinement_event_rows.repeat(document_count, 1),
        document_offsets=torch.arange(
            0,
            document_count * refinement_event_count + 1,
            refinement_event_count,
            dtype=torch.int64,
            device=plan.coefficients.addresses.device,
        ),
    )
    geometry_layout = TaskBasisGeometryLayout(
        temporal_axis_counts=torch.ones(
            document_count,
            dtype=torch.int64,
            device=plan.coefficients.addresses.device,
        ),
        axis_geometry=_axis_geometry(
            sample_counts,
            clips.sample_rate,
            root_epoch_samples,
            common_time_quantum,
            root_time_extent,
            axis_digit_counts,
        ),
        refinement_stage_counts=refinement_stage_counts,
        refinement_schedule=refinement_schedule,
        source_geometry=_source_geometry(
            sample_counts,
            structure.assignment_phases,
            clips.sample_rate,
            root_epoch_samples,
            common_time_quantum,
            plan.window_structures,
            config.chirp_rates_hz_per_second,
            plan.coefficients.addresses.device,
        ),
        descriptor_width=descriptor_width,
    )
    prepared_layout = lower_declared_document_layout(
        plan.coefficients,
        plan.root_spans,
        geometry_layout,
    )
    complete_layout = complete_task_basis_document_layout(
        prepared_layout,
        torch.zeros(
            prepared_layout.rows.document_ids.shape[0],
            dtype=torch.bool,
            device=prepared_layout.rows.document_ids.device,
        ),
    )
    generator_document_values = materialize_audio_complete_frame_values(
        clips.samples.values,
        clips.sample_rate,
        config,
        plan,
    )
    generator_document_ids = packed_owner_ids(
        plan.coefficients.document_offsets
    )
    row_energy = torch.cat(
        tuple(
            live_row_energy(
                values,
                plan.coefficients.runtime_scalar_counts[document].expand(
                    values.shape[0]
                ),
            )
            for document, values in enumerate(generator_document_values)
        )
    )
    analysis_counts = plan.coefficients.document_offsets.diff()
    support_rms = document_coefficient_row_l2_rms(
        row_energy,
        generator_document_ids,
        document_count,
        analysis_counts,
    )
    prepared = materialize_prepared_source_documents(
        prepared_layout,
        generator_document_values,
        support_rms_log2_q16(support_rms),
    )
    complete = complete_task_basis_documents(
        prepared,
        complete_layout,
        support_rms,
    )
    return AnalyzedAudioChirpletDocuments(
        complete=complete,
        generator_to_serialized_row_positions=(
            source_order_values(
                torch.arange(
                    prepared_layout.serialized_input_row_positions.shape[0],
                    dtype=torch.int64,
                    device=(
                        prepared_layout.serialized_input_row_positions.device
                    ),
                ),
                prepared_layout.serialized_input_row_positions,
            )
        ),
        complete_layout_topology_sha256=(
            plan.complete_layout_topology_sha256
        ),
    )


__all__ = [
    "AUDIO_CHIRPLET_FRAME_FUNCTIONAL_VERSION",
    "AnalyzedAudioChirpletDocuments",
    "AudioChirpletFrameGenerator",
    "AudioChirpletRequestedAnalysisPlan",
    "AudioChirpletRequestedGeneratorAnalysis",
    "AudioCompleteFrameAnalysisPlan",
    "analyze_audio_chirplet_complete_frame",
    "audio_chirplet_coefficient_document_authority",
    "audio_chirplet_generator_requests_from_complete_rows",
    "audio_chirplet_rate_assignment_phases",
    "compile_audio_chirplet_requested_analysis_plan",
    "compile_audio_complete_frame_analysis_plan",
    "materialize_audio_complete_frame_values",
    "materialize_audio_chirplet_requested_generator_rows",
]
