"""Source-assigned multi-window chirplet analysis over ragged audio."""

from __future__ import annotations

from bisect import bisect_left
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
    SOURCE_ASSIGNED_COMPLEX_CHIRPLET_FRAME_RECORD,
    audio_chirplet_demodulations,
    audio_chirplet_window_values,
)
from .header import (
    CompleteTaskBasisDocumentLayout,
    CompactFiniteProductChirpletStructure,
    CompactFiniteProductCoefficientEmission,
    GeneratorGroup,
    FiniteProductPyramidStructure,
    FiniteProductPyramidRequestedValueRelation,
    FiniteProductWindowGeneratorReference,
    PackedCausalRootSpans,
    PackedFiniteProductWindowPyramidStructure,
    PackedFiniteProductWindowSupport,
    PackedGeometryPayloadRows,
    PackedCompactFiniteProductTaskBasisLayout,
    PackedSampledFieldGeometry,
    TaskBasisGeometryLayout,
    apply_finite_product_pyramid_requested_values,
    apply_finite_product_pyramid_values,
    audio_chirplet_root_time_extent,
    compile_audio_chirplet_window_pyramid_structure,
    compile_audio_chirplet_window_support,
    compile_finite_product_pyramid_requested_values,
    compile_compact_finite_product_emission_layout,
    complete_task_basis_document_layout,
    dyadic_product_schedule,
    exclusive_prefix_offsets,
    lower_declared_document_layout,
    materialize_compact_finite_product_complete_rows,
    mix_uint64,
    refinement_schedule_event_rows,
    stacked_axis_records,
    unsigned_remainder,
)


ZERO_EXTENSION_BOUNDARY_IDENTIFIER = 1
PERIODIC_FREQUENCY_BOUNDARY_IDENTIFIER = 2
SAMPLE_IDENTITY_PHASE_WINDOW_ROUND_ROBIN_IDENTIFIER = 1


class _AudioCompleteFrameStructure(NamedTuple):
    """Frame-wide PCM-independent geometry and assignment operands."""

    geometry: PackedSampledFieldGeometry
    runtime_scalar_counts: torch.Tensor
    assignment_phases: torch.Tensor
    root_epoch_samples: int
    common_time_quantum: int
    root_time_extent: int


class AudioChirpletWindowAnalysisAuthority(NamedTuple):
    """Source-owned window operands retained after shared row lowering.

    Overlapping variable-length support, hop, window law, and PCM alignment
    define audio acquisition.  This product owns no coefficient layout,
    serialization, selection, or model operand; those live in the shared
    finite-product task-basis relation.
    """

    structure: _AudioCompleteFrameStructure
    window_structures: tuple[PackedFiniteProductWindowPyramidStructure, ...]
    generators: tuple[FiniteProductWindowGeneratorReference, ...]
    generator_row_offsets: torch.Tensor


class _AudioCompleteFrameCompilation(NamedTuple):
    """Transient source operands consumed exactly once by shared lowering."""

    analysis: AudioChirpletWindowAnalysisAuthority
    compact: CompactFiniteProductChirpletStructure


class AudioChirpletPCMGeneratorRequest(NamedTuple):
    """One source-owned window request and its exact PCM support."""

    generator_position: int
    output_request_positions: torch.Tensor
    pyramid_relation: FiniteProductPyramidRequestedValueRelation
    window_positions: torch.Tensor
    window_live_positions: torch.Tensor
    root_window_positions: torch.Tensor
    root_frequencies: torch.Tensor
    source_value_begin: int
    source_value_end: int


class AudioChirpletPCMRequest(NamedTuple):
    """Packed immutable-corpus positions for one finite-product row request.

    This product ends at PCM acquisition: it maps requested shared rows to the
    exact overlapping source windows needed for their FFT values.  It is not a
    second coefficient request or layout authority.
    """

    source_sample_positions: torch.Tensor
    generators: tuple[AudioChirpletPCMGeneratorRequest, ...]
    request_count: int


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


def _audio_chirplet_window_spectra(
    source_values: torch.Tensor,
    source_value_positions: torch.Tensor,
    support: PackedFiniteProductWindowSupport,
    window_positions: torch.Tensor,
    window_live_positions: torch.Tensor,
    configured_rates: torch.Tensor,
    sample_rate: int,
) -> torch.Tensor:
    """Gather selected PCM support and apply the one chirplet FFT law."""

    gathered = source_values.new_zeros(
        window_positions.shape[0] * support.length,
        source_values.shape[1],
    )
    gathered.index_copy_(
        0,
        window_live_positions,
        source_values.index_select(0, source_value_positions),
    )
    gathered = gathered.view(
        window_positions.shape[0],
        support.length,
        source_values.shape[1],
    )
    window_values = audio_chirplet_window_values(
        support.length,
        support.window_law_identifier,
        device=source_values.device,
    )
    demodulations = audio_chirplet_demodulations(
        support.length,
        configured_rates.index_select(
            0,
            support.assigned_rate_indices.index_select(
                0,
                window_positions,
            ),
        ),
        sample_rate,
        device=source_values.device,
    )
    return torch.fft.fft(
        gathered.to(torch.complex64)
        * window_values[None, :, None]
        * demodulations[:, :, None],
        dim=1,
        norm="ortho",
    )


def _audio_chirplet_pyramid_rows(
    root_values: torch.Tensor,
    reduction: (
        FiniteProductPyramidStructure
        | FiniteProductPyramidRequestedValueRelation
    ),
) -> torch.Tensor:
    """Apply the complete or request-local view of one finite pyramid."""

    match reduction:
        case FiniteProductPyramidStructure():
            return torch.cat(
                tuple(
                    torch.view_as_real(values).reshape(
                        values.shape[0],
                        root_values.shape[-1] * 2,
                    )
                    for values in apply_finite_product_pyramid_values(
                        root_values,
                        reduction,
                    )
                )
            )
        case FiniteProductPyramidRequestedValueRelation():
            return apply_finite_product_pyramid_requested_values(
                root_values,
                reduction,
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


def compile_audio_chirplet_window_analysis_authority(
    geometry: PackedSampledFieldGeometry,
    sample_ids: torch.Tensor,
    config: AudioChirpletConfig,
) -> _AudioCompleteFrameCompilation:
    """Compile compact shared emissions and audio value operands without PCM."""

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
    emissions: list[CompactFiniteProductCoefficientEmission] = []
    generator_emission_begins: list[int] = []
    generator_complete_row_origins: list[int] = []
    generator_node_address_origins: list[int] = []
    generator_local_positions: list[int] = []
    generator_pyramids: list[FiniteProductPyramidStructure] = []
    generators: list[FiniteProductWindowGeneratorReference] = []
    generator_documents: list[int] = []
    generator_epochs: list[int] = []
    generator_row_counts: list[int] = []
    document_count = geometry.domain_extents.shape[0]
    selected_schedule = dyadic_product_schedule(
        torch.tensor(
            (structure.root_time_extent, structure.root_epoch_samples),
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        ),
        1,
    )
    axis_digit_counts = torch.bincount(
        selected_schedule.stage_event_axis_ids, minlength=2
    )
    for document in range(document_count):
        document_row_count = 0
        local_generator_position = 0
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
                    FiniteProductWindowGeneratorReference(
                        document,
                        window_structure_position,
                        window_generator_position,
                    )
                )
                generator_documents.append(document)
                generator_epochs.append(generator.root_epoch)
                generator_position = len(generators) - 1
                generator_emission_begins.append(len(emissions))
                generator_complete_row_origins.append(document_row_count)
                generator_node_address_origins.append(slot_base)
                generator_local_positions.append(local_generator_position)
                generator_pyramids.append(generator.pyramid)
                generator_row_origin = 0
                representative_rate = window.assigned_rate_indices.index_select(
                    0,
                    generator.coefficient_positions[:1],
                )
                for emission in generator.pyramid.emissions:
                    stage = emission.stage
                    time_axis, frequency_axis = emission.coordinate_axes
                    match stage > pyramid.engaged_time_width:
                        case True:
                            time_axis = torch.bitwise_right_shift(
                                generator.local_times.index_select(
                                    0,
                                    time_axis - generator.time_offset,
                                ),
                                pyramid.declared_time_width - stage,
                            )
                        case False:
                            pass
                    match stage > pyramid.engaged_frequency_width:
                        case True:
                            frequency_axis = torch.bitwise_left_shift(
                                frequency_axis,
                                stage - pyramid.engaged_frequency_width,
                            )
                        case False:
                            pass
                    coordinate_axes = (time_axis, frequency_axis)
                    node_count = math.prod(
                        axis.shape[0] for axis in coordinate_axes
                    )
                    emissions.append(
                        CompactFiniteProductCoefficientEmission(
                            generator_row_origin=generator_row_origin,
                            node_address_origin=generator_row_origin,
                            stage=stage,
                            axis_digit_counts=axis_digit_counts,
                            coordinate_axes=coordinate_axes,
                            node_address=torch.stack(
                            (
                                representative_rate.new_tensor(
                                    window.window_family
                                ),
                                representative_rate.new_zeros(()),
                                representative_rate.new_zeros(()),
                                representative_rate[0],
                            )
                            ),
                            node_ordinal_address_column=1,
                            coordinate_address_columns=(-1, 2),
                            within_node_address_column=0,
                            within_node_address_extents=torch.empty(
                                0,
                                dtype=torch.int64,
                                device=geometry.domain_extents.device,
                            ),
                            within_node_row_count=1,
                        )
                    )
                    generator_row_origin += node_count
                generator_row_counts.append(generator_row_origin)
                slot_base += generator_row_origin
                document_row_count += generator_row_origin
                local_generator_position += 1
    root_identities = tuple(
        sorted(
            set(
                zip(
                    generator_documents,
                    generator_epochs,
                    strict=True,
                )
            )
        )
    )
    root_documents = torch.tensor(
        tuple(document for document, _epoch in root_identities),
        dtype=torch.int64,
        device=geometry.domain_extents.device,
    )
    root_epochs = torch.tensor(
        tuple(epoch for _document, epoch in root_identities),
        dtype=torch.int64,
        device=geometry.domain_extents.device,
    )
    generator_root_positions = tuple(
        bisect_left(root_identities, identity)
        for identity in zip(
            generator_documents,
            generator_epochs,
            strict=True,
        )
    )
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
    generator_row_offsets = exclusive_prefix_offsets(
        torch.tensor(
            generator_row_counts,
            dtype=torch.int64,
            device=geometry.domain_extents.device,
        )
    )
    analysis = AudioChirpletWindowAnalysisAuthority(
        structure=structure,
        window_structures=window_structures,
        generators=tuple(generators),
        generator_row_offsets=generator_row_offsets,
    )
    document_groups: list[list[GeneratorGroup]] = [
        [] for _ in range(document_count)
    ]
    for generator_position, generator in enumerate(generators):
        emission_begin = generator_emission_begins[generator_position]
        emission_limit = (
            generator_emission_begins[generator_position + 1]
            if generator_position + 1 < len(generators)
            else len(emissions)
        )
        row_count = generator_row_counts[generator_position]
        document = generator_documents[generator_position]
        document_groups[document].append(
            GeneratorGroup(
                document_position=document,
                generator_origin=generator_local_positions[generator_position],
                root_span_origin=generator_root_positions[generator_position],
                root_count=1,
                complete_row_origin=(
                    generator_complete_row_origins[generator_position]
                ),
                row_count_per_root=row_count,
                node_address_origin=(
                    generator_node_address_origins[generator_position]
                ),
                node_count_per_root=row_count,
                emission_begin=emission_begin,
                emission_limit=emission_limit,
                pyramid=generator_pyramids[generator_position],
            )
        )
    return _AudioCompleteFrameCompilation(
        analysis=analysis,
        compact=CompactFiniteProductChirpletStructure(
            analysis_plan=analysis,
            root_spans=root_spans,
            document_groups=tuple(map(tuple, document_groups)),
            emissions=tuple(emissions),
        ),
    )


def compile_audio_chirplet_pcm_request(
    plan: AudioChirpletWindowAnalysisAuthority,
    coefficient_layout: (
        CompleteTaskBasisDocumentLayout
        | PackedCompactFiniteProductTaskBasisLayout
    ),
    document_source_sample_starts: torch.Tensor,
    complete_row_storage_positions: torch.Tensor,
) -> AudioChirpletPCMRequest:
    """Compile stable complete-row positions into exact source PCM positions.

    Explicit-frontier positions cross that layout's sole source swizzle;
    compact positions already name the same immutable source-row ordinal.
    Repeated positions remain repeated coefficient requests. The returned
    source positions name rows of the supplied PCM relation, either an
    immutable corpus blob or a decoded donor pack; zero-extension positions
    are absent from acquisition.

    The active generator projection is formed once from the caller's request;
    only those generators compile an exact-dual relation and PCM support. The
    relation is carried intact into value materialization. No complete pyramid
    support matrix, complete coefficient tensor, or PCM value is formed.
    """

    match coefficient_layout:
        case CompleteTaskBasisDocumentLayout() as complete_layout:
            prepared = complete_layout.prepared
            rows = prepared.rows
            storage_positions = complete_row_storage_positions.to(
                dtype=torch.int64, device=rows.addresses.device
            )
            requested_document_positions = rows.document_ids.index_select(
                0, storage_positions
            )
            serialized_positions = (
                rows.document_offsets.index_select(
                    0, requested_document_positions
                )
                + rows.complete_row_positions.index_select(
                    0, storage_positions
                )
            )
            source_positions = prepared.serialized_input_row_positions.index_select(
                0, serialized_positions
            )
        case PackedCompactFiniteProductTaskBasisLayout() as compact_layout:
            source_positions = complete_row_storage_positions.to(
                dtype=torch.int64,
                device=compact_layout.document_row_offsets.device,
            )
        case unsupported:
            raise TypeError(
                f"unsupported audio coefficient layout {unsupported!r}"
            )
    document_source_sample_starts = document_source_sample_starts.to(
        dtype=torch.int64, device=source_positions.device
    )
    requested_generator_positions = torch.searchsorted(
        plan.generator_row_offsets[1:],
        source_positions,
        right=True,
    )
    requested_generator_row_positions = (
        source_positions
        - plan.generator_row_offsets.index_select(
            0,
            requested_generator_positions,
        )
    )
    active_generator_positions, request_generator_positions = torch.unique(
        requested_generator_positions,
        sorted=True,
        return_inverse=True,
    )
    generator_request_counts = torch.bincount(
        request_generator_positions,
        minlength=active_generator_positions.shape[0],
    )
    generator_request_offsets = exclusive_prefix_offsets(
        generator_request_counts
    )
    grouped_request_positions = torch.argsort(
        request_generator_positions,
        stable=True,
    )
    generator_requests: list[AudioChirpletPCMGeneratorRequest] = []
    source_position_parts: list[torch.Tensor] = []
    source_value_cursor = 0
    for active_generator, generator_position in enumerate(
        active_generator_positions.to(device="cpu").tolist()
    ):
        output_request_positions = grouped_request_positions[
            generator_request_offsets[active_generator]:
            generator_request_offsets[active_generator + 1]
        ]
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
            AudioChirpletPCMGeneratorRequest(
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
    return AudioChirpletPCMRequest(
        source_sample_positions=torch.cat(source_position_parts),
        generators=tuple(generator_requests),
        request_count=requested_generator_row_positions.shape[0],
    )


def materialize_audio_chirplet_requested_generator_rows(
    source: tuple[torch.Tensor, torch.Tensor],
    sample_rate: int,
    config: AudioChirpletConfig,
    plan: AudioChirpletWindowAnalysisAuthority,
    request_plan: AudioChirpletPCMRequest,
) -> torch.Tensor:
    """Analyze only the pre-read request plan and return request-order rows.

    ``source`` is the direct result of the dataset service's position-row
    acquisition over ``request_plan.source_sample_positions``. Only requested
    source windows are transformed and only the request-local finite-product
    exact dual is reduced. Duplicate coefficient requests and caller order are
    preserved.

    This primitive does not compute ``support_rms``: the current support law is
    defined over the complete coefficient population and must arrive through a
    separate compact source authority. The Opus telescope is already an
    external plan-aligned PDF and therefore does not enter this target read.
    """

    source_values, source_request_positions = source
    selected = source_values.new_empty(
        request_plan.request_count,
        source_values.shape[1] * 2,
    )
    configured_rates = torch.tensor(
        config.chirp_rates_hz_per_second,
        dtype=torch.float32,
        device=source_values.device,
    )
    for request in request_plan.generators:
        descriptor = plan.generators[request.generator_position]
        support = plan.window_structures[
            descriptor.window_structure_position
        ].support
        window_spectra = _audio_chirplet_window_spectra(
            source_values,
            source_request_positions[
                request.source_value_begin : request.source_value_end
            ],
            support,
            request.window_positions,
            request.window_live_positions,
            configured_rates,
            sample_rate,
        )
        root_values = window_spectra[
            request.root_window_positions,
            request.root_frequencies,
        ][:, None, :]
        selected.index_copy_(
            0,
            request.output_request_positions,
            _audio_chirplet_pyramid_rows(
                root_values,
                request.pyramid_relation,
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
    window_structures: tuple[PackedFiniteProductWindowPyramidStructure, ...],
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


def _audio_task_basis_geometry_layout(
    config: AudioChirpletConfig,
    compilation: _AudioCompleteFrameCompilation,
    *,
    sample_rate: int,
    descriptor_width: int,
) -> TaskBasisGeometryLayout:
    """Compile the literal frame metadata once for either layout extent."""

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

    plan = compilation.analysis
    structure = plan.structure
    sample_counts = structure.geometry.domain_extents[:, 0]
    document_count = sample_counts.shape[0]
    root_epoch_samples = structure.root_epoch_samples
    common_time_quantum = structure.common_time_quantum
    root_time_extent = structure.root_time_extent
    device = structure.geometry.domain_extents.device
    selected_schedule = dyadic_product_schedule(
        torch.tensor(
            (root_time_extent, root_epoch_samples),
            dtype=torch.int64,
            device=device,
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
        device=device,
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
            device=device,
        ),
    )
    return TaskBasisGeometryLayout(
        temporal_axis_counts=torch.ones(
            document_count,
            dtype=torch.int64,
            device=device,
        ),
        axis_geometry=_axis_geometry(
            sample_counts,
            sample_rate,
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
            sample_rate,
            root_epoch_samples,
            common_time_quantum,
            plan.window_structures,
            config.chirp_rates_hz_per_second,
            device,
        ),
        descriptor_width=descriptor_width,
    )


def compile_audio_complete_frame_document_layout(
    config: AudioChirpletConfig,
    compilation: _AudioCompleteFrameCompilation,
    *,
    sample_rate: int,
    descriptor_width: int,
) -> CompleteTaskBasisDocumentLayout:
    """Expand compact audio emissions only for a full-frontier consumer."""

    geometry_layout = _audio_task_basis_geometry_layout(
        config,
        compilation,
        sample_rate=sample_rate,
        descriptor_width=descriptor_width,
    )
    prepared_layout = lower_declared_document_layout(
        materialize_compact_finite_product_complete_rows(
            compilation.analysis.structure.geometry,
            compilation.compact,
        ),
        compilation.compact.root_spans,
        geometry_layout,
    )
    return complete_task_basis_document_layout(
        prepared_layout,
        torch.zeros(
            prepared_layout.rows.document_ids.shape[0],
            dtype=torch.bool,
            device=prepared_layout.rows.document_ids.device,
        ),
    )


def compile_audio_compact_frame_document_layout(
    config: AudioChirpletConfig,
    compilation: _AudioCompleteFrameCompilation,
    *,
    sample_rate: int,
    descriptor_width: int,
) -> PackedCompactFiniteProductTaskBasisLayout:
    """Retain audio emission spans without complete coefficient lowering."""

    return compile_compact_finite_product_emission_layout(
        compilation.compact,
        _audio_task_basis_geometry_layout(
            config,
            compilation,
            sample_rate=sample_rate,
            descriptor_width=descriptor_width,
        ),
        compilation.analysis.structure.runtime_scalar_counts,
    )
__all__ = [
    "AudioChirpletPCMGeneratorRequest",
    "AudioChirpletPCMRequest",
    "AudioChirpletWindowAnalysisAuthority",
    "audio_chirplet_rate_assignment_phases",
    "compile_audio_chirplet_pcm_request",
    "compile_audio_chirplet_window_analysis_authority",
    "compile_audio_complete_frame_document_layout",
    "compile_audio_compact_frame_document_layout",
    "materialize_audio_chirplet_requested_generator_rows",
]
