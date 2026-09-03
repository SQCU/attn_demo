"""Parametric ``R=4,T=2`` pulse-echo chirplet source.

Pulse acquisition owns only its scene-to-receiver functional. The shared
finite-product machinery receives the resulting ``PackedSampledFields`` and
never branches on pulse geometry or source identity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer, literal_real

from .header import (
    CompactFiniteProductLayout,
    FiniteProductStructure,
    FiniteProductChirpletFunctional,
    FiniteProductSourcePlan,
    FiniteProductBlockRequest,
    PackedSampledFields,
    box_muller_normal,
    compile_compact_finite_product_task_basis_document_plan,
    coordinate_uniforms,
    empty_geometry_payload_rows,
    exclusive_prefix_offsets,
    finite_product_chirplet_functional_from_mapping,
    finite_product_acquisition_byte_counts,
    finite_product_byte_phases,
    float_range,
    integer_range,
    mixed_stream_seed,
    packed_owner_ids,
    packed_owner_local_positions,
    packed_sampled_field_geometry,
)
from .parametric_scenegraph import (
    PackedParametricSceneSamples,
    ParametricSceneConfig,
    ParametricSceneSample,
    pack_parametric_scene_samples,
    parametric_scene_config_from_mapping,
    sample_float,
    sample_parametric_scene,
)
from .pulse_echo_triton import render_packed_pulse_echo_traces


PULSE_ECHO_AXIS_COUNT = 4
PULSE_ECHO_TEMPORAL_AXIS_COUNT = 2
PULSE_ECHO_RUNTIME_SCALAR_COUNT = 1


class PulseEchoConfig(NamedTuple):
    """One selected rank-four finite-product chirplet functional."""

    functional: FiniteProductChirpletFunctional


class PulseEchoSource(NamedTuple):
    """Pure device-free scene and pulse acquisition configuration."""

    scene: ParametricSceneConfig
    support_extent_ranges: tuple[
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
    ]
    temporal_root_block_extents: tuple[int, int]
    pulse_interval_seconds_range: tuple[float, float]
    fast_time_sample_interval_seconds_range: tuple[float, float]
    elevation_pitch_range: tuple[float, float]
    azimuth_pitch_range: tuple[float, float]
    range_minimum: float
    range_maximum: float
    carrier_cycles_per_range_unit: float
    transmit_chirp_cycles_per_window: float
    transmit_window_fraction: float
    sensor_rgb_response: tuple[float, float, float]


class PulseEchoSample(NamedTuple):
    """One identity-owned scene plus one ragged pulse acquisition geometry."""

    scene: ParametricSceneSample
    pulse_interval_seconds: float
    fast_time_sample_interval_seconds: float
    elevation_pitch: float
    azimuth_pitch: float


class PackedPulseEchoSourceAuthority(NamedTuple):
    """Packed source operands retained before shared coefficient analysis."""

    scenes: PackedParametricSceneSamples
    elevation_pitches: torch.Tensor
    azimuth_pitches: torch.Tensor
    waveform_offsets: torch.Tensor
    waveforms: torch.Tensor


def pulse_echo_config_from_mapping(
    values: Mapping[str, object],
) -> PulseEchoConfig:
    return PulseEchoConfig(
        finite_product_chirplet_functional_from_mapping(
            values,
            rank=PULSE_ECHO_AXIS_COUNT,
            scope="pulse chirplet",
        )
    )


def _pulse_source_from_mapping(
    values: Mapping[str, object],
) -> PulseEchoSource:
    match values:
        case {
            "case": "pulse_echo_amongus_v1",
            "scene": Mapping() as scene,
            "support_extent_ranges": list() as support_extent_ranges,
            "temporal_root_block_extents": list() as temporal_root_extents,
            "pulse_interval_seconds_range": list() as pulse_interval_range,
            "fast_time_sample_interval_seconds_range": list() as fast_interval_range,
            "elevation_pitch_range": list() as elevation_pitch_range,
            "azimuth_pitch_range": list() as azimuth_pitch_range,
            "range_minimum": range_minimum,
            "range_maximum": range_maximum,
            "carrier_cycles_per_range_unit": carrier_cycles,
            "transmit_chirp_cycles_per_window": transmit_chirp,
            "transmit_window_fraction": transmit_fraction,
            "sensor_rgb_response": list() as sensor_rgb_response,
            **remaining,
        } if not remaining:
            pass
        case unsupported:
            raise TypeError(
                f"unsupported pulse source configuration {unsupported!r}"
            )
    match tuple(integer_range(value) for value in support_extent_ranges):
        case (slow, fast, elevation, azimuth):
            selected_extents = slow, fast, elevation, azimuth
        case unsupported:
            raise TypeError(
                f"pulse support ranges must have rank four: {unsupported!r}"
            )
    match tuple(
        literal_real(value, "pulse sensor RGB response")
        for value in sensor_rgb_response
    ):
        case (float() as red, float() as green, float() as blue):
            selected_response = red, green, blue
        case unsupported:
            raise TypeError(
                "pulse sensor RGB response must have width three: "
                f"{unsupported!r}"
            )
    match tuple(
        literal_integer(value, "pulse temporal root block extent")
        for value in temporal_root_extents
    ):
        case (int() as slow_root_extent, int() as fast_root_extent):
            selected_root_extents = slow_root_extent, fast_root_extent
        case unsupported:
            raise TypeError(
                "pulse temporal root extents must have rank two: "
                f"{unsupported!r}"
            )
    return PulseEchoSource(
        scene=parametric_scene_config_from_mapping(scene),
        support_extent_ranges=selected_extents,
        temporal_root_block_extents=selected_root_extents,
        pulse_interval_seconds_range=float_range(pulse_interval_range),
        fast_time_sample_interval_seconds_range=float_range(fast_interval_range),
        elevation_pitch_range=float_range(elevation_pitch_range),
        azimuth_pitch_range=float_range(azimuth_pitch_range),
        range_minimum=literal_real(range_minimum, "pulse minimum range"),
        range_maximum=literal_real(range_maximum, "pulse maximum range"),
        carrier_cycles_per_range_unit=literal_real(
            carrier_cycles, "pulse carrier cycles per range unit"
        ),
        transmit_chirp_cycles_per_window=literal_real(
            transmit_chirp, "pulse transmit chirp cycles per window"
        ),
        transmit_window_fraction=literal_real(
            transmit_fraction, "pulse transmit window fraction"
        ),
        sensor_rgb_response=selected_response,
    )


def open_pulse_echo_source(
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
) -> PulseEchoSource:
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "procedural_amongus_pulse_echo_v1",
            **remaining,
        } if not remaining:
            return _pulse_source_from_mapping(source_configuration)
        case unsupported:
            raise TypeError(f"unsupported pulse dataset {unsupported!r}")


def _pulse_sample(
    source: PulseEchoSource,
    source_identity: int,
    device: torch.device,
) -> PulseEchoSample:
    scene = sample_parametric_scene(
        source.scene,
        source.support_extent_ranges,
        source_identity,
        device,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(
        mixed_stream_seed(
            scene.source_identity,
            scene.sampling_seed,
            104729,
        )
    )
    return PulseEchoSample(
        scene=scene,
        pulse_interval_seconds=sample_float(
            source.pulse_interval_seconds_range,
            generator,
            device,
        ),
        fast_time_sample_interval_seconds=sample_float(
            source.fast_time_sample_interval_seconds_range,
            generator,
            device,
        ),
        elevation_pitch=sample_float(
            source.elevation_pitch_range,
            generator,
            device,
        ),
        azimuth_pitch=sample_float(
            source.azimuth_pitch_range,
            generator,
            device,
        ),
    )


def _transmit_waveform(
    source: PulseEchoSource,
    fast_time_sample_count: int,
    device: torch.device,
) -> torch.Tensor:
    window_count = max(
        2,
        round(fast_time_sample_count * source.transmit_window_fraction),
    )
    coordinate = torch.linspace(-0.5, 0.5, window_count, device=device)
    envelope = torch.hann_window(
        window_count,
        periodic=False,
        device=device,
    ).sqrt()
    waveform = envelope * torch.cos(
        2.0
        * math.pi
        * source.transmit_chirp_cycles_per_window
        * coordinate.square()
    )
    return waveform / waveform.square().sum().sqrt().clamp_min(
        torch.finfo(torch.float32).tiny
    )


def _packed_receiver_coordinates(
    field_extents: torch.Tensor,
    documents: torch.Tensor,
    field_positions: torch.Tensor,
) -> torch.Tensor:
    """Lower packed C-order rows to ``(pulse, fast, receiver)`` coordinates."""

    extents = field_extents.index_select(0, documents)
    receiver_columns = torch.remainder(field_positions, extents[:, 3])
    remaining = torch.div(
        field_positions,
        extents[:, 3],
        rounding_mode="floor",
    )
    receiver_rows = torch.remainder(remaining, extents[:, 2])
    remaining = torch.div(remaining, extents[:, 2], rounding_mode="floor")
    fast_time = torch.remainder(remaining, extents[:, 1])
    pulses = torch.div(remaining, extents[:, 1], rounding_mode="floor")
    return torch.stack(
        (
            pulses,
            fast_time,
            receiver_rows * extents[:, 3] + receiver_columns,
        ),
        dim=1,
    )


def _pulse_source_evaluation_byte_counts(
    geometry: PackedSampledFieldGeometry,
    coefficient_layout: CompactFiniteProductLayout,
) -> torch.Tensor:
    """Conservatively bound packed trace routing, rendering, and noise."""

    int_bytes = torch.int64.itemsize
    float_bytes = torch.float32.itemsize
    double_bytes = torch.float64.itemsize
    bool_bytes = torch.bool.itemsize
    dense_rows = geometry.document_offsets.diff()
    rows = coefficient_layout.document_row_offsets.diff()
    extents = geometry.domain_extents.to(torch.int64)
    traces = torch.minimum(
        rows,
        extents[:, 0] * extents[:, 2] * extents[:, 3],
    )
    distinct_coordinates = torch.minimum(rows, dense_rows)

    active_documents = rows * int_bytes
    documents = rows * int_bytes
    indexed_extents = rows * extents.shape[1] * int_bytes
    receiver_columns = rows * int_bytes
    receiver_rows = rows * int_bytes
    first_remaining_coordinates = rows * int_bytes
    second_remaining_coordinates = rows * int_bytes
    fast_time_coordinates = rows * int_bytes
    pulse_coordinates = rows * int_bytes
    packed_coordinates = rows * 3 * int_bytes
    document_trace_counts = torch.full_like(rows, int_bytes)
    document_trace_offset_endpoints = torch.full_like(rows, 2 * int_bytes)
    document_receiver_counts = torch.full_like(rows, int_bytes)
    trace_keys = rows * int_bytes
    coordinate_keys = rows * int_bytes
    coordinate_sort_keys = rows * int_bytes
    coordinate_sort_positions = rows * int_bytes
    unique_coordinate_keys = distinct_coordinates * int_bytes
    coordinate_restore_positions = rows * int_bytes
    unique_trace_keys = distinct_coordinates * int_bytes
    distinct_trace_keys = traces * int_bytes
    trace_row_counts = traces * int_bytes
    trace_row_offset_endpoints = traces * 2 * int_bytes
    trace_documents = traces * int_bytes
    local_traces = traces * int_bytes
    trace_receiver_counts = traces * int_bytes
    trace_pulses = traces * int_bytes
    trace_receivers = traces * int_bytes
    requested_fast_times = rows * int_bytes
    source_identities = rows * int_bytes
    sampling_seeds = rows * int_bytes
    noise_coordinates = rows * 3 * int_bytes
    noise_hash_workspace = rows * int_bytes
    dropout_coordinates = rows * 2 * int_bytes
    dropout_hash_workspace = rows * int_bytes

    unique_response = distinct_coordinates * float_bytes
    response = rows * float_bytes
    first_noise_uniforms = rows * float_bytes
    second_noise_uniforms = rows * float_bytes
    uniform_mantissas = rows * double_bytes
    normal_values = rows * float_bytes
    noise_standard_deviations = rows * float_bytes
    noise = rows * float_bytes
    dropout_uniforms = rows * float_bytes
    dropout_probabilities = rows * float_bytes
    receiver_live = rows * bool_bytes
    noisy_response = rows * float_bytes
    returned_response = rows * float_bytes
    return (
        active_documents
        + documents
        + indexed_extents
        + receiver_columns
        + receiver_rows
        + first_remaining_coordinates
        + second_remaining_coordinates
        + fast_time_coordinates
        + pulse_coordinates
        + packed_coordinates
        + document_trace_counts
        + document_trace_offset_endpoints
        + document_receiver_counts
        + trace_keys
        + coordinate_keys
        + coordinate_sort_keys
        + coordinate_sort_positions
        + unique_coordinate_keys
        + coordinate_restore_positions
        + unique_trace_keys
        + distinct_trace_keys
        + trace_row_counts
        + trace_row_offset_endpoints
        + trace_documents
        + local_traces
        + trace_receiver_counts
        + trace_pulses
        + trace_receivers
        + requested_fast_times
        + source_identities
        + sampling_seeds
        + noise_coordinates
        + noise_hash_workspace
        + dropout_coordinates
        + dropout_hash_workspace
        + unique_response
        + response
        + first_noise_uniforms
        + second_noise_uniforms
        + uniform_mantissas
        + normal_values
        + noise_standard_deviations
        + noise
        + dropout_uniforms
        + dropout_probabilities
        + receiver_live
        + noisy_response
        + returned_response
    )


def _packed_pulse_echo_field_positions(
    source: PulseEchoSource,
    authority: PackedPulseEchoSourceAuthority,
    field_extents: torch.Tensor,
    document_offsets: torch.Tensor,
    document_positions: torch.Tensor,
    field_positions: torch.Tensor,
) -> torch.Tensor:
    """Evaluate one packed relation of selected pulse receiver coordinates."""

    positions = field_positions.to(dtype=torch.int64)
    selected_offsets = document_offsets.to(
        dtype=torch.int64,
        device=positions.device,
    )
    selected_document_positions = document_positions.to(
        dtype=torch.int64,
        device=positions.device,
    )
    active_documents = packed_owner_ids(selected_offsets)
    documents = selected_document_positions.index_select(0, active_documents)
    coordinates = _packed_receiver_coordinates(
        field_extents,
        documents,
        positions,
    )
    document_trace_counts = (
        field_extents[:, 0] * field_extents[:, 2] * field_extents[:, 3]
    )
    document_trace_offsets = exclusive_prefix_offsets(document_trace_counts)
    document_receiver_counts = field_extents[:, 2] * field_extents[:, 3]
    trace_keys = (
        document_trace_offsets.index_select(0, documents)
        + coordinates[:, 0]
        * document_receiver_counts.index_select(0, documents)
        + coordinates[:, 2]
    )
    fast_time_capacity = source.support_extent_ranges[1][1]
    coordinate_keys = trace_keys * fast_time_capacity + coordinates[:, 1]
    unique_coordinate_keys, coordinate_restore_positions = torch.unique(
        coordinate_keys,
        sorted=True,
        return_inverse=True,
    )
    unique_trace_keys = torch.div(
        unique_coordinate_keys,
        fast_time_capacity,
        rounding_mode="floor",
    )
    trace_keys, trace_row_counts = torch.unique_consecutive(
        unique_trace_keys,
        return_counts=True,
    )
    trace_row_offsets = exclusive_prefix_offsets(trace_row_counts)
    trace_documents = torch.searchsorted(
        document_trace_offsets[1:],
        trace_keys,
        right=True,
    )
    local_traces = trace_keys - document_trace_offsets.index_select(
        0, trace_documents
    )
    trace_receiver_counts = document_receiver_counts.index_select(
        0, trace_documents
    )
    trace_pulses = torch.div(
        local_traces,
        trace_receiver_counts,
        rounding_mode="floor",
    )
    trace_receivers = torch.remainder(local_traces, trace_receiver_counts)
    unique_response = render_packed_pulse_echo_traces(
        authority.scenes,
        trace_documents,
        trace_pulses,
        trace_receivers,
        trace_row_offsets,
        torch.remainder(unique_coordinate_keys, fast_time_capacity),
        field_extents,
        authority.elevation_pitches,
        authority.azimuth_pitches,
        authority.waveform_offsets,
        authority.waveforms,
        range_minimum=source.range_minimum,
        range_maximum=source.range_maximum,
        carrier_cycles_per_range_unit=source.carrier_cycles_per_range_unit,
        sensor_rgb_response=source.sensor_rgb_response,
        fast_time_capacity=fast_time_capacity,
        voxel_capacity=math.prod(
            extent_range[1] for extent_range in source.scene.volume_extent_ranges
        ),
    )
    response = unique_response.index_select(0, coordinate_restore_positions)
    source_identities = authority.scenes.source_identities.index_select(
        0, documents
    )
    sampling_seeds = authority.scenes.sampling_seeds.index_select(0, documents)
    noise_coordinates = coordinates[:, (0, 2, 1)]
    noise = box_muller_normal(
        coordinate_uniforms(
            source_identities,
            sampling_seeds,
            130363,
            noise_coordinates,
        ),
        coordinate_uniforms(
            source_identities,
            sampling_seeds,
            130364,
            noise_coordinates,
        ),
    ) * authority.scenes.noise_standard_deviations.index_select(0, documents)
    receiver_live = coordinate_uniforms(
        source_identities,
        sampling_seeds,
        130365,
        coordinates[:, (0, 2)],
    ).ge(
        authority.scenes.receiver_dropout_probabilities.index_select(0, documents)
    )
    return (response + noise) * receiver_live


def acquire_requested_pulse_echo_source_values(
    source: PulseEchoSource,
    planned: FiniteProductSourcePlan[
        PackedPulseEchoSourceAuthority,
        FiniteProductStructure,
    ],
    relation: FiniteProductBlockRequest,
    device: torch.device,
) -> PackedSampledFields:
    """Acquire the request's packed block-local pulse positions."""

    values = _packed_pulse_echo_field_positions(
        source,
        planned.source_authority,
        planned.field_geometry.domain_extents,
        relation.geometry.document_offsets,
        relation.document_positions,
        relation.source_domain_ordinals.to(device=device),
    )
    return PackedSampledFields(values[:, None], relation.geometry)


def materialize_pulse_echo_evaluation_sampled_fields(
    source: PulseEchoSource,
    planned: FiniteProductSourcePlan[
        PackedPulseEchoSourceAuthority,
        FiniteProductStructure,
    ],
    device: torch.device,
) -> PackedSampledFields:
    """Acquire the complete field through the same packed source operation."""

    document_positions = torch.arange(
        planned.field_geometry.domain_extents.shape[0],
        dtype=torch.int64,
        device=device,
    )
    documents = packed_owner_ids(planned.field_geometry.document_offsets)
    ordinals = packed_owner_local_positions(
        planned.field_geometry.document_offsets,
        documents,
    )
    values = _packed_pulse_echo_field_positions(
        source,
        planned.source_authority,
        planned.field_geometry.domain_extents,
        planned.field_geometry.document_offsets,
        document_positions,
        ordinals.to(device=device),
    )
    return PackedSampledFields(values[:, None], planned.field_geometry)


def plan_pulse_echo_source(
    source: PulseEchoSource,
    basis: PulseEchoConfig,
    descriptor_width: int,
    sample_ids: Sequence[int],
    device: torch.device,
) -> FiniteProductSourcePlan[
    PackedPulseEchoSourceAuthority,
    FiniteProductStructure,
]:
    """Sample deterministic source authority and compile structure only."""

    samples = tuple(
        _pulse_sample(source, int(value), device) for value in sample_ids
    )
    domain_extents = torch.tensor(
        tuple(sample.scene.support_extents for sample in samples),
        dtype=torch.int64,
        device=device,
    )
    axis_spacings = torch.tensor(
        tuple(
            (
                sample.pulse_interval_seconds,
                sample.fast_time_sample_interval_seconds,
                sample.elevation_pitch,
                sample.azimuth_pitch,
            )
            for sample in samples
        ),
        device=device,
    )
    geometry = packed_sampled_field_geometry(
        domain_extents,
        domain_extents.new_full(
            (domain_extents.shape[0],),
            PULSE_ECHO_RUNTIME_SCALAR_COUNT,
        ),
    )
    planning_operands = (
        geometry,
        basis.functional,
        PULSE_ECHO_TEMPORAL_AXIS_COUNT,
        source.temporal_root_block_extents,
        torch.round(axis_spacings * 1_000_000_000).to(torch.int64),
        torch.full(
            axis_spacings.shape,
            1_000_000_000,
            dtype=torch.int64,
            device=device,
        ),
        empty_geometry_payload_rows(
            len(samples), geometry.domain_extents.device
        ),
    )
    task_basis = compile_compact_finite_product_task_basis_document_plan(
        *planning_operands, descriptor_width=descriptor_width
    )
    waveforms = tuple(
        _transmit_waveform(source, sample.scene.support_extents[1], device)
        for sample in samples
    )
    waveform_counts = torch.tensor(
        tuple(waveform.shape[0] for waveform in waveforms),
        dtype=torch.int64,
        device=device,
    )
    source_authority = PackedPulseEchoSourceAuthority(
        scenes=pack_parametric_scene_samples(
            tuple(sample.scene for sample in samples),
            device,
            volume_depth_capacity=source.scene.volume_extent_ranges[0][1],
            background_count_capacity=(
                source.scene.background_scatterer_count_range[1]
            ),
        ),
        elevation_pitches=axis_spacings[:, 2],
        azimuth_pitches=axis_spacings[:, 3],
        waveform_offsets=exclusive_prefix_offsets(waveform_counts),
        waveforms=torch.cat(waveforms),
    )
    byte_phases = finite_product_byte_phases(
        geometry,
        task_basis.coefficient_layout,
    )
    return FiniteProductSourcePlan(
        source_authority=source_authority,
        field_geometry=geometry,
        task_basis=task_basis,
        source_identities=torch.as_tensor(
            tuple(int(value) for value in sample_ids),
            dtype=torch.int64,
            device=device,
        ),
        value_scalar_capacity=PULSE_ECHO_RUNTIME_SCALAR_COUNT * 2,
        acquisition_byte_counts=finite_product_acquisition_byte_counts(
            byte_phases.value_compiler,
            byte_phases.fixed_block_compiler,
            _pulse_source_evaluation_byte_counts(
                geometry,
                task_basis.coefficient_layout,
            ) + byte_phases.retained_fixed_block_request,
            byte_phases.fixed_block_execution,
        ),
    )


__all__ = [
    "PulseEchoConfig",
    "PulseEchoSource",
    "acquire_requested_pulse_echo_source_values",
    "materialize_pulse_echo_evaluation_sampled_fields",
    "open_pulse_echo_source",
    "plan_pulse_echo_source",
    "pulse_echo_config_from_mapping",
]
