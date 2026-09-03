"""Parametric ``R=4,T=2`` pulse-echo chirplet source.

Pulse acquisition is the only source-owned behavior here. Parametric target,
trajectory, emitter/receiver, background, noise, and dropout sampling lives in
``parametric_scenegraph``. Rank-generic block/root/schedule/geometry analysis
and causal lowering lives in ``finite_product_chirplet_documents``. The model
therefore receives the same packed coefficient rows and graph fields as every
other basis source; it never receives a pulse or modality value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import NamedTuple

import torch

from codec.literal_numeric import literal_integer, literal_real

from .header import (
    FiniteProductSourceDocumentPlan,
    FiniteProductChirpletFunctional,
    FiniteProductChirpletAnalysisPlan,
    PackedFiniteProductRequestedSourceBlockPlan,
    PackedSampledFields,
    box_muller_normal,
    compile_finite_product_task_basis_document_plan,
    compile_compact_finite_product_task_basis_document_plan,
    coordinate_uniforms,
    empty_geometry_payload_rows,
    finite_product_chirplet_functional_from_mapping,
    float_range,
    integer_range,
    mixed_stream_seed,
    packed_sampled_field_geometry,
)
from .parametric_scenegraph import (
    ParametricSceneConfig,
    ParametricSceneSample,
    cell_centres,
    parametric_scene_config_from_mapping,
    render_parametric_volume_at_times,
    sample_float,
    sample_parametric_scene,
)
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


def _scan_pulse_coordinates(
    sample: PulseEchoSample,
    source: PulseEchoSource,
    output_coordinates: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Acquire exactly the requested ``(pulse, fast, element)`` coordinates.

    An output at fast-time ``f`` consumes only impulse bins in the causal
    waveform halo ``[f - W + 1, f]``. Voxel interpolation is applied directly
    against that support, so no unrequested receiver coordinate or complete
    fast-time trace is materialized.
    """

    if output_coordinates.shape[0] == 0:
        return torch.empty(0, dtype=torch.float32, device=device)

    pulse_positions, pulse_inverse = torch.unique(
        output_coordinates[:, 0],
        sorted=True,
        return_inverse=True,
    )
    element_positions, element_inverse = torch.unique(
        output_coordinates[:, 2],
        sorted=True,
        return_inverse=True,
    )

    moving_scene = render_parametric_volume_at_times(
        sample.scene,
        pulse_positions,
        device,
    )
    _, depth, height, width, _ = moving_scene.shape
    _, fast_count, elevation_count, azimuth_count = sample.scene.support_extents
    z, y, x = torch.meshgrid(
        0.25 + cell_centres(depth, device),
        cell_centres(height, device) - 0.5,
        cell_centres(width, device) - 0.5,
        indexing="ij",
    )
    elevation_positions = torch.div(
        element_positions,
        azimuth_count,
        rounding_mode="floor",
    )
    azimuth_positions = torch.remainder(element_positions, azimuth_count)
    elevation = (
        elevation_positions.to(torch.float32)
        - 0.5 * (elevation_count - 1)
    ) * sample.elevation_pitch
    azimuth = (
        azimuth_positions.to(torch.float32)
        - 0.5 * (azimuth_count - 1)
    ) * sample.azimuth_pitch
    receiver = sample.scene.receiver_translation
    emitter = sample.scene.emitter_translation
    voxel_x, voxel_y, voxel_z = x.reshape(-1), y.reshape(-1), z.reshape(-1)
    emitter_distance = torch.sqrt(
        (voxel_x - emitter[0]).square()
        + (voxel_y - emitter[1]).square()
        + (voxel_z - emitter[2]).square()
    )
    receiver_distance = torch.sqrt(
        (voxel_x[None] - (receiver[0] + azimuth[:, None])).square()
        + (voxel_y[None] - (receiver[1] + elevation[:, None])).square()
        + (voxel_z[None] - receiver[2]).square()
    )
    propagation_range = 0.5 * (receiver_distance + emitter_distance[None])
    bin_position = (
        (propagation_range - source.range_minimum)
        / (source.range_maximum - source.range_minimum)
        * (fast_count - 1)
    )
    live = (bin_position >= 0.0) & (bin_position <= fast_count - 1)
    lower = torch.floor(bin_position).to(torch.int64).clamp(0, fast_count - 1)
    upper = (lower + 1).clamp_max(fast_count - 1)
    upper_weight = bin_position - lower.to(torch.float32)
    propagation = (
        torch.cos(
            2.0
            * math.pi
            * source.carrier_cycles_per_range_unit
            * propagation_range
        )
        / (propagation_range.square() + 0.05)
        / propagation_range.shape[1]
    )
    sensor_response = torch.tensor(
        source.sensor_rgb_response,
        dtype=moving_scene.dtype,
        device=device,
    )
    reflectivity = torch.einsum(
        "tdhwc,c->tdhw",
        moving_scene,
        sensor_response,
    ).reshape(pulse_positions.shape[0], -1)
    waveform = _transmit_waveform(source, fast_count, device)
    trace_keys = (
        pulse_inverse * element_positions.shape[0] + element_inverse
    )
    unique_trace_keys, output_trace_inverse = torch.unique(
        trace_keys,
        sorted=True,
        return_inverse=True,
    )
    trace_pulses = torch.div(
        unique_trace_keys,
        element_positions.shape[0],
        rounding_mode="floor",
    )
    trace_elements = torch.remainder(
        unique_trace_keys,
        element_positions.shape[0],
    )
    convolution_delays = torch.arange(
        waveform.shape[0],
        dtype=torch.int64,
        device=device,
    )
    required_input_positions = (
        output_coordinates[:, 1, None] - convolution_delays[None]
    )
    required_input_live = (
        required_input_positions.ge(0)
        & required_input_positions.lt(fast_count)
    )
    required_input_keys = torch.unique(
        (
            output_trace_inverse[:, None] * fast_count
            + required_input_positions
        )[required_input_live],
        sorted=True,
    )
    impulse_values = moving_scene.new_zeros(required_input_keys.shape[0])
    trace_contribution = (
        reflectivity.index_select(0, trace_pulses)
        * propagation.index_select(0, trace_elements)
        * live.index_select(0, trace_elements)
    )
    trace_ordinals = torch.arange(
        unique_trace_keys.shape[0],
        dtype=torch.int64,
        device=device,
    )[:, None]
    for bin_positions, interpolation_weights in (
        (lower, 1.0 - upper_weight),
        (upper, upper_weight),
    ):
        selected_bins = bin_positions.index_select(0, trace_elements)
        deposit_keys = trace_ordinals * fast_count + selected_bins
        local_positions = torch.searchsorted(
            required_input_keys,
            deposit_keys,
        )
        bounded_positions = local_positions.clamp_max(
            required_input_keys.shape[0] - 1
        )
        retained = (
            local_positions.lt(required_input_keys.shape[0])
            & required_input_keys.index_select(
                0, bounded_positions.reshape(-1)
            ).reshape(deposit_keys.shape).eq(deposit_keys)
        )
        impulse_values.index_add_(
            0,
            bounded_positions.reshape(-1),
            (
                trace_contribution
                * interpolation_weights.index_select(0, trace_elements)
                * retained
            ).reshape(-1),
        )
    candidate_required_keys = (
        output_trace_inverse[:, None] * fast_count
        + required_input_positions.clamp(0, fast_count - 1)
    )
    masked_required_keys = (
        output_trace_inverse * fast_count + output_coordinates[:, 1]
    )[:, None]
    required_keys = torch.where(
        required_input_live,
        candidate_required_keys,
        masked_required_keys,
    )
    required_local = torch.searchsorted(
        required_input_keys,
        required_keys,
    )
    response = (
        impulse_values.index_select(0, required_local.reshape(-1)).reshape(
            required_local.shape
        )
        * waveform[None]
        * required_input_live
    ).sum(-1)
    noise_coordinates = output_coordinates[:, (0, 2, 1)]
    noise = box_muller_normal(
        coordinate_uniforms(
            sample.scene.source_identity,
            sample.scene.sampling_seed,
            130363,
            noise_coordinates,
        ),
        coordinate_uniforms(
            sample.scene.source_identity,
            sample.scene.sampling_seed,
            130364,
            noise_coordinates,
        ),
    ) * sample.scene.noise_standard_deviation
    dropout_coordinates = output_coordinates[:, (0, 2)]
    receiver_live = coordinate_uniforms(
        sample.scene.source_identity,
        sample.scene.sampling_seed,
        130365,
        dropout_coordinates,
    ) >= sample.scene.receiver_dropout_probability
    return (response + noise) * receiver_live


def _pulse_echo_receiver_positions(
    domain_extents: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Lower C-order field positions without a rank-four coordinate carrier."""

    receiver_elements = torch.remainder(positions, domain_extents[3])
    remaining = torch.div(
        positions,
        domain_extents[3],
        rounding_mode="floor",
    )
    receiver_rows = torch.remainder(remaining, domain_extents[2])
    remaining = torch.div(
        remaining,
        domain_extents[2],
        rounding_mode="floor",
    )
    fast_time = torch.remainder(remaining, domain_extents[1])
    pulses = torch.div(
        remaining,
        domain_extents[1],
        rounding_mode="floor",
    )
    return torch.stack((
        pulses,
        fast_time,
        receiver_rows * domain_extents[3] + receiver_elements,
    ), dim=1)


def acquire_requested_pulse_echo_source_values(
    source: PulseEchoSource,
    planned: FiniteProductSourceDocumentPlan[
        tuple[PulseEchoSample, ...],
        FiniteProductChirpletAnalysisPlan,
    ],
    relation: PackedFiniteProductRequestedSourceBlockPlan,
    device: torch.device,
) -> PackedSampledFields:
    """Scan the request's packed block-local pulse positions."""

    values = torch.empty(
        (
            relation.source_domain_ordinals.shape[0],
            PULSE_ECHO_RUNTIME_SCALAR_COUNT,
        ),
        dtype=torch.float32,
        device=device,
    )
    for active_document, document in enumerate(
        relation.document_positions.to(device="cpu").tolist()
    ):
        sample = planned.source_authority[document]
        start = relation.geometry.document_offsets[active_document]
        stop = relation.geometry.document_offsets[active_document + 1]
        domain_extents = torch.tensor(
            sample.scene.support_extents,
            dtype=torch.int64,
            device=device,
        )
        positions = relation.source_domain_ordinals[start:stop].to(
            dtype=torch.int64,
            device=device,
        )
        values[start:stop] = _scan_pulse_coordinates(
            sample,
            source,
            _pulse_echo_receiver_positions(domain_extents, positions),
            device,
        )[:, None]
    return PackedSampledFields(
        values=values,
        geometry=relation.geometry,
    )


def materialize_pulse_echo_evaluation_sampled_fields(
    source: PulseEchoSource,
    planned: FiniteProductSourceDocumentPlan[
        tuple[PulseEchoSample, ...],
        FiniteProductChirpletAnalysisPlan,
    ],
    device: torch.device,
) -> PackedSampledFields:
    """Acquire the complete pulse field at an explicit interpretation boundary."""

    counts = tuple(
        math.prod(sample.scene.support_extents)
        for sample in planned.source_authority
    )
    values = torch.empty(
        (sum(counts), PULSE_ECHO_RUNTIME_SCALAR_COUNT),
        dtype=torch.float32,
        device=device,
    )
    start = 0
    for sample, extents, count in zip(
        planned.source_authority,
        planned.field_geometry.domain_extents,
        counts,
        strict=True,
    ):
        ordinals = torch.arange(count, dtype=torch.int64, device=device)
        values[start:start + count] = _scan_pulse_coordinates(
            sample,
            source,
            _pulse_echo_receiver_positions(extents, ordinals),
            device,
        )[:, None]
        start += count
    return PackedSampledFields(values, planned.field_geometry)


def plan_pulse_echo_source(
    source: PulseEchoSource,
    basis: PulseEchoConfig,
    descriptor_width: int,
    sample_ids: Sequence[int],
    device: torch.device,
    *,
    complete_frontier: bool,
) -> FiniteProductSourceDocumentPlan[
    tuple[PulseEchoSample, ...],
    FiniteProductChirpletAnalysisPlan,
]:
    """Sample deterministic pulse authority and compile structure only."""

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
    match complete_frontier:
        case True:
            task_basis = compile_finite_product_task_basis_document_plan(
                *planning_operands, descriptor_width=descriptor_width
            )
        case False:
            task_basis = compile_compact_finite_product_task_basis_document_plan(
                *planning_operands, descriptor_width=descriptor_width
            )
    return FiniteProductSourceDocumentPlan(
        source_authority=samples,
        field_geometry=geometry,
        task_basis=task_basis,
        source_identities=torch.as_tensor(
            tuple(int(value) for value in sample_ids),
            dtype=torch.int64,
            device=device,
        ),
        value_scalar_capacity=PULSE_ECHO_RUNTIME_SCALAR_COUNT * 2,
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
