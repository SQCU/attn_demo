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

from .header import (
    AnalyzedTaskBasisSource,
    PackedBasisRows,
    PackedSampledFieldGeometry,
    PackedSampledFields,
    PreparedTaskBasisAutoencoding,
    TaskMetricRelation,
    empty_geometry_payload_rows,
    exclusive_prefix_offsets,
    float_range,
    integer_range,
    mix_uint64,
    mixed_stream_seed,
    mixed_radix_coordinates,
)
from .finite_product_chirplet_documents import (
    FiniteProductChirpletFunctional,
    finite_product_chirplet_functional_digest_operands,
    finite_product_chirplet_functional_from_mapping,
    prepare_complete_finite_product_chirplet_documents,
)
from .finite_product_chirplet_relation import (
    finite_product_chirplet_task_metric_relation,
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


class PackedPulseEchoFields(NamedTuple):
    """Shared sampled fields plus retained pulse source identities."""

    samples: PackedSampledFields
    source_identities: torch.Tensor


class _PulseEchoFieldPreparation(NamedTuple):
    """Retained fields plus preparation-only physical axis spacings."""

    fields: PackedPulseEchoFields
    axis_spacing_numerators: torch.Tensor
    axis_spacing_denominators: torch.Tensor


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


def pulse_echo_document_digest_operands(
    source: PulseEchoSource,
    basis: PulseEchoConfig,
    source_identity: int,
) -> tuple[object, ...]:
    """Canonical pure operands for one procedural pulse-echo document."""

    return (
        "procedural_amongus_pulse_echo_chirplet_document_v2",
        int(source_identity),
        tuple(source.scene),
        source.support_extent_ranges,
        source.temporal_root_block_extents,
        tuple(
            tuple(float(value).hex() for value in value_range)
            for value_range in (
                source.pulse_interval_seconds_range,
                source.fast_time_sample_interval_seconds_range,
                source.elevation_pitch_range,
                source.azimuth_pitch_range,
            )
        ),
        tuple(
            float(value).hex()
            for value in (
                source.range_minimum,
                source.range_maximum,
                source.carrier_cycles_per_range_unit,
                source.transmit_chirp_cycles_per_window,
                source.transmit_window_fraction,
                *source.sensor_rgb_response,
            )
        ),
        finite_product_chirplet_functional_digest_operands(basis.functional),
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
            "range_minimum": float() | int() as range_minimum,
            "range_maximum": float() | int() as range_maximum,
            "carrier_cycles_per_range_unit": float() | int() as carrier_cycles,
            "transmit_chirp_cycles_per_window": float() | int() as transmit_chirp,
            "transmit_window_fraction": float() | int() as transmit_fraction,
            "sensor_rgb_response": list() as sensor_rgb_response,
        }:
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
    match tuple(float(value) for value in sensor_rgb_response):
        case (float() as red, float() as green, float() as blue):
            selected_response = red, green, blue
        case unsupported:
            raise TypeError(
                "pulse sensor RGB response must have width three: "
                f"{unsupported!r}"
            )
    match tuple(int(value) for value in temporal_root_extents):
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
        range_minimum=float(range_minimum),
        range_maximum=float(range_maximum),
        carrier_cycles_per_range_unit=float(carrier_cycles),
        transmit_chirp_cycles_per_window=float(transmit_chirp),
        transmit_window_fraction=float(transmit_fraction),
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
        }:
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


def _pulse_coordinate_uniform(
    sample: PulseEchoSample,
    stream_ordinal: int,
    coordinates: torch.Tensor,
) -> torch.Tensor:
    """One stateless uniform variate per explicit receiver coordinate."""

    key = coordinates.new_full(
        (coordinates.shape[0],),
        mixed_stream_seed(
            sample.scene.source_identity,
            sample.scene.sampling_seed,
            stream_ordinal,
        ),
    )
    for axis in range(coordinates.shape[1]):
        key = mix_uint64(
            key
            ^ (
                coordinates[:, axis]
                + (axis + 1) * 0x1E35A7BD
            )
        )
    mantissa = torch.bitwise_and(
        mix_uint64(key),
        (1 << 53) - 1,
    ).to(torch.float64)
    return ((mantissa + 0.5) / float(1 << 53)).to(torch.float32)


def _pulse_coordinate_normal(
    sample: PulseEchoSample,
    coordinates: torch.Tensor,
) -> torch.Tensor:
    """Coordinate-addressed standard normal for the declared pulse source."""

    radius_uniform = _pulse_coordinate_uniform(sample, 130363, coordinates)
    angle_uniform = _pulse_coordinate_uniform(sample, 130364, coordinates)
    return torch.sqrt(-2.0 * torch.log(radius_uniform)) * torch.cos(
        2.0 * math.pi * angle_uniform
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
    fallback_required_keys = (
        output_trace_inverse * fast_count + output_coordinates[:, 1]
    )[:, None]
    required_keys = torch.where(
        required_input_live,
        candidate_required_keys,
        fallback_required_keys,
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
    noise = _pulse_coordinate_normal(
        sample,
        noise_coordinates,
    ) * sample.scene.noise_standard_deviation
    dropout_coordinates = output_coordinates[:, (0, 2)]
    receiver_live = _pulse_coordinate_uniform(
        sample,
        130365,
        dropout_coordinates,
    ) >= sample.scene.receiver_dropout_probability
    return (response + noise) * receiver_live


def _scan_pulse_field(
    sample: PulseEchoSample,
    source: PulseEchoSource,
    device: torch.device,
) -> torch.Tensor:
    """Acquire the complete receiver field through the selected-position law."""

    pulse_count, fast_count, elevation_count, azimuth_count = (
        sample.scene.support_extents
    )
    pulse_grid, fast_grid, element_grid = torch.meshgrid(
        torch.arange(pulse_count, dtype=torch.int64, device=device),
        torch.arange(fast_count, dtype=torch.int64, device=device),
        torch.arange(
            elevation_count * azimuth_count,
            dtype=torch.int64,
            device=device,
        ),
        indexing="ij",
    )
    response = _scan_pulse_coordinates(
        sample,
        source,
        torch.stack(
            (
                pulse_grid.reshape(-1),
                fast_grid.reshape(-1),
                element_grid.reshape(-1),
            ),
            dim=1,
        ),
        device,
    )
    return response.reshape(
        pulse_count,
        fast_count,
        elevation_count,
        azimuth_count,
    )[..., None]


def _materialize_pulse_echo_sample_blocks(
    sample: PulseEchoSample,
    source: PulseEchoSource,
    requested_block_ordinals: torch.Tensor,
    block_extents: tuple[int, int, int, int],
    device: torch.device,
) -> torch.Tensor:
    """Acquire unique requested blocks and restore request order/duplicates."""

    if requested_block_ordinals.shape[0] == 0:
        return torch.empty(
            (0, *block_extents, PULSE_ECHO_RUNTIME_SCALAR_COUNT),
            dtype=torch.float32,
            device=device,
        )
    domain_extents = torch.tensor(
        sample.scene.support_extents,
        dtype=torch.int64,
        device=device,
    )
    extents = torch.tensor(
        block_extents,
        dtype=torch.int64,
        device=device,
    )
    grid_extents = torch.div(
        domain_extents + extents - 1,
        extents,
        rounding_mode="floor",
    )
    unique_blocks, request_inverse = torch.unique(
        requested_block_ordinals,
        sorted=True,
        return_inverse=True,
    )
    block_coordinates = mixed_radix_coordinates(
        unique_blocks,
        grid_extents,
    )
    axis_positions = tuple(
        block_coordinates[:, axis, None] * extents[axis]
        + torch.arange(
            block_extents[axis],
            dtype=torch.int64,
            device=device,
        )[None]
        for axis in range(PULSE_ECHO_AXIS_COUNT)
    )
    pulse_positions, fast_positions, elevation_positions, azimuth_positions = (
        axis_positions
    )
    element_positions = (
        elevation_positions[:, :, None] * domain_extents[3]
        + azimuth_positions[:, None, :]
    )
    element_live = (
        elevation_positions[:, :, None].lt(domain_extents[2])
        & azimuth_positions[:, None, :].lt(domain_extents[3])
    )
    pulse_grid = pulse_positions[:, :, None, None, None].expand(
        -1, -1, block_extents[1], block_extents[2], block_extents[3]
    )
    fast_grid = fast_positions[:, None, :, None, None].expand(
        -1, block_extents[0], -1, block_extents[2], block_extents[3]
    )
    element_grid = element_positions[:, None, None].expand(
        -1, block_extents[0], block_extents[1], -1, -1
    )
    live = (
        pulse_grid.lt(domain_extents[0])
        & fast_grid.lt(domain_extents[1])
        & element_live[:, None, None]
    )
    coordinates = torch.stack(
        (
            pulse_grid.reshape(-1),
            fast_grid.reshape(-1),
            element_grid.reshape(-1),
        ),
        dim=1,
    )
    live_coordinates, coordinate_inverse = torch.unique(
        coordinates[live.reshape(-1)],
        sorted=True,
        return_inverse=True,
        dim=0,
    )
    selected = _scan_pulse_coordinates(
        sample,
        source,
        live_coordinates,
        device,
    )
    flat_values = selected.new_zeros(coordinates.shape[0])
    flat_values[live.reshape(-1)] = selected.index_select(
        0, coordinate_inverse
    )
    unique_values = flat_values.reshape(
        unique_blocks.shape[0],
        *block_extents,
        PULSE_ECHO_RUNTIME_SCALAR_COUNT,
    )
    return unique_values.index_select(0, request_inverse)


def materialize_pulse_echo_finite_product_source_blocks(
    source: PulseEchoSource,
    source_identities: Sequence[int],
    requested_document_block_ordinals: tuple[torch.Tensor, ...],
    block_extents: tuple[int, int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Materialize only requested finite-product blocks in request order."""

    samples = tuple(
        _pulse_sample(source, int(source_identity), device)
        for source_identity in source_identities
    )
    return tuple(
        _materialize_pulse_echo_sample_blocks(
            sample,
            source,
            requested_blocks,
            block_extents,
            device,
        )
        for sample, requested_blocks in zip(
            samples,
            requested_document_block_ordinals,
            strict=True,
        )
    )


def _sample_pulse_echo_fields(
    source: PulseEchoSource,
    sample_ids: Sequence[int],
    device: torch.device,
) -> _PulseEchoFieldPreparation:
    """Acquire independently sampled ragged receiver fields."""

    samples = tuple(
        _pulse_sample(source, int(value), device) for value in sample_ids
    )
    domain_extents = torch.tensor(
        tuple(sample.scene.support_extents for sample in samples),
        dtype=torch.int64,
        device=device,
    )
    counts = torch.prod(domain_extents, dim=1)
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
    geometry = PackedSampledFieldGeometry(
        document_offsets=exclusive_prefix_offsets(counts),
        domain_extents=domain_extents,
        runtime_scalar_counts=torch.full(
            (len(samples),),
            PULSE_ECHO_RUNTIME_SCALAR_COUNT,
            dtype=torch.int64,
            device=device,
        ),
    )
    value_parts: list[torch.Tensor] = []
    for sample in samples:
        value_parts.append(
            _scan_pulse_field(
                sample,
                source,
                device,
            ).reshape(-1, 1)
        )
    return _PulseEchoFieldPreparation(
        fields=PackedPulseEchoFields(
            samples=PackedSampledFields(
                values=torch.cat(value_parts),
                geometry=geometry,
            ),
            source_identities=torch.tensor(
                tuple(sample.scene.source_identity for sample in samples),
                dtype=torch.int64,
                device=device,
            ),
        ),
        axis_spacing_numerators=torch.round(
            axis_spacings * 1_000_000_000
        ).to(torch.int64),
        axis_spacing_denominators=torch.full(
            axis_spacings.shape,
            1_000_000_000,
            dtype=torch.int64,
            device=device,
        ),
    )


def analyze_pulse_echo_source(
    source: PulseEchoSource,
    basis: PulseEchoConfig,
    model_configuration: Mapping[str, object],
    sample_ids: Sequence[int],
    device: torch.device,
) -> AnalyzedTaskBasisSource:
    match _sample_pulse_echo_fields(source, sample_ids, device):
        case _PulseEchoFieldPreparation(
            fields,
            axis_spacing_numerators,
            axis_spacing_denominators,
        ):
            pass
    samples = fields.samples
    complete = prepare_complete_finite_product_chirplet_documents(
        samples,
        basis.functional,
        PULSE_ECHO_TEMPORAL_AXIS_COUNT,
        source.temporal_root_block_extents,
        axis_spacing_numerators,
        axis_spacing_denominators,
        empty_geometry_payload_rows(
            fields.source_identities.shape[0],
            samples.values.device,
        ),
        descriptor_width=int(
            model_configuration["metadata_rvq"]["descriptor_width"]
        ),
    )
    return AnalyzedTaskBasisSource(
        complete=complete,
        source_reference=fields,
        produced_complete_coefficient_pdf=None,
    )


def pulse_echo_task_metric_relation(
    basis: PulseEchoConfig,
    prepared: PreparedTaskBasisAutoencoding,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    match prepared.source_reference:
        case PackedPulseEchoFields() as fields:
            pass
        case unsupported:
            raise TypeError(
                f"pulse-echo metric has no source evidence {unsupported!r}"
            )
    return finite_product_chirplet_task_metric_relation(
        fields.samples.geometry,
        basis.functional,
        fields.source_identities,
        target,
        conditioning_rows,
        conditioning_energy,
        reconstruction,
        prepared.encoder.complete_layout,
        basis_name="finite_product_pulse_echo_chirplet_v1",
        address_names=(
            "block_ordinal",
            "slow_frequency",
            "fast_frequency",
            "elevation_frequency",
            "azimuth_frequency",
            "slow_chirp_rate_q16",
            "fast_chirp_rate_q16",
            "elevation_chirp_rate_q16",
            "azimuth_chirp_rate_q16",
        ),
        temporal_axis_names=(
            "slow_time_sample",
            "fast_time_sample",
        ),
        retained_population_tables=(
            "document",
            "coefficient_time",
            "coefficient_error_covariance",
            "coefficient_component_histogram",
        ),
    )


__all__ = [
    "PackedPulseEchoFields",
    "PulseEchoConfig",
    "PulseEchoSource",
    "analyze_pulse_echo_source",
    "materialize_pulse_echo_finite_product_source_blocks",
    "open_pulse_echo_source",
    "pulse_echo_config_from_mapping",
    "pulse_echo_document_digest_operands",
    "pulse_echo_task_metric_relation",
]
