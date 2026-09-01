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
    FiniteProductSourceDocumentPlan,
    PackedBasisRows,
    PackedSampledFields,
    PreparedTaskBasisAutoencoding,
    TaskMetricRelation,
    analyze_finite_product_chirplets,
    box_muller_normal,
    compile_finite_product_task_basis_document_plan,
    coordinate_uniforms,
    empty_geometry_payload_rows,
    finite_product_requested_source_block_relation,
    float_range,
    integer_range,
    materialize_finite_product_task_basis_documents,
    mixed_stream_seed,
    packed_sampled_field_geometry,
    restore_finite_product_requested_source_blocks,
)
from .finite_product_chirplet_documents import (
    FiniteProductChirpletFunctional,
    finite_product_chirplet_functional_digest_operands,
    finite_product_chirplet_functional_from_mapping,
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
    domain_extents: torch.Tensor,
    requested_block_ordinals: torch.Tensor,
    block_extents: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Acquire unique requested blocks and restore request order/duplicates."""

    domain_extents = domain_extents.to(dtype=torch.int64, device=device)
    extents = block_extents.to(dtype=torch.int64, device=device)
    relation = finite_product_requested_source_block_relation(
        requested_block_ordinals,
        domain_extents,
        extents,
    )
    coordinates = relation.unique_domain_coordinates
    receiver_coordinates = torch.stack(
        (
            coordinates[:, 0],
            coordinates[:, 1],
            coordinates[:, 2] * domain_extents[3] + coordinates[:, 3],
        ),
        dim=1,
    )
    selected = _scan_pulse_coordinates(
        sample,
        source,
        receiver_coordinates,
        device,
    )
    return restore_finite_product_requested_source_blocks(
        relation,
        selected[:, None],
    )


def materialize_pulse_echo_finite_product_source_blocks(
    source: PulseEchoSource,
    planned: FiniteProductSourceDocumentPlan[PulseEchoSample],
    requested_document_block_ordinals: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Materialize only requested finite-product blocks in request order."""

    block_extents = planned.task_basis.analysis_plan.block_extents
    blocks: list[torch.Tensor] = []
    for document, (sample, requested_blocks) in enumerate(
        zip(
            planned.source_samples,
            requested_document_block_ordinals,
            strict=True,
        )
    ):
        blocks.append(
            _materialize_pulse_echo_sample_blocks(
                sample,
                source,
                planned.field_geometry.domain_extents[document],
                requested_blocks,
                block_extents,
                device,
            )
        )
    return tuple(blocks)


def plan_pulse_echo_source(
    source: PulseEchoSource,
    basis: PulseEchoConfig,
    model_configuration: Mapping[str, object],
    sample_ids: Sequence[int],
    device: torch.device,
) -> FiniteProductSourceDocumentPlan[PulseEchoSample]:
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
        PULSE_ECHO_RUNTIME_SCALAR_COUNT,
    )
    return FiniteProductSourceDocumentPlan(
        source_samples=samples,
        field_geometry=geometry,
        task_basis=compile_finite_product_task_basis_document_plan(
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
                len(samples),
                geometry.domain_extents.device,
            ),
            descriptor_width=int(
                model_configuration["metadata_rvq"]["descriptor_width"]
            ),
        ),
    )


def materialize_pulse_echo_source(
    source: PulseEchoSource,
    planned: FiniteProductSourceDocumentPlan[PulseEchoSample],
    device: torch.device,
) -> AnalyzedTaskBasisSource:
    """Temporarily materialize the complete field and coefficient target."""

    samples = PackedSampledFields(
        values=torch.cat(
            tuple(
                _scan_pulse_field(sample, source, device).reshape(-1, 1)
                for sample in planned.source_samples
            )
        ),
        geometry=planned.field_geometry,
    )
    fields = PackedPulseEchoFields(
        samples=samples,
        source_identities=torch.tensor(
            tuple(
                sample.scene.source_identity
                for sample in planned.source_samples
            ),
            dtype=torch.int64,
            device=device,
        ),
    )
    complete = materialize_finite_product_task_basis_documents(
        planned.task_basis,
        analyze_finite_product_chirplets(
            samples,
            planned.task_basis.analysis_plan,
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
    "materialize_pulse_echo_source",
    "materialize_pulse_echo_finite_product_source_blocks",
    "open_pulse_echo_source",
    "plan_pulse_echo_source",
    "pulse_echo_config_from_mapping",
    "pulse_echo_document_digest_operands",
    "pulse_echo_task_metric_relation",
]
