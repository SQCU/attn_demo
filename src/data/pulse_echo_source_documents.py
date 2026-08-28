"""Parametric ``R=4,T=2`` pulse-echo chirplet source.

Pulse acquisition is the only source-owned behavior here.  Parametric target,
trajectory, emitter/receiver, background, noise, and dropout sampling lives in
``parametric_scenegraph``.  Rank-generic block/root/schedule/geometry analysis
and causal lowering lives in ``finite_product_chirplet_documents``.  The model
therefore receives the same packed coefficient rows and graph fields as every
other basis source; it never receives a pulse or modality value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import NamedTuple

import torch

from . import basis_geometry as geometry_schema
from .basis_rejection import realize_basis_rejection
from .basis_rows import (
    BasisRejectionPolicy,
    PackedBasisRefinementGraph,
    PackedBasisRows,
)
from .coefficient_population_preconditioning import (
    CoefficientPopulationPreconditioning,
    bind_configured_coefficient_preconditioning,
)
from .chirplet_source_documents import empty_geometry_payload_rows
from .finite_product_chirplet import (
    CHIRP_RATE_Q16_DENOMINATOR,
    PackedFiniteProductBlockCoordinates,
    PackedFiniteProductFields,
    synthesize_finite_product_chirplets,
)
from .finite_product_chirplet_documents import (
    finite_product_chirplet_coefficient_row_boundary,
    prepare_complete_finite_product_chirplet_documents,
)
from .finite_product_chirplet_relation import (
    finite_product_chirplet_task_metric_relation,
    finite_product_chirplet_temporal_metric_table,
)
from .model_tensor_packets import (
    empty_basis_rate_observations,
    task_basis_encoder_packet,
)
from .parametric_scenegraph import (
    ParametricSceneConfig,
    ParametricSceneSample,
    parametric_scene_config_from_mapping,
    render_parametric_volume_sequence,
    sample_parametric_scene,
)
from .source_sampling import exclusive_prefix_offsets, mixed_stream_seed
from .task_basis_types import PreparedTaskBasisAutoencoding
from .task_metric_relation import TaskMetricRelation


PULSE_ECHO_TEMPORAL_AXIS_COUNT = 2
PULSE_ECHO_ADDRESS_COLUMN_COUNT = 9
PULSE_ECHO_RUNTIME_SCALAR_COUNT = 1


class PulseEchoConfig(NamedTuple):
    """One selected rank-four finite-product chirplet functional."""

    block_extents: tuple[int, int, int, int]
    chirp_rates_cycles_per_block: tuple[float, float, float, float]
    boundary_law: str
    support_rms_law: str


class PulseEchoSource(NamedTuple):
    """Parametric scene and pulse acquisition operands fixed by config."""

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
    device: torch.device


class PulseEchoSample(NamedTuple):
    """One identity-owned scene plus one ragged pulse acquisition geometry."""

    scene: ParametricSceneSample
    pulse_interval_seconds: float
    fast_time_sample_interval_seconds: float
    elevation_pitch: float
    azimuth_pitch: float


class PackedPulseEchoFields(NamedTuple):
    """Ragged real receiver fields over ``[P,tau,E,A,C]``."""

    values: torch.Tensor
    document_offsets: torch.Tensor
    domain_extents: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    source_identities: torch.Tensor
    axis_spacing_numerators: torch.Tensor
    axis_spacing_denominators: torch.Tensor


class PackedPulseEchoDocuments(NamedTuple):
    """Complete or selected pulse chirplet rows with exact-dual operands."""

    rows: PackedBasisRows
    complete_rows: PackedBasisRows
    geometry: object
    intrinsic_graph: PackedBasisRefinementGraph
    realized_graph: PackedBasisRefinementGraph
    address_column_counts: torch.Tensor
    blocks: PackedFiniteProductBlockCoordinates
    block_extents: torch.Tensor
    domain_extents: torch.Tensor
    padded_domain_extents: torch.Tensor
    runtime_scalar_counts: torch.Tensor
    complete_coefficient_counts: torch.Tensor
    complete_coefficient_energy: torch.Tensor
    retained_coefficient_energy: torch.Tensor
    support_rms: torch.Tensor
    source_identities: torch.Tensor


class AnalyzedPulseEchoSource(NamedTuple):
    fields: PackedPulseEchoFields
    complete: PackedPulseEchoDocuments


def _integer_range(values: object) -> tuple[int, int]:
    match values:
        case [int() as minimum, int() as maximum]:
            return minimum, maximum
        case unsupported:
            raise TypeError(f"expected an inclusive integer range, got {unsupported!r}")


def _float_range(values: object) -> tuple[float, float]:
    match values:
        case [float() | int() as minimum, float() | int() as maximum]:
            return float(minimum), float(maximum)
        case unsupported:
            raise TypeError(f"expected a floating range, got {unsupported!r}")


def pulse_echo_config_from_mapping(
    values: Mapping[str, object],
) -> PulseEchoConfig:
    match values:
        case {
            "block_extents": list() as block_extents,
            "chirp_rates_cycles_per_block": list() as chirp_rates,
            "boundary_law": str() as boundary_law,
            "support_rms_law": (
                "document_coefficient_row_l2_rms_v1" as support_rms_law
            ),
            **remaining,
        }:
            match tuple(remaining):
                case ():
                    pass
                case unsupported:
                    raise TypeError(
                        "unsupported pulse chirplet operands "
                        f"{unsupported!r}"
                    )
        case unsupported:
            raise TypeError(f"unsupported pulse chirplet configuration {unsupported!r}")
    match tuple(int(value) for value in block_extents):
        case (int() as slow, int() as fast, int() as elevation, int() as azimuth):
            selected_extents = slow, fast, elevation, azimuth
        case unsupported:
            raise TypeError(f"pulse block extents must have rank four: {unsupported!r}")
    match tuple(float(value) for value in chirp_rates):
        case (float() as slow, float() as fast, float() as elevation, float() as azimuth):
            selected_rates = slow, fast, elevation, azimuth
        case unsupported:
            raise TypeError(f"pulse chirp rates must have rank four: {unsupported!r}")
    match boundary_law:
        case "periodic_block_zero_extended_terminal_v1":
            return PulseEchoConfig(
                block_extents=selected_extents,
                chirp_rates_cycles_per_block=selected_rates,
                boundary_law=boundary_law,
                support_rms_law=support_rms_law,
            )
        case unsupported:
            raise TypeError(f"unsupported pulse boundary law {unsupported!r}")


def _pulse_source_from_mapping(
    values: Mapping[str, object],
    device: torch.device,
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
            raise TypeError(f"unsupported pulse source configuration {unsupported!r}")
    match tuple(_integer_range(value) for value in support_extent_ranges):
        case (slow, fast, elevation, azimuth):
            selected_extents = slow, fast, elevation, azimuth
        case unsupported:
            raise TypeError(f"pulse support ranges must have rank four: {unsupported!r}")
    match tuple(float(value) for value in sensor_rgb_response):
        case (float() as red, float() as green, float() as blue):
            selected_response = red, green, blue
        case unsupported:
            raise TypeError(f"pulse sensor RGB response must have width three: {unsupported!r}")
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
        pulse_interval_seconds_range=_float_range(pulse_interval_range),
        fast_time_sample_interval_seconds_range=_float_range(fast_interval_range),
        elevation_pitch_range=_float_range(elevation_pitch_range),
        azimuth_pitch_range=_float_range(azimuth_pitch_range),
        range_minimum=float(range_minimum),
        range_maximum=float(range_maximum),
        carrier_cycles_per_range_unit=float(carrier_cycles),
        transmit_chirp_cycles_per_window=float(transmit_chirp),
        transmit_window_fraction=float(transmit_fraction),
        sensor_rgb_response=selected_response,
        device=device,
    )


def open_pulse_echo_source(
    *,
    model_configuration: Mapping[str, object],
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> PulseEchoSource:
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "procedural_amongus_pulse_echo_v1",
        }:
            return _pulse_source_from_mapping(source_configuration, device)
        case unsupported:
            raise TypeError(f"unsupported pulse dataset {unsupported!r}")


def _sample_float(
    value_range: tuple[float, float],
    generator: torch.Generator,
    device: torch.device,
) -> float:
    coordinate = float(torch.rand((), generator=generator, device=device).to("cpu"))
    return value_range[0] + coordinate * (value_range[1] - value_range[0])


def _pulse_sample(
    source: PulseEchoSource,
    source_identity: int,
) -> PulseEchoSample:
    scene = sample_parametric_scene(
        source.scene,
        source.support_extent_ranges,
        source_identity,
        source.device,
    )
    generator = torch.Generator(device=source.device)
    generator.manual_seed(
        mixed_stream_seed(
            scene.source_identity,
            scene.sampling_seed,
            104729,
        )
    )
    return PulseEchoSample(
        scene=scene,
        pulse_interval_seconds=_sample_float(
            source.pulse_interval_seconds_range,
            generator,
            source.device,
        ),
        fast_time_sample_interval_seconds=_sample_float(
            source.fast_time_sample_interval_seconds_range,
            generator,
            source.device,
        ),
        elevation_pitch=_sample_float(
            source.elevation_pitch_range,
            generator,
            source.device,
        ),
        azimuth_pitch=_sample_float(
            source.azimuth_pitch_range,
            generator,
            source.device,
        ),
    )


def _transmit_waveform(
    source: PulseEchoSource,
    fast_time_sample_count: int,
) -> torch.Tensor:
    window_count = max(
        2,
        round(fast_time_sample_count * source.transmit_window_fraction),
    )
    coordinate = torch.linspace(-0.5, 0.5, window_count, device=source.device)
    envelope = torch.hann_window(
        window_count,
        periodic=False,
        device=source.device,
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


def _cell_centres(count: int, device: torch.device) -> torch.Tensor:
    return (torch.arange(count, dtype=torch.float32, device=device) + 0.5) / count


def _scan_pulse_field(
    moving_scene: torch.Tensor,
    sample: PulseEchoSample,
    source: PulseEchoSource,
) -> torch.Tensor:
    pulse_count, depth, height, width, _ = moving_scene.shape
    _, fast_count, elevation_count, azimuth_count = sample.scene.support_extents
    z, y, x = torch.meshgrid(
        0.25 + _cell_centres(depth, source.device),
        _cell_centres(height, source.device) - 0.5,
        _cell_centres(width, source.device) - 0.5,
        indexing="ij",
    )
    elevation = (
        torch.arange(elevation_count, dtype=torch.float32, device=source.device)
        - 0.5 * (elevation_count - 1)
    ) * sample.elevation_pitch
    azimuth = (
        torch.arange(azimuth_count, dtype=torch.float32, device=source.device)
        - 0.5 * (azimuth_count - 1)
    ) * sample.azimuth_pitch
    element_y, element_x = torch.meshgrid(elevation, azimuth, indexing="ij")
    receiver = sample.scene.receiver_translation
    emitter = sample.scene.emitter_translation
    voxel_x, voxel_y, voxel_z = x.reshape(-1), y.reshape(-1), z.reshape(-1)
    emitter_distance = torch.sqrt(
        (voxel_x - emitter[0]).square()
        + (voxel_y - emitter[1]).square()
        + (voxel_z - emitter[2]).square()
    )
    receiver_distance = torch.sqrt(
        (voxel_x[None] - (receiver[0] + element_x.reshape(-1, 1))).square()
        + (voxel_y[None] - (receiver[1] + element_y.reshape(-1, 1))).square()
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
        device=source.device,
    )
    reflectivity = torch.einsum(
        "tdhwc,c->tdhw",
        moving_scene,
        sensor_response,
    ).reshape(pulse_count, -1)
    contribution = reflectivity[:, None] * propagation[None] * live[None]
    impulses = moving_scene.new_zeros(
        pulse_count,
        elevation_count * azimuth_count,
        fast_count,
    )
    impulses.scatter_add_(
        2,
        lower[None].expand(pulse_count, -1, -1),
        contribution * (1.0 - upper_weight)[None],
    )
    impulses.scatter_add_(
        2,
        upper[None].expand(pulse_count, -1, -1),
        contribution * upper_weight[None],
    )
    transform_count = fast_count * 2
    waveform = _transmit_waveform(source, fast_count)
    response = torch.fft.irfft(
        torch.fft.rfft(impulses, n=transform_count)
        * torch.fft.rfft(waveform, n=transform_count)[None, None],
        n=transform_count,
    )[..., :fast_count]
    generator = torch.Generator(device=source.device)
    generator.manual_seed(
        mixed_stream_seed(
            sample.scene.source_identity,
            sample.scene.sampling_seed,
            130363,
        )
    )
    noise = torch.randn(
        response.shape,
        generator=generator,
        device=source.device,
    ) * sample.scene.noise_standard_deviation
    receiver_live = (
        torch.rand(
            pulse_count,
            elevation_count * azimuth_count,
            1,
            generator=generator,
            device=source.device,
        )
        >= sample.scene.receiver_dropout_probability
    )
    return ((response + noise) * receiver_live).reshape(
        pulse_count,
        elevation_count,
        azimuth_count,
        fast_count,
    ).permute(0, 3, 1, 2)[..., None]


def sample_pulse_echo_source(
    source: PulseEchoSource,
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> PackedPulseEchoFields:
    """Acquire independently sampled ragged receiver fields."""

    samples = tuple(_pulse_sample(source, int(value)) for value in sample_ids)
    value_parts: list[torch.Tensor] = []
    for sample in samples:
        pulse_count = sample.scene.support_extents[0]
        value_parts.append(
            _scan_pulse_field(
                render_parametric_volume_sequence(
                    sample.scene,
                    pulse_count,
                    source.device,
                ),
                sample,
                source,
            ).reshape(-1, 1)
        )
    domain_extents = torch.tensor(
        tuple(sample.scene.support_extents for sample in samples),
        dtype=torch.int64,
        device=source.device,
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
        device=source.device,
    )
    return PackedPulseEchoFields(
        values=torch.cat(value_parts),
        document_offsets=exclusive_prefix_offsets(counts),
        domain_extents=domain_extents,
        runtime_scalar_counts=torch.full(
            (len(samples),),
            PULSE_ECHO_RUNTIME_SCALAR_COUNT,
            dtype=torch.int64,
            device=source.device,
        ),
        source_identities=torch.tensor(
            tuple(sample.scene.source_identity for sample in samples),
            dtype=torch.int64,
            device=source.device,
        ),
        axis_spacing_numerators=torch.round(
            axis_spacings * 1_000_000_000
        ).to(torch.int64),
        axis_spacing_denominators=torch.full(
            axis_spacings.shape,
            1_000_000_000,
            dtype=torch.int64,
            device=source.device,
        ),
    )


def analyze_pulse_echo_chirplets(
    fields: PackedPulseEchoFields,
    source: PulseEchoSource,
    basis: PulseEchoConfig,
    descriptor_width: int,
) -> PackedPulseEchoDocuments:
    generic = prepare_complete_finite_product_chirplet_documents(
        PackedFiniteProductFields(
            values=fields.values,
            document_offsets=fields.document_offsets,
            domain_extents=fields.domain_extents,
            runtime_scalar_counts=fields.runtime_scalar_counts,
        ),
        torch.tensor(
            basis.block_extents,
            dtype=torch.int64,
            device=fields.values.device,
        ),
        torch.round(
            torch.tensor(
                basis.chirp_rates_cycles_per_block,
                device=fields.values.device,
            )
            * CHIRP_RATE_Q16_DENOMINATOR
        ).to(torch.int64),
        PULSE_ECHO_TEMPORAL_AXIS_COUNT,
        torch.tensor(
            source.temporal_root_block_extents,
            dtype=torch.int64,
            device=fields.values.device,
        ),
        PULSE_ECHO_ADDRESS_COLUMN_COUNT,
        fields.axis_spacing_numerators,
        fields.axis_spacing_denominators,
        empty_geometry_payload_rows(
            fields.source_identities.shape[0],
            fields.values.device,
        ),
        support_rms_law=basis.support_rms_law,
        descriptor_width=descriptor_width,
    )
    return PackedPulseEchoDocuments(
        rows=generic.rows,
        complete_rows=generic.rows,
        geometry=generic.geometry,
        intrinsic_graph=generic.intrinsic_graph,
        realized_graph=generic.intrinsic_graph,
        address_column_counts=generic.address_column_counts,
        blocks=generic.blocks,
        block_extents=generic.block_extents,
        domain_extents=generic.domain_extents,
        padded_domain_extents=generic.padded_domain_extents,
        runtime_scalar_counts=generic.runtime_scalar_counts,
        complete_coefficient_counts=generic.complete_coefficient_counts,
        complete_coefficient_energy=generic.complete_coefficient_energy,
        retained_coefficient_energy=generic.complete_coefficient_energy,
        support_rms=generic.support_rms,
        source_identities=fields.source_identities,
    )


def _selected_pulse_documents(
    complete: PackedPulseEchoDocuments,
    policy: BasisRejectionPolicy,
) -> PackedPulseEchoDocuments:
    selected = realize_basis_rejection(
        complete.complete_rows,
        complete.intrinsic_graph,
        complete.complete_coefficient_energy,
        policy,
    )
    return PackedPulseEchoDocuments(
        rows=selected.rows,
        complete_rows=complete.complete_rows,
        geometry=geometry_schema.basis_geometry_with_body_row_counts(
            complete.geometry,
            selected.document_row_counts,
        ),
        intrinsic_graph=complete.intrinsic_graph,
        realized_graph=selected.graph,
        address_column_counts=complete.address_column_counts,
        blocks=complete.blocks,
        block_extents=complete.block_extents,
        domain_extents=complete.domain_extents,
        padded_domain_extents=complete.padded_domain_extents,
        runtime_scalar_counts=complete.runtime_scalar_counts,
        complete_coefficient_counts=complete.complete_coefficient_counts,
        complete_coefficient_energy=complete.complete_coefficient_energy,
        retained_coefficient_energy=selected.retained_coefficient_energy,
        support_rms=complete.support_rms,
        source_identities=complete.source_identities,
    )


def analyze_pulse_echo_source(
    source: PulseEchoSource,
    basis: PulseEchoConfig,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
) -> AnalyzedPulseEchoSource:
    fields = sample_pulse_echo_source(
        source,
        source_configuration,
        device,
        sample_ids,
    )
    return AnalyzedPulseEchoSource(
        fields,
        analyze_pulse_echo_chirplets(
            fields,
            source,
            basis,
            int(model_configuration["metadata_rvq"]["descriptor_width"]),
        ),
    )


def prepare_analyzed_pulse_echo_autoencoding(
    analyzed: AnalyzedPulseEchoSource,
    policy: BasisRejectionPolicy,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    target = _selected_pulse_documents(analyzed.complete, policy)
    boundary = finite_product_chirplet_coefficient_row_boundary(
        target.complete_rows
    )
    return PreparedTaskBasisAutoencoding(
        source_reference=analyzed.fields,
        target=target,
        encoder=task_basis_encoder_packet(
            target,
            empty_basis_rate_observations(
                target.rows.document_offsets,
                target.intrinsic_graph.critical_log_epsilon
            ),
            boundary.projection_family_ids,
            bind_configured_coefficient_preconditioning(
                coefficient_preconditioning,
                boundary,
                target.complete_rows.values,
            ),
        ),
        policy=policy,
        policy_row_budgets=target.rows.document_offsets.diff(),
    )


def prepare_pulse_echo_autoencoding(
    source: PulseEchoSource,
    basis: PulseEchoConfig,
    model_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
    sample_ids: Sequence[int],
    policy: BasisRejectionPolicy,
    coefficient_preconditioning: CoefficientPopulationPreconditioning,
) -> PreparedTaskBasisAutoencoding:
    return prepare_analyzed_pulse_echo_autoencoding(
        analyze_pulse_echo_source(
            source,
            basis,
            model_configuration,
            source_configuration,
            device,
            sample_ids,
        ),
        policy,
        coefficient_preconditioning,
    )


def synthesize_pulse_echo_chirplets(
    rows: PackedBasisRows,
    recovered_geometry,
) -> PackedFiniteProductFields:
    """Synthesize only from decoded geometry and explicit coefficient rows."""

    return synthesize_finite_product_chirplets(
        recovered_geometry,
        rows,
    )


def pulse_echo_task_metric_relation(
    basis: PulseEchoConfig,
    prepared: PreparedTaskBasisAutoencoding,
    conditioning_rows: PackedBasisRows,
    conditioning_energy: torch.Tensor,
    reconstruction: PackedBasisRows,
) -> TaskMetricRelation:
    target = prepared.target
    return finite_product_chirplet_task_metric_relation(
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
        retained_population_tables=(
            "document",
            "coefficient_time",
            "coefficient_error_covariance",
            "coefficient_component_histogram",
        ),
        additional_tables=(
            finite_product_chirplet_temporal_metric_table(
                target,
                target.complete_rows,
                reconstruction,
                prepared.encoder.complete_layout,
                temporal_axis_names=(
                    "slow_time_sample",
                    "fast_time_sample",
                ),
            ),
        ),
    )


def pulse_echo_source_metrics(
    source: PulseEchoSource,
) -> Mapping[str, float | int]:
    return {}


__all__ = [
    "AnalyzedPulseEchoSource",
    "PULSE_ECHO_RUNTIME_SCALAR_COUNT",
    "PackedPulseEchoDocuments",
    "PackedPulseEchoFields",
    "PulseEchoConfig",
    "PulseEchoSource",
    "analyze_pulse_echo_chirplets",
    "analyze_pulse_echo_source",
    "open_pulse_echo_source",
    "prepare_analyzed_pulse_echo_autoencoding",
    "prepare_pulse_echo_autoencoding",
    "pulse_echo_config_from_mapping",
    "pulse_echo_source_metrics",
    "pulse_echo_task_metric_relation",
    "sample_pulse_echo_source",
    "synthesize_pulse_echo_chirplets",
]
