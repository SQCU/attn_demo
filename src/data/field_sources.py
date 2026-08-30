"""Kind-free field samplers for every declared-document member.

Each sampler is a generation rule producing ragged sampled FIELDS — a value
lattice per document plus its declared axis extents — and nothing else.  No
sampler names a basis, owns coefficients, or carries a document kind: the
declared ``(T, R)`` member operands select the one analysis functional
downstream (``declared_documents``).  Sampler identity is the literal
``source["case"]`` string, which is configuration data, not a code kind.

Samplers here:

- ``parametric_scene_motion_chirplet_v1`` — chromatic motion fields rendered
  from ``parametric_scenegraph`` scenes (three channel lanes).
- ``pulse_echo_amongus_v1`` — pulse-echo receiver acquisition over the same
  parametric scene family (one channel lane).
- ``dragon_haar_v1`` — the continuous dragon-view field rasterized to
  scanline FIELDS directly from the generation rule; the packed-brick
  ``CoefficientBatch`` path never runs (it remains quarantined as the
  pre-existing dataset artifact format only).
- ``audio_chirplet_codec_rate_authority_v1`` — content-addressed PCM clips
  through the Opus donor rate authority; clips enter as one-axis fields with
  channel lanes via ``audio_clip_field_samples``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import NamedTuple

import torch
import torch.nn.functional as torch_functional

from .audio_chirplet_rate_authority import (
    AudioChirpletRateAuthorityPopulation,
    open_audio_chirplet_rate_authority,
    sample_opus_source_clips,
)
from .audio_media import PackedAudioClips, load_audio_media_population
from .dataset_service import dataset_client_metrics
from .parametric_scenegraph import (
    ParametricSceneConfig,
    ParametricSceneSample,
    cell_centres,
    parametric_scene_config_from_mapping,
    render_parametric_volume_sequence,
    sample_float,
    sample_parametric_scene,
)
from .source_sampling import (
    exclusive_prefix_offsets,
    float_range,
    integer_range,
    mixed_stream_seed,
)
from .sources import dragonviews
from .sources.dragon import (
    DragonSource,
    open_source as open_dragon_source,
    _stream_seed as dragon_stream_seed,
)


class PackedFieldSamples(NamedTuple):
    """Ragged sampled fields shared by every declared-document member.

    ``values`` is ``[total_samples, channel_capacity]`` in row-major sample
    order over each document's ``domain_extents`` row; ``channel_counts``
    names the live codomain prefix per document.
    """

    values: torch.Tensor
    document_offsets: torch.Tensor
    domain_extents: torch.Tensor
    channel_counts: torch.Tensor
    source_identities: torch.Tensor


class ParametricMotionFieldSource(NamedTuple):
    """Chromatic parametric-scene motion sampling operands."""

    scene: ParametricSceneConfig
    support_extent_ranges: tuple[tuple[int, int], ...]
    frame_rate: int
    device: torch.device


class PulseEchoFieldSource(NamedTuple):
    """Parametric scene plus pulse acquisition operands fixed by config."""

    scene: ParametricSceneConfig
    support_extent_ranges: tuple[
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
    ]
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


class PulseEchoAcquisitionSample(NamedTuple):
    """One identity-owned scene plus one ragged pulse acquisition geometry."""

    scene: ParametricSceneSample
    pulse_interval_seconds: float
    fast_time_sample_interval_seconds: float
    elevation_pitch: float
    azimuth_pitch: float


class DragonRasterFieldSource(NamedTuple):
    """The continuous dragon-view field sampled as raster scanline fields."""

    dragon: DragonSource


class AudioClipFieldSource(NamedTuple):
    """Content-addressed PCM population behind the Opus donor authority."""

    population: AudioChirpletRateAuthorityPopulation


TaskBasisFieldSource = (
    ParametricMotionFieldSource
    | PulseEchoFieldSource
    | DragonRasterFieldSource
    | AudioClipFieldSource
)


def open_field_source(
    *,
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> TaskBasisFieldSource:
    """Open the declared sampler; dispatch is the literal sampler case."""

    match source_configuration:
        case {"case": "parametric_scene_motion_chirplet_v1"}:
            return _open_motion_field_source(
                dataset_configuration,
                source_configuration,
                device,
            )
        case {"case": "pulse_echo_amongus_v1"}:
            return _open_pulse_echo_field_source(
                dataset_configuration,
                source_configuration,
                device,
            )
        case {"case": "dragon_haar_v1"}:
            return _open_dragon_raster_field_source(
                dataset_configuration,
                source_configuration,
                device,
            )
        case {"case": "audio_chirplet_codec_rate_authority_v1"}:
            return _open_audio_clip_field_source(
                dataset_configuration,
                source_configuration,
            )
        case unsupported:
            raise TypeError(f"unsupported field source {unsupported!r}")


def sample_field_source(
    source: TaskBasisFieldSource,
    device: torch.device,
    sample_ids: Sequence[int],
) -> PackedFieldSamples:
    """Sample independently declared documents as packed ragged fields."""

    match source:
        case ParametricMotionFieldSource():
            return _sample_motion_fields(source, sample_ids)
        case PulseEchoFieldSource():
            return _sample_pulse_echo_fields(source, sample_ids)
        case DragonRasterFieldSource():
            return _sample_dragon_raster_fields(source, sample_ids)
        case AudioClipFieldSource():
            return audio_clip_field_samples(
                sample_opus_source_clips(
                    source.population,
                    sample_ids,
                    device=device,
                )
            )
        case unsupported:
            raise TypeError(f"unsupported field source {unsupported!r}")


def field_source_metrics(
    source: TaskBasisFieldSource,
) -> Mapping[str, float | int]:
    """Report transport counters; procedural sources have none."""

    match source:
        case AudioClipFieldSource(population=population):
            media = population.media
            donor = population.donor
            return {
                "reachable_replica_count": len(media.dataset.replicas),
                "desired_replica_count": media.dataset.desired_replica_count,
                **dataset_client_metrics(media.dataset),
                "donor_reachable_replica_count": len(donor.dataset.replicas),
                "donor_desired_replica_count": (
                    donor.dataset.desired_replica_count
                ),
                **{
                    f"donor_{name}": value
                    for name, value in dataset_client_metrics(
                        donor.dataset
                    ).items()
                },
            }
        case (
            ParametricMotionFieldSource()
            | PulseEchoFieldSource()
            | DragonRasterFieldSource()
        ):
            return {}
        case unsupported:
            raise TypeError(f"unsupported field source {unsupported!r}")


def audio_clip_field_samples(clips: PackedAudioClips) -> PackedFieldSamples:
    """Enter PCM clips as ``R=1`` fields with channel lanes."""

    return PackedFieldSamples(
        values=clips.values,
        document_offsets=clips.document_offsets,
        domain_extents=clips.document_offsets.diff()[:, None],
        channel_counts=clips.channel_counts.to(
            dtype=torch.int64,
            device=clips.values.device,
        ),
        source_identities=clips.sample_ids.to(
            dtype=torch.int64,
            device=clips.values.device,
        ),
    )


def _open_motion_field_source(
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> ParametricMotionFieldSource:
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "parametric_scene_motion_v1",
        }:
            pass
        case unsupported:
            raise TypeError(f"unsupported motion dataset {unsupported!r}")
    match source_configuration:
        case {
            "case": "parametric_scene_motion_chirplet_v1",
            "scene": Mapping() as scene,
            "support_extent_ranges": list() as support_extent_ranges,
            "frame_rate": int() as frame_rate,
        }:
            pass
        case unsupported:
            raise TypeError(f"unsupported motion source {unsupported!r}")
    match tuple(integer_range(value) for value in support_extent_ranges):
        case ((int(), int()), (int(), int()), (int(), int())) as ranges:
            return ParametricMotionFieldSource(
                scene=parametric_scene_config_from_mapping(scene),
                support_extent_ranges=ranges,
                frame_rate=frame_rate,
                device=device,
            )
        case unsupported:
            raise TypeError(
                "motion support extent ranges must have rank three: "
                f"{unsupported!r}"
            )


def _motion_field(
    source: ParametricMotionFieldSource,
    sample: ParametricSceneSample,
) -> torch.Tensor:
    time_count, height, width = sample.support_extents
    volume = render_parametric_volume_sequence(
        sample,
        time_count,
        source.device,
    )
    field = torch_functional.interpolate(
        volume.amax(1).permute(0, 3, 1, 2),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1).clamp(0.0, 1.0)
    generator = torch.Generator(device=source.device)
    generator.manual_seed(
        mixed_stream_seed(
            sample.source_identity,
            sample.sampling_seed,
            7407,
        )
    )
    noise = torch.randn(
        field.shape,
        dtype=field.dtype,
        device=field.device,
        generator=generator,
    ) * sample.noise_standard_deviation
    receiver_live = torch.rand(
        (time_count, height, width, 1),
        device=field.device,
        generator=generator,
    ) >= sample.receiver_dropout_probability
    return ((field + noise).clamp(0.0, 1.0) * receiver_live).reshape(-1, 3)


def _sample_motion_fields(
    source: ParametricMotionFieldSource,
    sample_ids: Sequence[int],
) -> PackedFieldSamples:
    samples = tuple(
        sample_parametric_scene(
            source.scene,
            source.support_extent_ranges,
            int(source_identity),
            source.device,
        )
        for source_identity in sample_ids
    )
    values = tuple(_motion_field(source, sample) for sample in samples)
    extents = torch.tensor(
        tuple(sample.support_extents for sample in samples),
        dtype=torch.int64,
        device=source.device,
    )
    counts = torch.prod(extents, dim=1)
    return PackedFieldSamples(
        values=torch.cat(values),
        document_offsets=exclusive_prefix_offsets(counts),
        domain_extents=extents,
        channel_counts=torch.full(
            (len(samples),),
            3,
            dtype=torch.int64,
            device=source.device,
        ),
        source_identities=torch.tensor(
            tuple(sample.source_identity for sample in samples),
            dtype=torch.int64,
            device=source.device,
        ),
    )


def _open_pulse_echo_field_source(
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> PulseEchoFieldSource:
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "procedural_amongus_pulse_echo_v1",
        }:
            pass
        case unsupported:
            raise TypeError(f"unsupported pulse dataset {unsupported!r}")
    match source_configuration:
        case {
            "case": "pulse_echo_amongus_v1",
            "scene": Mapping() as scene,
            "support_extent_ranges": list() as support_extent_ranges,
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
    return PulseEchoFieldSource(
        scene=parametric_scene_config_from_mapping(scene),
        support_extent_ranges=selected_extents,
        pulse_interval_seconds_range=float_range(pulse_interval_range),
        fast_time_sample_interval_seconds_range=float_range(
            fast_interval_range
        ),
        elevation_pitch_range=float_range(elevation_pitch_range),
        azimuth_pitch_range=float_range(azimuth_pitch_range),
        range_minimum=float(range_minimum),
        range_maximum=float(range_maximum),
        carrier_cycles_per_range_unit=float(carrier_cycles),
        transmit_chirp_cycles_per_window=float(transmit_chirp),
        transmit_window_fraction=float(transmit_fraction),
        sensor_rgb_response=selected_response,
        device=device,
    )


def _pulse_acquisition_sample(
    source: PulseEchoFieldSource,
    source_identity: int,
) -> PulseEchoAcquisitionSample:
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
    return PulseEchoAcquisitionSample(
        scene=scene,
        pulse_interval_seconds=sample_float(
            source.pulse_interval_seconds_range,
            generator,
            source.device,
        ),
        fast_time_sample_interval_seconds=sample_float(
            source.fast_time_sample_interval_seconds_range,
            generator,
            source.device,
        ),
        elevation_pitch=sample_float(
            source.elevation_pitch_range,
            generator,
            source.device,
        ),
        azimuth_pitch=sample_float(
            source.azimuth_pitch_range,
            generator,
            source.device,
        ),
    )


def _transmit_waveform(
    source: PulseEchoFieldSource,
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


def _scan_pulse_field(
    moving_scene: torch.Tensor,
    sample: PulseEchoAcquisitionSample,
    source: PulseEchoFieldSource,
) -> torch.Tensor:
    pulse_count, depth, height, width, _ = moving_scene.shape
    _, fast_count, elevation_count, azimuth_count = sample.scene.support_extents
    z, y, x = torch.meshgrid(
        0.25 + cell_centres(depth, source.device),
        cell_centres(height, source.device) - 0.5,
        cell_centres(width, source.device) - 0.5,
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


def _sample_pulse_echo_fields(
    source: PulseEchoFieldSource,
    sample_ids: Sequence[int],
) -> PackedFieldSamples:
    samples = tuple(
        _pulse_acquisition_sample(source, int(value)) for value in sample_ids
    )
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
    return PackedFieldSamples(
        values=torch.cat(value_parts),
        document_offsets=exclusive_prefix_offsets(counts),
        domain_extents=domain_extents,
        channel_counts=torch.ones(
            len(samples),
            dtype=torch.int64,
            device=source.device,
        ),
        source_identities=torch.tensor(
            tuple(sample.scene.source_identity for sample in samples),
            dtype=torch.int64,
            device=source.device,
        ),
    )


def _open_dragon_raster_field_source(
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
    device: torch.device,
) -> DragonRasterFieldSource:
    match dataset_configuration:
        case {
            "case": "procedural_source_v1",
            "identity": "procedural_dragon_v1",
        }:
            pass
        case unsupported:
            raise TypeError(f"unsupported dragon dataset {unsupported!r}")
    match source_configuration:
        case {
            "case": "dragon_haar_v1",
            "parameters": Mapping() as parameters,
        }:
            return DragonRasterFieldSource(
                dragon=open_dragon_source(
                    config=parameters,
                    device=device,
                )
            )
        case unsupported:
            raise TypeError(f"unsupported dragon source {unsupported!r}")


def _sample_dragon_raster_fields(
    source: DragonRasterFieldSource,
    sample_ids: Sequence[int],
) -> PackedFieldSamples:
    """Rasterize the continuous field itself — no bricks, no coefficients."""

    dragon = source.dragon
    value_parts: list[torch.Tensor] = []
    extent_rows: list[tuple[int, int]] = []
    for source_identity in sample_ids:
        layout = dragon.draw_layout(int(source_identity))
        parameters = dragonviews.draw_params(
            1,
            len(dragon.sheets),
            dragon_stream_seed(
                dragon.sampling_seed,
                int(source_identity),
                1,
            ),
        ).to(
            device=dragon.device,
            dtype=dragon.dtype,
            non_blocking=dragon.device.type == "cuda",
        )
        pixel_count = layout.height * layout.width
        chunks: list[torch.Tensor] = []
        for start in range(
            0,
            pixel_count,
            dragon.maximum_sampling_points_per_call,
        ):
            stop = min(
                start + dragon.maximum_sampling_points_per_call,
                pixel_count,
            )
            chunks.append(
                dragon.sample_lattice(
                    parameters,
                    layout.height,
                    layout.width,
                    start,
                    stop,
                )
            )
        value_parts.append(torch.cat(chunks).to(torch.float32))
        extent_rows.append((layout.height, layout.width))
    extents = torch.tensor(
        extent_rows,
        dtype=torch.int64,
        device=dragon.device,
    )
    counts = torch.prod(extents, dim=1)
    return PackedFieldSamples(
        values=torch.cat(value_parts),
        document_offsets=exclusive_prefix_offsets(counts),
        domain_extents=extents,
        channel_counts=torch.full(
            (len(extent_rows),),
            dragon.channels,
            dtype=torch.int64,
            device=dragon.device,
        ),
        source_identities=torch.tensor(
            tuple(int(value) for value in sample_ids),
            dtype=torch.int64,
            device=dragon.device,
        ),
    )


def _open_audio_clip_field_source(
    dataset_configuration: Mapping[str, object],
    source_configuration: Mapping[str, object],
) -> AudioClipFieldSource:
    match dataset_configuration:
        case {
            "case": "audio_chirplet_rate_authority_datasets_v1",
            "media": Mapping() as media_dataset,
            "donor": Mapping() as donor_dataset,
        }:
            return AudioClipFieldSource(
                population=open_audio_chirplet_rate_authority(
                    load_audio_media_population(
                        media_dataset,
                        source_configuration,
                    ),
                    donor_dataset,
                    source_configuration,
                )
            )
        case unsupported:
            raise TypeError(f"unsupported audio dataset {unsupported!r}")


__all__ = [
    "AudioClipFieldSource",
    "DragonRasterFieldSource",
    "PackedFieldSamples",
    "ParametricMotionFieldSource",
    "PulseEchoAcquisitionSample",
    "PulseEchoFieldSource",
    "TaskBasisFieldSource",
    "audio_clip_field_samples",
    "field_source_metrics",
    "open_field_source",
    "sample_field_source",
]
