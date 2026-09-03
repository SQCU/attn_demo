"""Device-native parametric scenes shared by spectral source functionals.

One source identity deterministically selects a target volume, pose, scale,
trajectory, emitter/receiver placement, background scatterer relation,
measurement noise, dropout, and an arbitrary-rank sampled support extent.
Those are source operands only: callers acquire pulse fields, motion fields,
or later coefficient sources without adding a scene or modality value to a
coefficient document.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import NamedTuple

import torch
from codec.literal_numeric import literal_integer

from data.amongus_volumes import opus_a_volume, opus_b_volume
from .header import (
    exclusive_prefix_offsets,
    float_range,
    integer_range,
    mixed_stream_seed,
)
from .parametric_scenegraph_triton import (
    render_packed_motion_depth_max,
    render_packed_parametric_positions,
)


class ParametricSceneConfig(NamedTuple):
    volume_identities: tuple[str, ...]
    volume_extent_ranges: tuple[tuple[int, int], ...]
    target_translation_ranges: tuple[tuple[float, float], ...]
    target_rotation_ranges: tuple[tuple[float, float], ...]
    target_scale_ranges: tuple[tuple[float, float], ...]
    trajectory_amplitude_ranges: tuple[tuple[float, float], ...]
    trajectory_period_ranges: tuple[tuple[float, float], ...]
    pivot_y_range: tuple[float, float]
    emitter_translation_ranges: tuple[tuple[float, float], ...]
    receiver_translation_ranges: tuple[tuple[float, float], ...]
    target_gain_range: tuple[float, float]
    target_rgb_ranges: tuple[tuple[float, float], ...]
    background_scatterer_count_range: tuple[int, int]
    background_reflectivity_range: tuple[float, float]
    background_rgb_ranges: tuple[tuple[float, float], ...]
    background_scale_ranges: tuple[tuple[float, float], ...]
    noise_standard_deviation_range: tuple[float, float]
    receiver_dropout_probability_range: tuple[float, float]
    sampling_seed: int


class ParametricSceneSample(NamedTuple):
    source_identity: int
    support_extents: tuple[int, ...]
    volume_identity: str
    volume_extents: tuple[int, int, int]
    target_translation: torch.Tensor
    target_rotation: torch.Tensor
    target_scale: torch.Tensor
    trajectory_phases: torch.Tensor
    trajectory_amplitudes: torch.Tensor
    trajectory_periods: torch.Tensor
    pivot_y: float
    emitter_translation: torch.Tensor
    receiver_translation: torch.Tensor
    target_gain: float
    target_rgb: torch.Tensor
    background_positions: torch.Tensor
    background_scales: torch.Tensor
    background_reflectivities: torch.Tensor
    background_rgb: torch.Tensor
    noise_standard_deviation: float
    receiver_dropout_probability: float
    sampling_seed: int
    volume_depth_capacity: int
    background_count_capacity: int


class PackedParametricSceneSamples(NamedTuple):
    """Immutable device operands for document-aware coordinate rendering."""

    source_identities: torch.Tensor
    sampling_seeds: torch.Tensor
    volume_extents: torch.Tensor
    volume_offsets: torch.Tensor
    volume_reflectivities: torch.Tensor
    inverse_target_rotations: torch.Tensor
    target_translations: torch.Tensor
    target_scales: torch.Tensor
    trajectory_phases: torch.Tensor
    trajectory_amplitudes: torch.Tensor
    trajectory_periods: torch.Tensor
    pivot_ys: torch.Tensor
    target_gains: torch.Tensor
    target_rgbs: torch.Tensor
    background_offsets: torch.Tensor
    background_positions: torch.Tensor
    background_scales: torch.Tensor
    background_reflectivities: torch.Tensor
    background_rgbs: torch.Tensor
    noise_standard_deviations: torch.Tensor
    receiver_dropout_probabilities: torch.Tensor
    volume_depth_capacity: int
    background_count_capacity: int




def _integer_ranges(values: object) -> tuple[tuple[int, int], ...]:
    match values:
        case list() as ranges:
            return tuple(integer_range(value) for value in ranges)
        case unsupported:
            raise TypeError(f"expected integer axis ranges, got {unsupported!r}")


def _float_ranges(values: object) -> tuple[tuple[float, float], ...]:
    match values:
        case list() as ranges:
            return tuple(float_range(value) for value in ranges)
        case unsupported:
            raise TypeError(f"expected floating axis ranges, got {unsupported!r}")


def _integer_triple_ranges(
    values: object,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    match _integer_ranges(values):
        case (first, second, third):
            return first, second, third
        case unsupported:
            raise TypeError(f"expected three integer axis ranges, got {unsupported!r}")


def _float_triple_ranges(
    values: object,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    match _float_ranges(values):
        case (first, second, third):
            return first, second, third
        case unsupported:
            raise TypeError(f"expected three floating axis ranges, got {unsupported!r}")


def parametric_scene_config_from_mapping(
    values: Mapping[str, object],
) -> ParametricSceneConfig:
    match values:
        case {
            "volume_identities": list() as volume_identities,
            "volume_extent_ranges": list() as volume_extent_ranges,
            "target_translation_ranges": list() as target_translation_ranges,
            "target_rotation_ranges": list() as target_rotation_ranges,
            "target_scale_ranges": list() as target_scale_ranges,
            "trajectory_amplitude_ranges": list() as trajectory_amplitude_ranges,
            "trajectory_period_ranges": list() as trajectory_period_ranges,
            "pivot_y_range": list() as pivot_y_range,
            "emitter_translation_ranges": list() as emitter_translation_ranges,
            "receiver_translation_ranges": list() as receiver_translation_ranges,
            "target_gain_range": list() as target_gain_range,
            "target_rgb_ranges": list() as target_rgb_ranges,
            "background_scatterer_count_range": list() as scatterer_count_range,
            "background_reflectivity_range": list() as background_reflectivity_range,
            "background_rgb_ranges": list() as background_rgb_ranges,
            "background_scale_ranges": list() as background_scale_ranges,
            "noise_standard_deviation_range": list() as noise_range,
            "receiver_dropout_probability_range": list() as dropout_range,
            "sampling_seed": sampling_seed_value,
            **remaining,
        } if not remaining and all(
            type(value) is str for value in volume_identities
        ):
            return ParametricSceneConfig(
                volume_identities=tuple(volume_identities),
                volume_extent_ranges=_integer_triple_ranges(volume_extent_ranges),
                target_translation_ranges=_float_triple_ranges(target_translation_ranges),
                target_rotation_ranges=_float_triple_ranges(target_rotation_ranges),
                target_scale_ranges=_float_triple_ranges(target_scale_ranges),
                trajectory_amplitude_ranges=_float_triple_ranges(trajectory_amplitude_ranges),
                trajectory_period_ranges=_float_triple_ranges(trajectory_period_ranges),
                pivot_y_range=float_range(pivot_y_range),
                emitter_translation_ranges=_float_triple_ranges(emitter_translation_ranges),
                receiver_translation_ranges=_float_triple_ranges(receiver_translation_ranges),
                target_gain_range=float_range(target_gain_range),
                target_rgb_ranges=_float_triple_ranges(target_rgb_ranges),
                background_scatterer_count_range=integer_range(scatterer_count_range),
                background_reflectivity_range=float_range(background_reflectivity_range),
                background_rgb_ranges=_float_triple_ranges(background_rgb_ranges),
                background_scale_ranges=_float_triple_ranges(background_scale_ranges),
                noise_standard_deviation_range=float_range(noise_range),
                receiver_dropout_probability_range=float_range(dropout_range),
                sampling_seed=literal_integer(
                    sampling_seed_value,
                    "parametric scene sampling seed",
                ),
            )
        case unsupported:
            raise TypeError(f"unsupported parametric scene configuration {unsupported!r}")


def _sample_integer(
    value_range: tuple[int, int],
    generator: torch.Generator,
    device: torch.device,
) -> int:
    return int(
        torch.randint(
            value_range[0],
            value_range[1] + 1,
            (),
            generator=generator,
            device=device,
        ).to("cpu")
    )


def sample_float(
    value_range: tuple[float, float],
    generator: torch.Generator,
    device: torch.device,
) -> float:
    coordinate = float(torch.rand((), generator=generator, device=device).to("cpu"))
    return value_range[0] + coordinate * (value_range[1] - value_range[0])


def _sample_vector(
    ranges: tuple[tuple[float, float], ...],
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    minimums = torch.tensor(tuple(value[0] for value in ranges), device=device)
    widths = torch.tensor(tuple(value[1] - value[0] for value in ranges), device=device)
    return minimums + torch.rand(
        len(ranges),
        generator=generator,
        device=device,
    ) * widths


def sample_parametric_scene(
    config: ParametricSceneConfig,
    support_extent_ranges: tuple[tuple[int, int], ...],
    source_identity: int,
    device: torch.device,
) -> ParametricSceneSample:
    """Select one fully explicit scene from one reproducible source identity."""

    seed = mixed_stream_seed(
        int(source_identity),
        config.sampling_seed,
        0,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    volume_ordinal = _sample_integer(
        (0, len(config.volume_identities) - 1),
        generator,
        device,
    )
    scatterer_count = _sample_integer(
        config.background_scatterer_count_range,
        generator,
        device,
    )
    background_positions = torch.rand(
        scatterer_count,
        3,
        generator=generator,
        device=device,
    )
    background_scale_minimums = torch.tensor(
        tuple(value[0] for value in config.background_scale_ranges),
        device=device,
    )
    background_scale_widths = torch.tensor(
        tuple(value[1] - value[0] for value in config.background_scale_ranges),
        device=device,
    )
    background_scales = background_scale_minimums[None] + torch.rand(
        scatterer_count,
        3,
        generator=generator,
        device=device,
    ) * background_scale_widths[None]
    background_reflectivities = torch.empty(
        scatterer_count,
        device=device,
    ).uniform_(
        config.background_reflectivity_range[0],
        config.background_reflectivity_range[1],
        generator=generator,
    )
    background_rgb_minimums = torch.tensor(
        tuple(value[0] for value in config.background_rgb_ranges),
        device=device,
    )
    background_rgb_widths = torch.tensor(
        tuple(value[1] - value[0] for value in config.background_rgb_ranges),
        device=device,
    )
    background_rgb = background_rgb_minimums[None] + torch.rand(
        scatterer_count,
        3,
        generator=generator,
        device=device,
    ) * background_rgb_widths[None]
    return ParametricSceneSample(
        source_identity=int(source_identity),
        support_extents=tuple(
            _sample_integer(value_range, generator, device)
            for value_range in support_extent_ranges
        ),
        volume_identity=config.volume_identities[volume_ordinal],
        volume_extents=tuple(
            _sample_integer(value_range, generator, device)
            for value_range in config.volume_extent_ranges
        ),
        target_translation=_sample_vector(
            config.target_translation_ranges,
            generator,
            device,
        ),
        target_rotation=_sample_vector(
            config.target_rotation_ranges,
            generator,
            device,
        ),
        target_scale=_sample_vector(
            config.target_scale_ranges,
            generator,
            device,
        ),
        trajectory_phases=torch.rand(3, generator=generator, device=device)
        * (2.0 * math.pi),
        trajectory_amplitudes=_sample_vector(
            config.trajectory_amplitude_ranges,
            generator,
            device,
        ),
        trajectory_periods=_sample_vector(
            config.trajectory_period_ranges,
            generator,
            device,
        ),
        pivot_y=sample_float(config.pivot_y_range, generator, device),
        emitter_translation=_sample_vector(
            config.emitter_translation_ranges,
            generator,
            device,
        ),
        receiver_translation=_sample_vector(
            config.receiver_translation_ranges,
            generator,
            device,
        ),
        target_gain=sample_float(config.target_gain_range, generator, device),
        target_rgb=_sample_vector(config.target_rgb_ranges, generator, device),
        background_positions=background_positions,
        background_scales=background_scales,
        background_reflectivities=background_reflectivities,
        background_rgb=background_rgb,
        noise_standard_deviation=sample_float(
            config.noise_standard_deviation_range,
            generator,
            device,
        ),
        receiver_dropout_probability=sample_float(
            config.receiver_dropout_probability_range,
            generator,
            device,
        ),
        sampling_seed=seed,
        volume_depth_capacity=config.volume_extent_ranges[0][1],
        background_count_capacity=config.background_scatterer_count_range[1],
    )


def cell_centres(count: int, device: torch.device) -> torch.Tensor:
    return (torch.arange(count, dtype=torch.float32, device=device) + 0.5) / count


def _smooth_minimum(left: torch.Tensor, right: torch.Tensor, width: float) -> torch.Tensor:
    weight = (0.5 + 0.5 * (right - left) / width).clamp(0.0, 1.0)
    return right + (left - right) * weight - width * weight * (1.0 - weight)


def _ellipsoid(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    radii: tuple[float, float, float],
    exponent: float = 2.0,
) -> torch.Tensor:
    normalized = (
        (x.abs() / radii[0]).pow(exponent)
        + (y.abs() / radii[1]).pow(exponent)
        + (z.abs() / radii[2]).pow(exponent)
    ).pow(1.0 / exponent)
    return (normalized - 1.0) * (radii[0] * radii[1] * radii[2]) ** (1.0 / 3.0)


def _rounded_box(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    half_extents: tuple[float, float, float],
    radius: float,
) -> torch.Tensor:
    broadcast_x, broadcast_y, broadcast_z = torch.broadcast_tensors(x, y, z)
    q = torch.stack(
        (
            broadcast_x.abs() - (half_extents[0] - radius),
            broadcast_y.abs() - (half_extents[1] - radius),
            broadcast_z.abs() - (half_extents[2] - radius),
        ),
        dim=-1,
    )
    return q.clamp_min(0.0).square().sum(-1).sqrt() + q.amax(-1).clamp_max(0.0) - radius


def _shell_values(signed_distance: torch.Tensor, width: float) -> torch.Tensor:
    return torch.exp(-(signed_distance / width).square())


def _smoothstep(values: torch.Tensor) -> torch.Tensor:
    coordinate = values.clamp(0.0, 1.0)
    return coordinate.square() * (3.0 - 2.0 * coordinate)


def _ellipsoid_inside_depth(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    centre: tuple[float, float, float],
    radii: tuple[float, float, float],
    cosine: float,
    sine: float,
) -> torch.Tensor:
    rotated_x = (x - centre[0]) * cosine + (y - centre[1]) * sine
    rotated_y = -(x - centre[0]) * sine + (y - centre[1]) * cosine
    radius = torch.sqrt(
        (rotated_x / radii[0]).square()[None]
        + (rotated_y / radii[1]).square()[None]
        + ((z - centre[2]) / radii[2]).square()
    )
    return (1.0 - radius) * min(radii)


def _material_values(
    depth_field: torch.Tensor,
    shell: float,
    core: float,
    length: float,
    softness: float,
) -> torch.Tensor:
    value = core + (shell - core) * torch.exp(-depth_field.clamp_min(0.0) / length)
    alpha = (depth_field / softness).clamp(0.0, 1.0)
    return torch.where(depth_field > 0.0, value * alpha, torch.zeros_like(value))


def _opus_a_reflectivity(
    extents: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    depth, height, width = extents
    x = (cell_centres(width, device) * opus_a_volume.REF_W).view(1, 1, width)
    y = (cell_centres(height, device) * opus_a_volume.REF_H).view(1, height, 1)
    z = (cell_centres(depth, device) * opus_a_volume.REF_D).view(depth, 1, 1)
    angle = math.radians(opus_a_volume.BODY_ANG_DEG)
    cosine, sine = math.cos(angle), math.sin(angle)
    dx, dy = x - opus_a_volume.BODY_CX, y - opus_a_volume.BODY_CY
    torso = _ellipsoid(
        dx * cosine + dy * sine,
        -dx * sine + dy * cosine,
        z - opus_a_volume.BODY_CZ,
        (opus_a_volume.BODY_A, opus_a_volume.BODY_B, opus_a_volume.BODY_DZ),
        opus_a_volume.BODY_N,
    )
    head = _ellipsoid(
        x - opus_a_volume.HEAD_C[0],
        y - opus_a_volume.HEAD_C[1],
        z - opus_a_volume.HEAD_C[2],
        opus_a_volume.HEAD_R,
    )
    body = _smooth_minimum(torso, head, opus_a_volume.K_HEAD)
    leg_a = _ellipsoid(
        x - opus_a_volume.LEG_A_C[0], y - opus_a_volume.LEG_A_C[1], z - opus_a_volume.LEG_A_C[2], opus_a_volume.LEG_A_R
    )
    leg_b = _ellipsoid(
        x - opus_a_volume.LEG_B_C[0], y - opus_a_volume.LEG_B_C[1], z - opus_a_volume.LEG_B_C[2], opus_a_volume.LEG_B_R
    )
    legs = _smooth_minimum(leg_a, leg_b, 12.0)
    pack = _rounded_box(
        x - opus_a_volume.PACK_C[0], y - opus_a_volume.PACK_C[1], z - opus_a_volume.PACK_C[2], opus_a_volume.PACK_H, opus_a_volume.PACK_ROUND
    )
    visor = _ellipsoid(
        x - opus_a_volume.VISOR_C[0], y - opus_a_volume.VISOR_C[1], z - opus_a_volume.VISOR_C[2], opus_a_volume.VISOR_R
    )
    solid = _smooth_minimum(
        _smooth_minimum(_smooth_minimum(body, legs, opus_a_volume.K_LEG), pack, opus_a_volume.K_PACK),
        visor,
        14.0,
    )
    inside = solid < 0.0
    output = torch.where(
        inside,
        opus_a_volume.BODY_CORE
        + opus_a_volume.BODY_SHELL
        * _shell_values(_smooth_minimum(body, pack, opus_a_volume.K_PACK), opus_a_volume.SHELL_W),
        torch.zeros_like(solid),
    )
    output = torch.where(
        inside & (legs < torch.minimum(body, pack) + 6.0),
        opus_a_volume.LEG_CORE + opus_a_volume.LEG_SHELL * _shell_values(legs, 22.0),
        output,
    )
    output = torch.where(
        inside & (pack < torch.minimum(body, legs) + 6.0),
        opus_a_volume.PACK_CORE + opus_a_volume.PACK_SHELL * _shell_values(pack, 20.0),
        output,
    )
    rim = inside & (visor > -8.0) & (visor < 16.0) & (
        z < opus_a_volume.VISOR_C[2] + opus_a_volume.VISOR_R[2] * 0.85
    )
    output = torch.where(rim, output.new_tensor(opus_a_volume.RIM_VALUE), output)
    return torch.where(
        inside & (visor < -8.0),
        opus_a_volume.VISOR_CORE + opus_a_volume.VISOR_SHELL * _shell_values(visor, 18.0),
        output,
    ).clamp(0.0, 1.0)


def _polygon_signed_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    vertices: list[tuple[float, float]],
) -> torch.Tensor:
    points = torch.tensor(vertices, dtype=torch.float32, device=x.device)
    starts, stops = points, points.roll(-1, 0)
    edge = stops - starts
    dx, dy = x[..., None] - starts[:, 0], y[..., None] - starts[:, 1]
    fraction = ((dx * edge[:, 0] + dy * edge[:, 1]) / edge.square().sum(1)).clamp(0.0, 1.0)
    distance = torch.sqrt(
        (dx - fraction * edge[:, 0]).square()
        + (dy - fraction * edge[:, 1]).square()
    ).amin(-1)
    straddles = (starts[:, 1] > y[..., None]) != (stops[:, 1] > y[..., None])
    edge_y = torch.where(
        edge[:, 1].ne(0.0),
        edge[:, 1],
        torch.ones_like(edge[:, 1]),
    )
    crossing_x = starts[:, 0] + (y[..., None] - starts[:, 1]) * edge[:, 0] / edge_y
    inside = (straddles & (x[..., None] < crossing_x)).to(torch.int64).sum(-1).remainder(2).bool()
    return torch.where(inside, distance, -distance)


def _opus_b_reflectivity(
    extents: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    depth, height, width = extents
    x = (cell_centres(width, device) * opus_b_volume._IMG_W).view(1, width).expand(height, -1)
    y = (cell_centres(height, device) * opus_b_volume._IMG_H).view(height, 1).expand(-1, width)
    z = (cell_centres(depth, device) * opus_b_volume._DEPTH_PX).view(depth, 1, 1)
    body_signed = _polygon_signed_distance(x, y, opus_b_volume._BODY_PX) + opus_b_volume._OUTLINE_PX
    body_fraction = (body_signed.clamp_min(0.0) / opus_b_volume._BODY_RIM).clamp(0.0, 1.0)
    body_half = opus_b_volume._BODY_HALF * (
        1.0 - (1.0 - body_fraction).pow(opus_b_volume._BODY_SUPER)
    ).pow(1.0 / opus_b_volume._BODY_SUPER)
    pack_signed = _polygon_signed_distance(x, y, opus_b_volume._PACK_PX) + opus_b_volume._PACK_KEY_PX
    pack_fraction = (pack_signed.clamp_min(0.0) / opus_b_volume._PACK_RIM).clamp(0.0, 1.0)
    pack_half = opus_b_volume._PACK_HALF * (1.0 - (1.0 - pack_fraction).square()).sqrt()
    crease_dx, crease_dy = x - opus_b_volume._CREASE_TIP[0], y - opus_b_volume._CREASE_TIP[1]
    crease_radius, crease_angle = torch.hypot(crease_dx, crease_dy), torch.atan2(crease_dy, crease_dx)
    gap = opus_b_volume._LEG_GAP * _smoothstep(
        (crease_radius - opus_b_volume._CREASE_R0) / opus_b_volume._CREASE_RSOFT
    ) * _smoothstep(
        (crease_angle - opus_b_volume._CREASE_A0) / opus_b_volume._CREASE_ASOFT
    ) * _smoothstep(
        (opus_b_volume._CREASE_A1 - crease_angle) / opus_b_volume._CREASE_ASOFT
    )
    angle = math.radians(opus_b_volume._VISOR_ANGLE_DEG)
    cosine, sine = math.cos(angle), math.sin(angle)
    visor_x = (x - opus_b_volume._VISOR_CX) * cosine + (y - opus_b_volume._VISOR_CY) * sine
    visor_y = -(x - opus_b_volume._VISOR_CX) * sine + (y - opus_b_volume._VISOR_CY) * cosine
    lens_radius = torch.sqrt((visor_x / opus_b_volume._LENS_A).square() + (visor_y / opus_b_volume._LENS_B).square())
    axial = body_half[None] - (z - opus_b_volume._BODY_ZC).abs()
    groove = torch.where(
        gap[None] > 0.0,
        (z - opus_b_volume._LEG_ZC).abs() - gap[None],
        torch.full_like(axial, torch.inf),
    )
    body_depth = torch.minimum(torch.minimum(body_signed[None], axial), groove)
    head_depth = _ellipsoid_inside_depth(
        x, y, z,
        (opus_b_volume._VISOR_CX, opus_b_volume._VISOR_CY, opus_b_volume._HEAD_ZC),
        (opus_b_volume._HEAD_A, opus_b_volume._HEAD_B, opus_b_volume._HEAD_C),
        cosine, sine,
    )
    body_depth = torch.maximum(body_depth, head_depth)
    softness = max(
        opus_b_volume._IMG_W / width,
        opus_b_volume._IMG_H / height,
        opus_b_volume._DEPTH_PX / depth,
    ) * 0.5
    output = _material_values(
        body_depth, opus_b_volume._BODY_SHELL, opus_b_volume._BODY_CORE, opus_b_volume._SHELL_LEN, softness
    )
    inset = (lens_radius > 1.0) & (lens_radius < 1.28)
    output = torch.where(
        (z < opus_b_volume._BODY_ZC) & inset[None],
        output * opus_b_volume._INSET_GAIN,
        output,
    )
    pack_depth = torch.minimum(pack_signed[None], pack_half[None] - (z - opus_b_volume._PACK_ZC).abs())
    output = torch.maximum(
        output,
        _material_values(pack_depth, opus_b_volume._PACK_SHELL, opus_b_volume._PACK_CORE, opus_b_volume._SHELL_LEN, softness),
    )
    lens_depth = _ellipsoid_inside_depth(
        x, y, z,
        (opus_b_volume._VISOR_CX, opus_b_volume._VISOR_CY, opus_b_volume._LENS_ZC),
        (opus_b_volume._LENS_A, opus_b_volume._LENS_B, opus_b_volume._LENS_C),
        cosine, sine,
    )
    lens = _material_values(
        lens_depth, opus_b_volume._LENS_SHELL, opus_b_volume._LENS_CORE, 18.0, softness
    )
    return torch.where(lens_depth > 0.0, lens, output).clamp(0.0, 1.0)


def _reflectivity_volume(sample: ParametricSceneSample, device: torch.device) -> torch.Tensor:
    match sample.volume_identity:
        case "opus_a_v1":
            return _opus_a_reflectivity(sample.volume_extents, device)
        case "opus_b_v1":
            return _opus_b_reflectivity(sample.volume_extents, device)
        case unsupported:
            raise TypeError(f"unsupported scene volume identity {unsupported!r}")


def _rotation_matrix(angles: torch.Tensor) -> torch.Tensor:
    x, y, z = angles.unbind(0)
    one, zero = torch.ones_like(x), torch.zeros_like(x)
    rx = torch.stack((one, zero, zero, zero, x.cos(), -x.sin(), zero, x.sin(), x.cos())).view(3, 3)
    ry = torch.stack((y.cos(), zero, y.sin(), zero, one, zero, -y.sin(), zero, y.cos())).view(3, 3)
    rz = torch.stack((z.cos(), -z.sin(), zero, z.sin(), z.cos(), zero, zero, zero, one)).view(3, 3)
    return rz @ ry @ rx


def pack_parametric_scene_samples(
    samples: tuple[ParametricSceneSample, ...],
    device: torch.device,
    *,
    volume_depth_capacity: int,
    background_count_capacity: int,
) -> PackedParametricSceneSamples:
    """Resolve variable scene relations once into one packed render product."""

    volume_extents = torch.tensor(
        tuple(sample.volume_extents for sample in samples),
        dtype=torch.int64,
        device=device,
    )
    volume_offsets = exclusive_prefix_offsets(torch.prod(volume_extents, dim=1))
    background_counts = torch.tensor(
        tuple(sample.background_positions.shape[0] for sample in samples),
        dtype=torch.int64,
        device=device,
    )
    background_offsets = exclusive_prefix_offsets(background_counts)
    return PackedParametricSceneSamples(
        source_identities=torch.tensor(
            tuple(sample.source_identity for sample in samples),
            dtype=torch.int64,
            device=device,
        ),
        sampling_seeds=torch.tensor(
            tuple(sample.sampling_seed for sample in samples),
            dtype=torch.int64,
            device=device,
        ),
        volume_extents=volume_extents,
        volume_offsets=volume_offsets,
        volume_reflectivities=torch.cat(
            tuple(
                _reflectivity_volume(sample, device).reshape(-1)
                for sample in samples
            )
        ),
        inverse_target_rotations=torch.stack(
            tuple(
                _rotation_matrix(sample.target_rotation).transpose(0, 1)
                for sample in samples
            )
        ),
        target_translations=torch.stack(
            tuple(sample.target_translation for sample in samples)
        ),
        target_scales=torch.stack(tuple(sample.target_scale for sample in samples)),
        trajectory_phases=torch.stack(
            tuple(sample.trajectory_phases for sample in samples)
        ),
        trajectory_amplitudes=torch.stack(
            tuple(sample.trajectory_amplitudes for sample in samples)
        ),
        trajectory_periods=torch.stack(
            tuple(sample.trajectory_periods for sample in samples)
        ),
        pivot_ys=torch.tensor(
            tuple(sample.pivot_y for sample in samples),
            dtype=torch.float32,
            device=device,
        ),
        target_gains=torch.tensor(
            tuple(sample.target_gain for sample in samples),
            dtype=torch.float32,
            device=device,
        ),
        target_rgbs=torch.stack(tuple(sample.target_rgb for sample in samples)),
        background_offsets=background_offsets,
        background_positions=torch.cat(
            tuple(sample.background_positions for sample in samples)
        ),
        background_scales=torch.cat(
            tuple(sample.background_scales for sample in samples)
        ),
        background_reflectivities=torch.cat(
            tuple(sample.background_reflectivities for sample in samples)
        ),
        background_rgbs=torch.cat(
            tuple(sample.background_rgb for sample in samples)
        ),
        noise_standard_deviations=torch.tensor(
            tuple(sample.noise_standard_deviation for sample in samples),
            dtype=torch.float32,
            device=device,
        ),
        receiver_dropout_probabilities=torch.tensor(
            tuple(sample.receiver_dropout_probability for sample in samples),
            dtype=torch.float32,
            device=device,
        ),
        volume_depth_capacity=volume_depth_capacity,
        background_count_capacity=background_count_capacity,
    )


def render_packed_parametric_volume_positions(
    scenes: PackedParametricSceneSamples,
    documents: torch.Tensor,
    time_positions: torch.Tensor,
    volume_positions: torch.Tensor,
) -> torch.Tensor:
    """Render one device-packed relation of document/native-volume positions."""

    return render_packed_parametric_positions(
        scenes,
        documents.to(dtype=torch.int64, device=volume_positions.device),
        time_positions.to(dtype=torch.int64, device=volume_positions.device),
        volume_positions,
    )


def render_parametric_volume_positions(
    sample: ParametricSceneSample,
    time_positions: torch.Tensor,
    volume_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Render aligned time/native-volume positions of one procedural scene.

    ``volume_positions`` are C-order ordinals in ``sample.volume_extents``.
    This is the one coordinate-addressable renderer used by complete and sparse
    acquisition; request order and repeated coordinates are preserved.
    """

    positions = volume_positions.to(dtype=torch.int64, device=device)
    return render_packed_parametric_volume_positions(
        pack_parametric_scene_samples(
            (sample,),
            device,
            volume_depth_capacity=sample.volume_depth_capacity,
            background_count_capacity=sample.background_count_capacity,
        ),
        torch.zeros_like(positions),
        time_positions,
        positions,
    )


def render_parametric_volume_at_times(
    sample: ParametricSceneSample,
    time_positions: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Project requested times through the one coordinate renderer."""

    times = time_positions.to(dtype=torch.int64, device=device)
    volume_count = math.prod(sample.volume_extents)
    return render_parametric_volume_positions(
        sample,
        times.repeat_interleave(volume_count),
        torch.arange(
            volume_count,
            dtype=torch.int64,
            device=device,
        ).repeat(times.shape[0]),
        device,
    ).reshape(times.shape[0], *sample.volume_extents, 3)


__all__ = [
    "PackedParametricSceneSamples",
    "ParametricSceneConfig",
    "ParametricSceneSample",
    "pack_parametric_scene_samples",
    "parametric_scene_config_from_mapping",
    "render_packed_parametric_volume_positions",
    "render_packed_motion_depth_max",
    "render_parametric_volume_at_times",
    "render_parametric_volume_positions",
    "sample_parametric_scene",
]
