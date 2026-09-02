"""Continuous Dragon sheet parameters and shared renderer geometry."""

import math
from typing import NamedTuple

import torch

from src.data.sources import dragonspiral


DRAGON_SHELL_HALF_THICKNESS = 0.10
DRAGON_SHELL_SOFTNESS = 0.022
DRAGON_ROLL_INNER_RADIUS = 0.10
DRAGON_ROLL_OUTER_RADIUS = 0.99
DRAGON_SHEET_HEIGHT = 1.70
DRAGON_ICOSAHEDRON_INRADIUS = 0.7946544722917661
DRAGON_CRINKLE_DISTANCE_SCALE = 0.045


class UniformDragonParameterInterval(NamedTuple):
    """One source-declared continuous uniform interval."""

    minimum: float
    maximum: float


class DragonSheetParameterLaw(NamedTuple):
    """Continuous per-document Dragon sheet parameter laws."""

    turns: UniformDragonParameterInterval
    amplitude: UniformDragonParameterInterval


class DragonExecutionGeometry(NamedTuple):
    """Identity-independent geometry shared by every Dragon document."""

    crinkle_grid: torch.Tensor
    planes: torch.Tensor
    winding_count: int


PARAM_NAMES = (
    "turns",
    "amplitude",
    *(f"quat{index}" for index in range(4)),
    "off",
    "theta",
    "sx",
    "sy",
    "shear",
    "tx",
    "ty",
    *(f"c{index}" for index in range(12)),
    "gphase",
    "gfx",
    "gfy",
)


def _dragon_uv(*, order: int, device: torch.device) -> torch.Tensor:
    points = dragonspiral.dragon_points(order).to(
        device=device,
        dtype=torch.float32,
    )
    points = points - points.amin(dim=0)
    return points / points.amax(dim=0).clamp_min(1e-9)


def _dragon_crinkle_grid(
    device: torch.device,
    *,
    resolution: int,
    order: int,
    chunk_size: int = 200_000,
) -> torch.Tensor:
    """Evaluate the shared 2-D Dragon distance functional on its lookup grid."""

    uv = _dragon_uv(order=order, device=device)
    segment_starts = uv[:-1]
    segment_deltas = uv[1:] - segment_starts
    segment_squared_lengths = (
        (segment_deltas * segment_deltas).sum(dim=1).clamp_min(1e-12)
    )
    u, v = torch.meshgrid(
        torch.linspace(0, 1, resolution, device=device),
        torch.linspace(0, 1, resolution, device=device),
        indexing="ij",
    )
    samples = torch.stack((u.flatten(), v.flatten()), dim=1)
    distances = torch.empty(samples.shape[0], device=device)
    for start in range(0, samples.shape[0], chunk_size):
        sample_chunk = samples[start : start + chunk_size]
        from_segment_starts = (
            sample_chunk[:, None, :] - segment_starts[None, :, :]
        )
        fractions = (
            (from_segment_starts * segment_deltas[None, :, :]).sum(dim=2)
            / segment_squared_lengths[None, :]
        ).clamp(0, 1)
        closest = (
            segment_starts[None, :, :]
            + fractions[..., None] * segment_deltas[None, :, :]
        )
        distances[start : start + chunk_size] = (
            (sample_chunk[:, None, :] - closest)
            .norm(dim=2)
            .amin(dim=1)
        )
    return (
        1.0
        - 2.0
        * (distances / DRAGON_CRINKLE_DISTANCE_SCALE).clamp(0.0, 1.0)
    ).reshape(resolution, resolution)


def _icosahedron_planes(
    device: torch.device,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    vertices, faces = dragonspiral.icosahedron()
    normals = vertices[faces].mean(dim=1)
    return (normals / normals.norm(dim=1, keepdim=True)).to(
        device=device,
        dtype=dtype,
    )


def dragon_execution_geometry(
    parameter_law: DragonSheetParameterLaw,
    device: torch.device,
    *,
    dragon_curve_order: int,
    crinkle_resolution: int,
    dtype: torch.dtype,
) -> DragonExecutionGeometry:
    """Construct the one shared crinkle/icosahedron renderer product."""

    return DragonExecutionGeometry(
        crinkle_grid=_dragon_crinkle_grid(
            device,
            resolution=crinkle_resolution,
            order=dragon_curve_order,
        ).to(dtype=dtype),
        planes=_icosahedron_planes(device, dtype=dtype),
        winding_count=math.ceil(parameter_law.turns.maximum),
    )


def _uniform_interval_draws(
    interval: UniformDragonParameterInterval,
    draws: torch.Tensor,
) -> torch.Tensor:
    return interval.minimum + (interval.maximum - interval.minimum) * draws


def draw_params(
    count: int,
    parameter_law: DragonSheetParameterLaw,
    seed: int,
) -> torch.Tensor:
    """Draw every continuous scalar defining a Dragon view."""

    generator = torch.Generator().manual_seed(seed)
    sheet_draws = torch.rand(count, 2, generator=generator)
    turns = _uniform_interval_draws(parameter_law.turns, sheet_draws[:, 0])
    amplitudes = _uniform_interval_draws(
        parameter_law.amplitude,
        sheet_draws[:, 1],
    )
    quaternion = torch.randn(count, 4, generator=generator)
    offset = 0.5 * torch.rand(count, generator=generator) - 0.25
    angle = 2.0 * torch.pi * torch.rand(count, generator=generator)
    scale = torch.exp(torch.rand(count, 2, generator=generator) * 0.9 - 0.45)
    shear = 0.5 * torch.rand(count, generator=generator) - 0.25
    translation = 0.7 * torch.rand(count, 2, generator=generator) - 0.35
    colors = torch.rand(count, 4, 3, generator=generator)
    phase = 2.0 * torch.pi * torch.rand(count, generator=generator)
    phase_gradient = torch.randn(count, 2, generator=generator)
    return torch.cat(
        (
            turns[:, None],
            amplitudes[:, None],
            quaternion,
            offset[:, None],
            angle[:, None],
            scale,
            shear[:, None],
            translation,
            colors.reshape(count, -1),
            phase[:, None],
            phase_gradient,
        ),
        dim=1,
    )


__all__ = [
    "DRAGON_ICOSAHEDRON_INRADIUS",
    "DRAGON_ROLL_INNER_RADIUS",
    "DRAGON_ROLL_OUTER_RADIUS",
    "DRAGON_SHEET_HEIGHT",
    "DRAGON_SHELL_HALF_THICKNESS",
    "DRAGON_SHELL_SOFTNESS",
    "DragonExecutionGeometry",
    "DragonSheetParameterLaw",
    "PARAM_NAMES",
    "UniformDragonParameterInterval",
    "dragon_execution_geometry",
    "draw_params",
]
