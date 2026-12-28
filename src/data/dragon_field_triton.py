"""One-pass CUDA evaluation of packed continuous dragon-view fields."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from src.data.sources.dragon import (
    DRAGON_FIELD_RASTER_BLOCK,
    DRAGON_ICOSAHEDRON_INRADIUS,
    DRAGON_ROLL_INNER_RADIUS,
    DRAGON_ROLL_OUTER_RADIUS,
    DRAGON_SHEET_HEIGHT,
    DRAGON_SHELL_HALF_THICKNESS,
    DRAGON_SHELL_SOFTNESS,
    DragonExecutionGeometry,
    PackedDragonLatticeExecution,
    PARAM_NAMES,
)
from src.data.finite_schedule import TAU
from src.data.ragged_search_triton import find_ragged_segment

_TAU_TL = tl.constexpr(TAU)


_TURNS = PARAM_NAMES.index("turns")
_AMPLITUDE = PARAM_NAMES.index("amplitude")
_QUATERNION = PARAM_NAMES.index("quat0")
_OFFSET = PARAM_NAMES.index("off")
_ANGLE = PARAM_NAMES.index("theta")
_SCALE = PARAM_NAMES.index("sx")
_SHEAR = PARAM_NAMES.index("shear")
_TRANSLATION = PARAM_NAMES.index("tx")
_COLORS = PARAM_NAMES.index("c0")
_PHASE = PARAM_NAMES.index("gphase")


@triton.jit(do_not_specialize=[
    "block_origin",
    "document_origin",
    "document_count",
])
def _dragon_field_packed_lattice_kernel(
    lattice_block_offsets,
    lattice_document_offsets,
    lattice_heights,
    lattice_widths,
    parameters,
    crinkle,
    planes,
    output,
    block_origin,
    document_origin,
    document_count,
    parameter_stride: tl.constexpr,
    turns_position: tl.constexpr,
    amplitude_position: tl.constexpr,
    quaternion_position: tl.constexpr,
    offset_position: tl.constexpr,
    angle_position: tl.constexpr,
    scale_position: tl.constexpr,
    shear_position: tl.constexpr,
    translation_position: tl.constexpr,
    colors_position: tl.constexpr,
    phase_position: tl.constexpr,
    sheet_height: tl.constexpr,
    roll_inner_radius: tl.constexpr,
    roll_outer_radius: tl.constexpr,
    shell_half_thickness: tl.constexpr,
    shell_softness: tl.constexpr,
    icosahedron_inradius: tl.constexpr,
    crinkle_resolution: tl.constexpr,
    winding_count: tl.constexpr,
    plane_count: tl.constexpr,
    block: tl.constexpr,
):
    lane = tl.arange(0, block)
    program = tl.program_id(0)
    source_program = program + block_origin
    document = find_ragged_segment(
        lattice_block_offsets,
        document_count,
        source_program + tl.zeros((1,), tl.int64),
        tl.full((1,), True, tl.int1),
    )
    document_block_start = tl.load(lattice_block_offsets + document)
    local_point = (source_program - document_block_start) * block + lane
    document_start = (
        tl.load(lattice_document_offsets + document) - document_origin
    )
    document_stop = (
        tl.load(lattice_document_offsets + document + 1) - document_origin
    )
    point = document_start + local_point
    live_point = point < document_stop
    height = tl.load(lattice_heights + document).to(tl.float32)
    width = tl.load(lattice_widths + document).to(tl.float32)
    column = local_point % width.to(tl.int32)
    row = local_point // width.to(tl.int32)
    horizontal_scale = tl.sqrt(width / height)
    vertical_scale = tl.sqrt(height / width)
    x = (
        -1.0 + 2.0 * column.to(tl.float32) / (width - 1.0)
    ) * horizontal_scale
    y = (
        -1.0 + 2.0 * row.to(tl.float32) / (height - 1.0)
    ) * vertical_scale
    document = document + tl.zeros((block,), tl.int32)
    parameter = parameters + document * parameter_stride

    selected_turns = tl.load(parameter + turns_position)
    selected_amplitude = tl.load(parameter + amplitude_position)
    qw = tl.load(parameter + quaternion_position)
    qx = tl.load(parameter + quaternion_position + 1)
    qy = tl.load(parameter + quaternion_position + 2)
    qz = tl.load(parameter + quaternion_position + 3)
    inverse_qnorm = tl.rsqrt(
        qw * qw + qx * qx + qy * qy + qz * qz
    )
    qw *= inverse_qnorm
    qx *= inverse_qnorm
    qy *= inverse_qnorm
    qz *= inverse_qnorm
    offset = tl.load(parameter + offset_position)
    angle = tl.load(parameter + angle_position)
    scale_x = tl.load(parameter + scale_position)
    scale_y = tl.load(parameter + scale_position + 1)
    shear = tl.load(parameter + shear_position)
    translate_x = tl.load(parameter + translation_position)
    translate_y = tl.load(parameter + translation_position + 1)
    sine = tl.sin(angle)
    cosine = tl.cos(angle)
    plane_x = (
        x * cosine * scale_x
        + y * (-sine * scale_x + shear)
        + translate_x
    )
    plane_y = (
        x * sine * scale_y
        + y * cosine * scale_y
        + translate_y
    )

    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qw * qz)
    r02 = 2.0 * (qx * qz + qw * qy)
    r10 = 2.0 * (qx * qy + qw * qz)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qw * qx)
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    px = plane_x * r00 + plane_y * r01 + offset * r02
    py = plane_x * r10 + plane_y * r11 + offset * r12
    pz = plane_x * r20 + plane_y * r21 + offset * r22

    rho = tl.sqrt(px * px + py * py)
    theta = libdevice.atan2(py, px)
    theta = tl.where(theta < 0.0, theta + _TAU_TL, theta)
    vertical = tl.maximum(
        0.0,
        tl.minimum(1.0, pz / sheet_height + 0.5),
    )
    best = tl.full((block,), float("inf"), tl.float32)
    grid_scale = crinkle_resolution - 1
    for winding in range(winding_count):
        u = (
            theta + _TAU_TL * winding
        ) / (selected_turns * _TAU_TL)
        winding_live = (u >= 0.0) & (u <= 1.0)
        bounded_u = tl.maximum(0.0, tl.minimum(1.0, u))
        grid_u = bounded_u * grid_scale
        grid_v = vertical * grid_scale
        row0 = grid_u.to(tl.int32)
        column0 = grid_v.to(tl.int32)
        row1 = tl.minimum(row0 + 1, grid_scale)
        column1 = tl.minimum(column0 + 1, grid_scale)
        row_fraction = grid_u - row0
        column_fraction = grid_v - column0
        top = (
            tl.load(crinkle + row0 * crinkle_resolution + column0)
            * (1.0 - column_fraction)
            + tl.load(crinkle + row0 * crinkle_resolution + column1)
            * column_fraction
        )
        bottom = (
            tl.load(crinkle + row1 * crinkle_resolution + column0)
            * (1.0 - column_fraction)
            + tl.load(crinkle + row1 * crinkle_resolution + column1)
            * column_fraction
        )
        crinkle_value = (
            top * (1.0 - row_fraction)
            + bottom * row_fraction
        )
        radius = (
            roll_inner_radius
            + (roll_outer_radius - roll_inner_radius)
            * bounded_u
            + selected_amplitude * crinkle_value
        )
        candidate = tl.where(winding_live, rho - radius, float("inf"))
        best = tl.where(tl.abs(candidate) < tl.abs(best), candidate, best)

    coverage = tl.maximum(
        0.0,
        tl.minimum(
            1.0,
            (shell_half_thickness - tl.abs(best)) / shell_softness,
        ),
    )
    inside = live_point
    for plane in range(plane_count):
        normal = planes + plane * 3
        projection = (
            px * tl.load(normal)
            + py * tl.load(normal + 1)
            + pz * tl.load(normal + 2)
        )
        inside &= projection <= icosahedron_inradius
    signed_coverage = (
        tl.where(best > 0.0, 1.0, tl.where(best < 0.0, -1.0, 0.0))
        * coverage
        * inside
    )

    phase = (
        tl.load(parameter + phase_position)
        + x * tl.load(parameter + phase_position + 1)
        + y * tl.load(parameter + phase_position + 2)
    )
    blend = 0.5 + 0.5 * tl.sin(phase)
    alpha = tl.minimum(1.0, tl.abs(signed_coverage))
    positive = signed_coverage > 0.0
    for channel in range(3):
        positive_color = tl.load(parameter + colors_position + channel)
        negative_color = tl.load(parameter + colors_position + 3 + channel)
        background0 = tl.load(parameter + colors_position + 6 + channel)
        background1 = tl.load(parameter + colors_position + 9 + channel)
        background = background0 * (1.0 - blend) + background1 * blend
        foreground = tl.where(positive, positive_color, negative_color)
        value = background * (1.0 - alpha) + foreground * alpha
        tl.store(output + point * 3 + channel, value, mask=live_point)


def sample_packed_lattices(
    geometry: DragonExecutionGeometry,
    parameters: torch.Tensor,
    execution: PackedDragonLatticeExecution,
) -> torch.Tensor:
    """Evaluate ragged rectangular fields in one coordinate-native launch."""

    device = parameters.device
    block_origin = execution.block_offset_values[execution.document_begin]
    block_limit = execution.block_offset_values[execution.document_limit]
    document_origin = execution.document_offset_values[
        execution.document_begin
    ]
    document_limit = execution.document_offset_values[
        execution.document_limit
    ]
    output = torch.empty(
        (document_limit - document_origin, 3),
        dtype=parameters.dtype,
        device=device,
    )
    _dragon_field_packed_lattice_kernel[(
        block_limit - block_origin,
    )](
        execution.block_offsets,
        execution.document_offsets,
        execution.heights,
        execution.widths,
        parameters,
        geometry.crinkle_grid,
        geometry.planes,
        output,
        block_origin=block_origin,
        document_origin=document_origin,
        document_count=execution.heights.shape[0],
        parameter_stride=parameters.shape[1],
        turns_position=_TURNS,
        amplitude_position=_AMPLITUDE,
        quaternion_position=_QUATERNION,
        offset_position=_OFFSET,
        angle_position=_ANGLE,
        scale_position=_SCALE,
        shear_position=_SHEAR,
        translation_position=_TRANSLATION,
        colors_position=_COLORS,
        phase_position=_PHASE,
        sheet_height=DRAGON_SHEET_HEIGHT,
        roll_inner_radius=DRAGON_ROLL_INNER_RADIUS,
        roll_outer_radius=DRAGON_ROLL_OUTER_RADIUS,
        shell_half_thickness=DRAGON_SHELL_HALF_THICKNESS,
        shell_softness=DRAGON_SHELL_SOFTNESS,
        icosahedron_inradius=DRAGON_ICOSAHEDRON_INRADIUS,
        crinkle_resolution=geometry.crinkle_grid.shape[0],
        winding_count=geometry.winding_count,
        plane_count=geometry.planes.shape[0],
        block=DRAGON_FIELD_RASTER_BLOCK,
        num_warps=8,
    )
    return output


__all__ = [
    "sample_packed_lattices",
]
