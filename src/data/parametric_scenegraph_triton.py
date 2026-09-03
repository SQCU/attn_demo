"""Packed coordinate rendering kernels for immutable parametric scenes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .ragged_search_triton import find_ragged_segment


@triton.jit
def _render_scene_coordinate(
    document,
    time,
    x,
    y,
    z,
    live,
    volume_extents,
    volume_offsets,
    volume_reflectivities,
    inverse_target_rotations,
    target_translations,
    target_scales,
    trajectory_phases,
    trajectory_amplitudes,
    trajectory_periods,
    pivot_ys,
    target_gains,
    target_rgbs,
    background_offsets,
    background_positions,
    background_scales,
    background_reflectivities,
    background_rgbs,
    BACKGROUND_CAPACITY: tl.constexpr,
):
    parameter = document * 3
    depth = tl.load(volume_extents + parameter, mask=live, other=1)
    height = tl.load(volume_extents + parameter + 1, mask=live, other=1)
    width = tl.load(volume_extents + parameter + 2, mask=live, other=1)
    phase_x = tl.load(trajectory_phases + parameter, mask=live, other=0.0)
    phase_y = tl.load(trajectory_phases + parameter + 1, mask=live, other=0.0)
    phase_z = tl.load(trajectory_phases + parameter + 2, mask=live, other=0.0)
    amplitude_x = tl.load(
        trajectory_amplitudes + parameter, mask=live, other=0.0
    )
    amplitude_y = tl.load(
        trajectory_amplitudes + parameter + 1, mask=live, other=0.0
    )
    amplitude_z = tl.load(
        trajectory_amplitudes + parameter + 2, mask=live, other=0.0
    )
    period_x = tl.load(trajectory_periods + parameter, mask=live, other=1.0)
    period_y = tl.load(
        trajectory_periods + parameter + 1, mask=live, other=1.0
    )
    period_z = tl.load(
        trajectory_periods + parameter + 2, mask=live, other=1.0
    )
    angle_x = 6.283185307179586 * time / period_x + phase_x
    angle_y = 6.283185307179586 * time / period_y + phase_y
    angle_z = 6.283185307179586 * time / period_z + phase_z
    sine_x = tl.sin(angle_x)
    sine_y = tl.sin(angle_y)
    sine_z = tl.sin(angle_z)
    world_x = (
        x
        - 0.5
        - tl.load(target_translations + parameter, mask=live, other=0.0)
        - amplitude_x * sine_x
    )
    world_y = (
        y
        - 0.5
        - tl.load(target_translations + parameter + 1, mask=live, other=0.0)
        - amplitude_y * tl.abs(sine_y)
    )
    world_z = (
        z
        - 0.5
        - tl.load(target_translations + parameter + 2, mask=live, other=0.0)
        - amplitude_z * sine_z
    )
    centred_y = world_y - tl.load(pivot_ys + document, mask=live, other=0.0)
    world_x -= amplitude_x * sine_x * centred_y
    world_z -= amplitude_z * sine_z * centred_y
    rotation = document * 9
    source_x = (
        tl.load(inverse_target_rotations + rotation, mask=live, other=0.0)
        * world_x
        + tl.load(
            inverse_target_rotations + rotation + 1, mask=live, other=0.0
        )
        * world_y
        + tl.load(
            inverse_target_rotations + rotation + 2, mask=live, other=0.0
        )
        * world_z
    )
    source_y = (
        tl.load(
            inverse_target_rotations + rotation + 3, mask=live, other=0.0
        )
        * world_x
        + tl.load(
            inverse_target_rotations + rotation + 4, mask=live, other=0.0
        )
        * world_y
        + tl.load(
            inverse_target_rotations + rotation + 5, mask=live, other=0.0
        )
        * world_z
    )
    source_z = (
        tl.load(
            inverse_target_rotations + rotation + 6, mask=live, other=0.0
        )
        * world_x
        + tl.load(
            inverse_target_rotations + rotation + 7, mask=live, other=0.0
        )
        * world_y
        + tl.load(
            inverse_target_rotations + rotation + 8, mask=live, other=0.0
        )
        * world_z
    )
    source_x = (
        source_x
        / tl.load(target_scales + parameter, mask=live, other=1.0)
        + 0.5
    )
    source_y = (
        source_y
        / tl.load(target_scales + parameter + 1, mask=live, other=1.0)
        + 0.5
    )
    source_z = (
        source_z
        / tl.load(target_scales + parameter + 2, mask=live, other=1.0)
        + 0.5
    )
    source_x = source_x * width - 0.5
    source_y = source_y * height - 0.5
    source_z = source_z * depth - 0.5
    lower_x = tl.floor(source_x).to(tl.int64)
    lower_y = tl.floor(source_y).to(tl.int64)
    lower_z = tl.floor(source_z).to(tl.int64)
    fraction_x = source_x - lower_x
    fraction_y = source_y - lower_y
    fraction_z = source_z - lower_z
    volume_origin = tl.load(volume_offsets + document, mask=live, other=0)
    reflectivity = tl.zeros(live.shape, tl.float32)
    for side_z in range(2):
        for side_y in range(2):
            for side_x in range(2):
                sample_x = lower_x + side_x
                sample_y = lower_y + side_y
                sample_z = lower_z + side_z
                inside = (
                    live
                    & (sample_x >= 0)
                    & (sample_x < width)
                    & (sample_y >= 0)
                    & (sample_y < height)
                    & (sample_z >= 0)
                    & (sample_z < depth)
                )
                bounded_x = tl.maximum(0, tl.minimum(width - 1, sample_x))
                bounded_y = tl.maximum(0, tl.minimum(height - 1, sample_y))
                bounded_z = tl.maximum(0, tl.minimum(depth - 1, sample_z))
                position = volume_origin + (
                    bounded_z * height + bounded_y
                ) * width + bounded_x
                weight_x = fraction_x if side_x else 1.0 - fraction_x
                weight_y = fraction_y if side_y else 1.0 - fraction_y
                weight_z = fraction_z if side_z else 1.0 - fraction_z
                reflectivity += tl.load(
                    volume_reflectivities + position,
                    mask=inside,
                    other=0.0,
                ) * weight_x * weight_y * weight_z
    reflectivity *= tl.load(target_gains + document, mask=live, other=0.0)
    red = reflectivity * tl.load(target_rgbs + parameter, mask=live, other=0.0)
    green = reflectivity * tl.load(
        target_rgbs + parameter + 1, mask=live, other=0.0
    )
    blue = reflectivity * tl.load(
        target_rgbs + parameter + 2, mask=live, other=0.0
    )
    background_start = tl.load(
        background_offsets + document, mask=live, other=0
    )
    background_stop = tl.load(
        background_offsets + document + 1, mask=live, other=0
    )
    for scatterer in range(BACKGROUND_CAPACITY):
        background = background_start + scatterer
        background_live = live & (background < background_stop)
        background_parameter = background * 3
        dx = (
            x
            - tl.load(
                background_positions + background_parameter,
                mask=background_live,
                other=0.0,
            )
        ) / tl.load(
            background_scales + background_parameter,
            mask=background_live,
            other=1.0,
        )
        dy = (
            y
            - tl.load(
                background_positions + background_parameter + 1,
                mask=background_live,
                other=0.0,
            )
        ) / tl.load(
            background_scales + background_parameter + 1,
            mask=background_live,
            other=1.0,
        )
        dz = (
            z
            - tl.load(
                background_positions + background_parameter + 2,
                mask=background_live,
                other=0.0,
            )
        ) / tl.load(
            background_scales + background_parameter + 2,
            mask=background_live,
            other=1.0,
        )
        weight = tl.exp(-0.5 * (dx * dx + dy * dy + dz * dz)) * tl.load(
            background_reflectivities + background,
            mask=background_live,
            other=0.0,
        )
        red += weight * tl.load(
            background_rgbs + background_parameter,
            mask=background_live,
            other=0.0,
        )
        green += weight * tl.load(
            background_rgbs + background_parameter + 1,
            mask=background_live,
            other=0.0,
        )
        blue += weight * tl.load(
            background_rgbs + background_parameter + 2,
            mask=background_live,
            other=0.0,
        )
    return tl.maximum(red, 0.0), tl.maximum(green, 0.0), tl.maximum(blue, 0.0)


@triton.jit(do_not_specialize=["position_count"])
def _render_packed_parametric_positions_kernel(
    documents,
    time_positions,
    volume_positions,
    volume_extents,
    volume_offsets,
    volume_reflectivities,
    inverse_target_rotations,
    target_translations,
    target_scales,
    trajectory_phases,
    trajectory_amplitudes,
    trajectory_periods,
    pivot_ys,
    target_gains,
    target_rgbs,
    background_offsets,
    background_positions,
    background_scales,
    background_reflectivities,
    background_rgbs,
    output,
    position_count,
    BACKGROUND_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = position < position_count
    document = tl.load(documents + position, mask=live, other=0)
    volume_position = tl.load(volume_positions + position, mask=live, other=0)
    parameter = document * 3
    depth = tl.load(volume_extents + parameter, mask=live, other=1)
    height = tl.load(volume_extents + parameter + 1, mask=live, other=1)
    width = tl.load(volume_extents + parameter + 2, mask=live, other=1)
    plane_extent = height * width
    z_ordinal = volume_position // plane_extent
    plane_position = volume_position % plane_extent
    y_ordinal = plane_position // width
    x_ordinal = plane_position % width
    red, green, blue = _render_scene_coordinate(
        document,
        tl.load(time_positions + position, mask=live, other=0).to(tl.float32),
        (x_ordinal.to(tl.float32) + 0.5) / width,
        (y_ordinal.to(tl.float32) + 0.5) / height,
        (z_ordinal.to(tl.float32) + 0.5) / depth,
        live,
        volume_extents,
        volume_offsets,
        volume_reflectivities,
        inverse_target_rotations,
        target_translations,
        target_scales,
        trajectory_phases,
        trajectory_amplitudes,
        trajectory_periods,
        pivot_ys,
        target_gains,
        target_rgbs,
        background_offsets,
        background_positions,
        background_scales,
        background_reflectivities,
        background_rgbs,
        BACKGROUND_CAPACITY,
    )
    tl.store(output + position * 3, red, mask=live)
    tl.store(output + position * 3 + 1, green, mask=live)
    tl.store(output + position * 3 + 2, blue, mask=live)


@triton.jit(do_not_specialize=["active_document_count", "position_count"])
def _render_packed_motion_depth_max_kernel(
    active_document_offsets,
    active_document_positions,
    field_positions,
    field_extents,
    volume_extents,
    volume_offsets,
    volume_reflectivities,
    inverse_target_rotations,
    target_translations,
    target_scales,
    trajectory_phases,
    trajectory_amplitudes,
    trajectory_periods,
    pivot_ys,
    target_gains,
    target_rgbs,
    background_offsets,
    background_positions,
    background_scales,
    background_reflectivities,
    background_rgbs,
    output,
    active_document_count,
    position_count,
    VOLUME_DEPTH_CAPACITY: tl.constexpr,
    DEPTH_BLOCK: tl.constexpr,
    BACKGROUND_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = position < position_count
    active_document = find_ragged_segment(
        active_document_offsets,
        active_document_count,
        position,
        live,
    )
    document = tl.load(
        active_document_positions + active_document, mask=live, other=0
    )
    field_parameter = document * 3
    field_height = tl.load(
        field_extents + field_parameter + 1, mask=live, other=1
    )
    field_width = tl.load(
        field_extents + field_parameter + 2, mask=live, other=1
    )
    field_position = tl.load(field_positions + position, mask=live, other=0)
    field_plane_extent = field_height * field_width
    time = field_position // field_plane_extent
    field_plane_position = field_position % field_plane_extent
    field_row = field_plane_position // field_width
    field_column = field_plane_position % field_width
    volume_depth = tl.load(volume_extents + field_parameter, mask=live, other=1)
    volume_height = tl.load(
        volume_extents + field_parameter + 1, mask=live, other=1
    )
    volume_width = tl.load(
        volume_extents + field_parameter + 2, mask=live, other=1
    )
    source_row = (
        (field_row.to(tl.float32) + 0.5)
        * volume_height.to(tl.float32)
        / field_height.to(tl.float32)
        - 0.5
    )
    source_column = (
        (field_column.to(tl.float32) + 0.5)
        * volume_width.to(tl.float32)
        / field_width.to(tl.float32)
        - 0.5
    )
    upper_row = tl.floor(source_row).to(tl.int64)
    left_column = tl.floor(source_column).to(tl.int64)
    lower_weight = source_row - upper_row
    right_weight = source_column - left_column
    output_red = tl.zeros(position.shape, tl.float32)
    output_green = tl.zeros(position.shape, tl.float32)
    output_blue = tl.zeros(position.shape, tl.float32)
    for vertical_side in range(2):
        for horizontal_side in range(2):
            row = tl.maximum(
                0, tl.minimum(volume_height - 1, upper_row + vertical_side)
            )
            column = tl.maximum(
                0,
                tl.minimum(volume_width - 1, left_column + horizontal_side),
            )
            vertical_weight = (
                lower_weight if vertical_side else 1.0 - lower_weight
            )
            horizontal_weight = (
                right_weight if horizontal_side else 1.0 - right_weight
            )
            depth_ordinal = tl.arange(0, DEPTH_BLOCK)[None, :]
            depth_broadcast = tl.zeros((1, DEPTH_BLOCK), tl.int64)
            depth_document = document[:, None] + depth_broadcast
            depth_live = (
                live[:, None]
                & (depth_ordinal < VOLUME_DEPTH_CAPACITY)
                & (depth_ordinal < volume_depth[:, None])
            )
            red, green, blue = _render_scene_coordinate(
                depth_document,
                time[:, None].to(tl.float32) + depth_broadcast,
                (column[:, None].to(tl.float32) + depth_broadcast + 0.5)
                / volume_width[:, None],
                (row[:, None].to(tl.float32) + depth_broadcast + 0.5)
                / volume_height[:, None],
                (depth_ordinal + 0.5) / volume_depth[:, None],
                depth_live,
                volume_extents,
                volume_offsets,
                volume_reflectivities,
                inverse_target_rotations,
                target_translations,
                target_scales,
                trajectory_phases,
                trajectory_amplitudes,
                trajectory_periods,
                pivot_ys,
                target_gains,
                target_rgbs,
                background_offsets,
                background_positions,
                background_scales,
                background_reflectivities,
                background_rgbs,
                BACKGROUND_CAPACITY,
            )
            support_red = tl.max(
                tl.where(depth_live, red, -float("inf")), axis=1
            )
            support_green = tl.max(
                tl.where(depth_live, green, -float("inf")), axis=1
            )
            support_blue = tl.max(
                tl.where(depth_live, blue, -float("inf")), axis=1
            )
            weight = vertical_weight * horizontal_weight
            output_red += support_red * weight
            output_green += support_green * weight
            output_blue += support_blue * weight
    tl.store(
        output + position * 3,
        tl.maximum(0.0, tl.minimum(1.0, output_red)),
        mask=live,
    )
    tl.store(
        output + position * 3 + 1,
        tl.maximum(0.0, tl.minimum(1.0, output_green)),
        mask=live,
    )
    tl.store(
        output + position * 3 + 2,
        tl.maximum(0.0, tl.minimum(1.0, output_blue)),
        mask=live,
    )


def render_packed_parametric_positions(
    scenes,
    documents: torch.Tensor,
    time_positions: torch.Tensor,
    volume_positions: torch.Tensor,
) -> torch.Tensor:
    positions = volume_positions.to(dtype=torch.int64)
    output = torch.empty(
        (positions.shape[0], 3), dtype=torch.float32, device=positions.device
    )
    if positions.shape[0] == 0:
        return output
    block = 128
    _render_packed_parametric_positions_kernel[(triton.cdiv(positions.shape[0], block),)](
        documents,
        time_positions,
        positions,
        scenes.volume_extents,
        scenes.volume_offsets,
        scenes.volume_reflectivities,
        scenes.inverse_target_rotations,
        scenes.target_translations,
        scenes.target_scales,
        scenes.trajectory_phases,
        scenes.trajectory_amplitudes,
        scenes.trajectory_periods,
        scenes.pivot_ys,
        scenes.target_gains,
        scenes.target_rgbs,
        scenes.background_offsets,
        scenes.background_positions,
        scenes.background_scales,
        scenes.background_reflectivities,
        scenes.background_rgbs,
        output,
        positions.shape[0],
        BACKGROUND_CAPACITY=scenes.background_count_capacity,
        BLOCK=block,
    )
    return output


def render_packed_motion_depth_max(
    scenes,
    active_document_offsets: torch.Tensor,
    active_document_positions: torch.Tensor,
    field_positions: torch.Tensor,
    field_extents: torch.Tensor,
) -> torch.Tensor:
    positions = field_positions.to(dtype=torch.int64)
    output = torch.empty(
        (positions.shape[0], 3), dtype=torch.float32, device=positions.device
    )
    if positions.shape[0] == 0:
        return output
    block = 16
    depth_block = triton.next_power_of_2(scenes.volume_depth_capacity)
    _render_packed_motion_depth_max_kernel[(triton.cdiv(positions.shape[0], block),)](
        active_document_offsets,
        active_document_positions,
        positions,
        field_extents,
        scenes.volume_extents,
        scenes.volume_offsets,
        scenes.volume_reflectivities,
        scenes.inverse_target_rotations,
        scenes.target_translations,
        scenes.target_scales,
        scenes.trajectory_phases,
        scenes.trajectory_amplitudes,
        scenes.trajectory_periods,
        scenes.pivot_ys,
        scenes.target_gains,
        scenes.target_rgbs,
        scenes.background_offsets,
        scenes.background_positions,
        scenes.background_scales,
        scenes.background_reflectivities,
        scenes.background_rgbs,
        output,
        active_document_positions.shape[0],
        positions.shape[0],
        VOLUME_DEPTH_CAPACITY=scenes.volume_depth_capacity,
        DEPTH_BLOCK=depth_block,
        BACKGROUND_CAPACITY=scenes.background_count_capacity,
        BLOCK=block,
        num_warps=4,
    )
    return output


__all__ = [
    "render_packed_motion_depth_max",
    "render_packed_parametric_positions",
]
