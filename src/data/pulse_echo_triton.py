"""Trace-grouped selected-coordinate pulse acquisition."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .finite_schedule import TAU
from .parametric_scenegraph_triton import render_scene_coordinate

_TAU_TL = tl.constexpr(TAU)


@triton.jit(do_not_specialize=["trace_count"])
def _packed_pulse_echo_trace_kernel(
    trace_documents,
    trace_pulses,
    trace_receivers,
    trace_row_offsets,
    requested_fast_times,
    field_extents,
    elevation_pitches,
    azimuth_pitches,
    waveform_offsets,
    waveforms,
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
    emitter_translations,
    receiver_translations,
    output,
    trace_count,
    RANGE_MINIMUM: tl.constexpr,
    RANGE_WIDTH: tl.constexpr,
    CARRIER_CYCLES: tl.constexpr,
    SENSOR_RED: tl.constexpr,
    SENSOR_GREEN: tl.constexpr,
    SENSOR_BLUE: tl.constexpr,
    BACKGROUND_CAPACITY: tl.constexpr,
    FAST_BLOCK: tl.constexpr,
    VOXEL_TILE: tl.constexpr,
):
    trace = tl.program_id(0)
    tile = tl.program_id(1)
    trace_live = trace < trace_count
    document = tl.load(trace_documents + trace, mask=trace_live, other=0)
    pulse = tl.load(trace_pulses + trace, mask=trace_live, other=0)
    receiver_element = tl.load(
        trace_receivers + trace, mask=trace_live, other=0
    )
    field_parameter = document * 4
    fast_count = tl.load(
        field_extents + field_parameter + 1, mask=trace_live, other=1
    )
    elevation_count = tl.load(
        field_extents + field_parameter + 2, mask=trace_live, other=1
    )
    azimuth_count = tl.load(
        field_extents + field_parameter + 3, mask=trace_live, other=1
    )
    scene_parameter = document * 3
    depth = tl.load(volume_extents + scene_parameter, mask=trace_live, other=1)
    height = tl.load(
        volume_extents + scene_parameter + 1, mask=trace_live, other=1
    )
    width = tl.load(
        volume_extents + scene_parameter + 2, mask=trace_live, other=1
    )
    voxel_count = depth * height * width
    voxel = tile * VOXEL_TILE + tl.arange(0, VOXEL_TILE)
    voxel_live = trace_live & (voxel < voxel_count)
    plane_extent = height * width
    voxel_depth = voxel // plane_extent
    plane_position = voxel % plane_extent
    voxel_row = plane_position // width
    voxel_column = plane_position % width
    scene_x = (voxel_column.to(tl.float32) + 0.5) / width
    scene_y = (voxel_row.to(tl.float32) + 0.5) / height
    scene_z = (voxel_depth.to(tl.float32) + 0.5) / depth
    physical_x = scene_x - 0.5
    physical_y = scene_y - 0.5
    physical_z = scene_z + 0.25

    elevation_position = receiver_element // azimuth_count
    azimuth_position = receiver_element % azimuth_count
    elevation = (
        elevation_position.to(tl.float32)
        - 0.5 * (elevation_count.to(tl.float32) - 1.0)
    ) * tl.load(elevation_pitches + document, mask=trace_live, other=0.0)
    azimuth = (
        azimuth_position.to(tl.float32)
        - 0.5 * (azimuth_count.to(tl.float32) - 1.0)
    ) * tl.load(azimuth_pitches + document, mask=trace_live, other=0.0)
    emitter_x = tl.load(
        emitter_translations + scene_parameter, mask=trace_live, other=0.0
    )
    emitter_y = tl.load(
        emitter_translations + scene_parameter + 1,
        mask=trace_live,
        other=0.0,
    )
    emitter_z = tl.load(
        emitter_translations + scene_parameter + 2,
        mask=trace_live,
        other=0.0,
    )
    receiver_x = (
        tl.load(
            receiver_translations + scene_parameter,
            mask=trace_live,
            other=0.0,
        )
        + azimuth
    )
    receiver_y = (
        tl.load(
            receiver_translations + scene_parameter + 1,
            mask=trace_live,
            other=0.0,
        )
        + elevation
    )
    receiver_z = tl.load(
        receiver_translations + scene_parameter + 2,
        mask=trace_live,
        other=0.0,
    )
    emitter_distance = tl.sqrt(
        (physical_x - emitter_x) * (physical_x - emitter_x)
        + (physical_y - emitter_y) * (physical_y - emitter_y)
        + (physical_z - emitter_z) * (physical_z - emitter_z)
    )
    receiver_distance = tl.sqrt(
        (physical_x - receiver_x) * (physical_x - receiver_x)
        + (physical_y - receiver_y) * (physical_y - receiver_y)
        + (physical_z - receiver_z) * (physical_z - receiver_z)
    )
    propagation_range = 0.5 * (emitter_distance + receiver_distance)
    bin_position = (
        (propagation_range - RANGE_MINIMUM)
        / RANGE_WIDTH
        * (fast_count.to(tl.float32) - 1.0)
    )
    propagation_live = (
        voxel_live
        & (bin_position >= 0.0)
        & (bin_position <= fast_count - 1)
    )
    lower_bin = tl.floor(bin_position).to(tl.int64)
    lower_bin = tl.maximum(0, tl.minimum(fast_count - 1, lower_bin))
    upper_bin = tl.minimum(fast_count - 1, lower_bin + 1)
    upper_weight = bin_position - lower_bin
    waveform_start = tl.load(
        waveform_offsets + document, mask=trace_live, other=0
    )
    waveform_stop = tl.load(
        waveform_offsets + document + 1, mask=trace_live, other=0
    )
    waveform_count = waveform_stop - waveform_start

    trace_row_start = tl.load(
        trace_row_offsets + trace, mask=trace_live, other=0
    )
    trace_row_stop = tl.load(
        trace_row_offsets + trace + 1, mask=trace_live, other=0
    )
    fast_lane = tl.arange(0, FAST_BLOCK)
    fast_row = trace_row_start + fast_lane
    fast_live = trace_live & (fast_row < trace_row_stop)
    fast_time = tl.load(
        requested_fast_times + fast_row,
        mask=fast_live,
        other=0,
    )
    lower_delay = fast_time[:, None] - lower_bin[None, :]
    upper_delay = fast_time[:, None] - upper_bin[None, :]
    lower_live = (
        fast_live[:, None]
        & propagation_live[None, :]
        & (lower_delay >= 0)
        & (lower_delay < waveform_count)
    )
    upper_live = (
        fast_live[:, None]
        & propagation_live[None, :]
        & (upper_delay >= 0)
        & (upper_delay < waveform_count)
    )
    contribution_live = lower_live | upper_live
    voxel_needed = tl.sum(contribution_live.to(tl.int32), axis=0) > 0
    lane_document = document + tl.zeros((VOXEL_TILE,), tl.int64)
    red, green, blue = render_scene_coordinate(
        lane_document,
        pulse.to(tl.float32) + tl.zeros((VOXEL_TILE,), tl.float32),
        scene_x,
        scene_y,
        scene_z,
        voxel_needed,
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
    reflectivity = red * SENSOR_RED + green * SENSOR_GREEN + blue * SENSOR_BLUE
    propagation = (
        tl.cos(_TAU_TL * CARRIER_CYCLES * propagation_range)
        / (propagation_range * propagation_range + 0.05)
        / voxel_count
    )
    lower_waveform = tl.load(
        waveforms + waveform_start + lower_delay,
        mask=lower_live,
        other=0.0,
    )
    upper_waveform = tl.load(
        waveforms + waveform_start + upper_delay,
        mask=upper_live,
        other=0.0,
    )
    convolution_weight = (
        (1.0 - upper_weight[None, :]) * lower_waveform
        + upper_weight[None, :] * upper_waveform
    )
    partial = tl.sum(
        tl.where(
            contribution_live,
            reflectivity[None, :] * propagation[None, :] * convolution_weight,
            0.0,
        ),
        axis=1,
    )
    tl.atomic_add(
        output + fast_row,
        partial,
        mask=fast_live,
        sem="relaxed",
    )


def render_packed_pulse_echo_traces(
    scenes,
    trace_documents: torch.Tensor,
    trace_pulses: torch.Tensor,
    trace_receivers: torch.Tensor,
    trace_row_offsets: torch.Tensor,
    requested_fast_times: torch.Tensor,
    field_extents: torch.Tensor,
    elevation_pitches: torch.Tensor,
    azimuth_pitches: torch.Tensor,
    waveform_offsets: torch.Tensor,
    waveforms: torch.Tensor,
    *,
    range_minimum: float,
    range_maximum: float,
    carrier_cycles_per_range_unit: float,
    sensor_rgb_response: tuple[float, float, float],
    fast_time_capacity: int,
    voxel_capacity: int,
) -> torch.Tensor:
    output = torch.zeros(
        requested_fast_times.shape[0],
        dtype=torch.float32,
        device=requested_fast_times.device,
    )
    if requested_fast_times.shape[0] == 0:
        return output
    voxel_tile = 128
    tile_count = triton.cdiv(voxel_capacity, voxel_tile)
    fast_block = triton.next_power_of_2(fast_time_capacity)
    _packed_pulse_echo_trace_kernel[(trace_documents.shape[0], tile_count)](
        trace_documents,
        trace_pulses,
        trace_receivers,
        trace_row_offsets,
        requested_fast_times,
        field_extents,
        elevation_pitches,
        azimuth_pitches,
        waveform_offsets,
        waveforms,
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
        scenes.emitter_translations,
        scenes.receiver_translations,
        output,
        trace_documents.shape[0],
        RANGE_MINIMUM=range_minimum,
        RANGE_WIDTH=range_maximum - range_minimum,
        CARRIER_CYCLES=carrier_cycles_per_range_unit,
        SENSOR_RED=sensor_rgb_response[0],
        SENSOR_GREEN=sensor_rgb_response[1],
        SENSOR_BLUE=sensor_rgb_response[2],
        BACKGROUND_CAPACITY=scenes.background_count_capacity,
        FAST_BLOCK=fast_block,
        VOXEL_TILE=voxel_tile,
        num_warps=8,
    )
    return output


__all__ = ["render_packed_pulse_echo_traces"]
