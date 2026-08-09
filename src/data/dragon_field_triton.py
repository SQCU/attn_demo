"""One-pass CUDA evaluation of packed continuous dragon-view fields."""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _dragon_field_packed_kernel(
    xy,
    document_ids,
    lattice_block_documents,
    lattice_block_starts,
    lattice_document_offsets,
    lattice_heights,
    lattice_widths,
    parameters,
    turns,
    amplitudes,
    crinkle,
    planes,
    output,
    point_count: tl.constexpr,
    parameter_stride: tl.constexpr,
    crinkle_resolution: tl.constexpr,
    winding_count: tl.constexpr,
    plane_count: tl.constexpr,
    block: tl.constexpr,
    lattice: tl.constexpr,
):
    lane = tl.arange(0, block)
    if lattice:
        program = tl.program_id(0)
        document = tl.load(lattice_block_documents + program)
        local_point = tl.load(lattice_block_starts + program) + lane
        document_start = tl.load(lattice_document_offsets + document)
        document_stop = tl.load(lattice_document_offsets + document + 1)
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
    else:
        point = tl.program_id(0) * block + lane
        live_point = point < point_count
        document = tl.load(document_ids + point, mask=live_point, other=0)
        x = tl.load(xy + point * 2, mask=live_point, other=0.0)
        y = tl.load(xy + point * 2 + 1, mask=live_point, other=0.0)
    document = document + tl.zeros((block,), tl.int32)
    parameter = parameters + document * parameter_stride

    sheet = tl.load(parameter).to(tl.int32)
    qw = tl.load(parameter + 1)
    qx = tl.load(parameter + 2)
    qy = tl.load(parameter + 3)
    qz = tl.load(parameter + 4)
    inverse_qnorm = tl.rsqrt(
        qw * qw + qx * qx + qy * qy + qz * qz
    )
    qw *= inverse_qnorm
    qx *= inverse_qnorm
    qy *= inverse_qnorm
    qz *= inverse_qnorm
    offset = tl.load(parameter + 5)
    angle = tl.load(parameter + 6)
    scale_x = tl.load(parameter + 7)
    scale_y = tl.load(parameter + 8)
    shear = tl.load(parameter + 9)
    translate_x = tl.load(parameter + 10)
    translate_y = tl.load(parameter + 11)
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
    theta = tl.where(theta < 0.0, theta + 6.283185307179586, theta)
    vertical = tl.maximum(
        0.0,
        tl.minimum(1.0, pz / 1.70 + 0.5),
    )
    selected_turns = tl.load(turns + sheet, mask=live_point, other=2.0)
    selected_amplitude = tl.load(
        amplitudes + sheet,
        mask=live_point,
        other=0.085,
    )
    best = tl.full((block,), float("inf"), tl.float32)
    grid_scale = crinkle_resolution - 1
    for winding in range(winding_count):
        u = (
            theta + 6.283185307179586 * winding
        ) / (selected_turns * 6.283185307179586)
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
            0.10
            + 0.89 * bounded_u
            + selected_amplitude * crinkle_value
        )
        candidate = tl.where(winding_live, rho - radius, float("inf"))
        best = tl.where(tl.abs(candidate) < tl.abs(best), candidate, best)

    coverage = tl.maximum(
        0.0,
        tl.minimum(1.0, (0.10 - tl.abs(best)) / 0.022),
    )
    inside = live_point
    for plane in range(plane_count):
        normal = planes + plane * 3
        projection = (
            px * tl.load(normal)
            + py * tl.load(normal + 1)
            + pz * tl.load(normal + 2)
        )
        inside &= projection <= 0.7946544722917661
    signed_coverage = (
        tl.where(best > 0.0, 1.0, tl.where(best < 0.0, -1.0, 0.0))
        * coverage
        * inside
    )

    phase = (
        tl.load(parameter + 24)
        + x * tl.load(parameter + 25)
        + y * tl.load(parameter + 26)
    )
    blend = 0.5 + 0.5 * tl.sin(phase)
    alpha = tl.minimum(1.0, tl.abs(signed_coverage))
    positive = signed_coverage > 0.0
    for channel in range(3):
        positive_color = tl.load(parameter + 12 + channel)
        negative_color = tl.load(parameter + 15 + channel)
        background0 = tl.load(parameter + 18 + channel)
        background1 = tl.load(parameter + 21 + channel)
        background = background0 * (1.0 - blend) + background1 * blend
        foreground = tl.where(positive, positive_color, negative_color)
        value = background * (1.0 - alpha) + foreground * alpha
        tl.store(output + point * 3 + channel, value, mask=live_point)


def sample_at_packed(
    sheets: object,
    parameters: torch.Tensor,
    xy: torch.Tensor,
    document_ids: torch.Tensor,
) -> torch.Tensor:
    """Evaluate packed point/document pairs without full-span intermediates."""

    output = torch.empty(
        (xy.shape[0], 3),
        dtype=xy.dtype,
        device=xy.device,
    )
    block = 256
    _dragon_field_packed_kernel[(triton.cdiv(xy.shape[0], block),)](
        xy,
        document_ids,
        xy,
        document_ids,
        document_ids,
        document_ids,
        document_ids,
        parameters,
        sheets.turns,
        sheets.amplitudes,
        sheets[0].crinkle_grid,
        sheets.planes,
        output,
        point_count=xy.shape[0],
        parameter_stride=parameters.shape[1],
        crinkle_resolution=sheets[0].crinkle_grid.shape[0],
        winding_count=sheets.windings,
        plane_count=sheets.planes.shape[0],
        block=block,
        lattice=False,
        num_warps=8,
    )
    return output


def sample_at_packed_tensors(
    parameters: torch.Tensor,
    xy: torch.Tensor,
    document_ids: torch.Tensor,
    *,
    turns: torch.Tensor,
    amplitudes: torch.Tensor,
    crinkle: torch.Tensor,
    planes: torch.Tensor,
    winding_count: int,
) -> torch.Tensor:
    """Evaluate the dragon field from a tensor-only source state."""

    output = torch.empty(
        (xy.shape[0], 3), dtype=xy.dtype, device=xy.device
    )
    block = 256
    _dragon_field_packed_kernel[(triton.cdiv(xy.shape[0], block),)](
        xy,
        document_ids,
        xy,
        document_ids,
        document_ids,
        document_ids,
        document_ids,
        parameters,
        turns,
        amplitudes,
        crinkle,
        planes,
        output,
        point_count=xy.shape[0],
        parameter_stride=parameters.shape[1],
        crinkle_resolution=crinkle.shape[0],
        winding_count=winding_count,
        plane_count=planes.shape[0],
        block=block,
        lattice=False,
        num_warps=8,
    )
    return output


@lru_cache(maxsize=64)
def _lattice_block_plan(
    shapes: tuple[tuple[int, int], ...],
    block: int,
    device_type: str,
    device_index: int | None,
) -> tuple[torch.Tensor, ...]:
    device = torch.device(device_type, device_index)
    documents = []
    starts = []
    offsets = [0]
    for document, (height, width) in enumerate(shapes):
        count = height * width
        for start in range(0, count, block):
            documents.append(document)
            starts.append(start)
        offsets.append(offsets[-1] + count)
    return (
        torch.tensor(documents, dtype=torch.int32, device=device),
        torch.tensor(starts, dtype=torch.int32, device=device),
        torch.tensor(offsets, dtype=torch.int64, device=device),
        torch.tensor(
            tuple(height for height, _ in shapes),
            dtype=torch.int32,
            device=device,
        ),
        torch.tensor(
            tuple(width for _, width in shapes),
            dtype=torch.int32,
            device=device,
        ),
    )


def sample_lattices(
    sheets: object,
    parameters: torch.Tensor,
    shapes: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    """Evaluate packed rectangular lattices without per-point routing tensors."""

    block = 256
    documents, starts, offsets, heights, widths = _lattice_block_plan(
        shapes,
        block,
        parameters.device.type,
        parameters.device.index,
    )
    point_count = sum(height * width for height, width in shapes)
    output = torch.empty(
        (point_count, 3),
        dtype=parameters.dtype,
        device=parameters.device,
    )
    _dragon_field_packed_kernel[(documents.shape[0],)](
        output,
        documents,
        documents,
        starts,
        offsets,
        heights,
        widths,
        parameters,
        sheets.turns,
        sheets.amplitudes,
        sheets[0].crinkle_grid,
        sheets.planes,
        output,
        point_count=point_count,
        parameter_stride=parameters.shape[1],
        crinkle_resolution=sheets[0].crinkle_grid.shape[0],
        winding_count=sheets.windings,
        plane_count=sheets.planes.shape[0],
        block=block,
        lattice=True,
        num_warps=8,
    )
    return output


__all__ = [
    "sample_at_packed",
    "sample_at_packed_tensors",
    "sample_lattices",
]
