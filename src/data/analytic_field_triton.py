"""CUDA implementation of exact discrete packed analytic field rows."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


DRAGON_KIND = 1
TEXT_KIND = 2
DESCRIPTOR_WIDTH = 16
CHANNELS = 3


@triton.jit
def _text_lookup(integer_parameter, key, active):
    count = tl.load(integer_parameter + 1, mask=active, other=0).to(tl.int64)
    lower = tl.zeros(key.shape, tl.int64)
    upper = count + tl.zeros(key.shape, tl.int64)
    for _ in tl.static_range(0, 64):
        middle = (lower + upper) >> 1
        candidate = tl.minimum(middle, tl.maximum(count - 1, 0))
        candidate_key = tl.load(
            integer_parameter + 2 + candidate * 2,
            mask=active & (count > 0),
            other=0,
        ).to(tl.int64)
        precedes = candidate_key < key
        lower = tl.where((middle < count) & precedes, middle + 1, lower)
        upper = tl.where((middle < count) & precedes, upper, middle)
    candidate = tl.minimum(lower, tl.maximum(count - 1, 0))
    candidate_key = tl.load(
        integer_parameter + 2 + candidate * 2,
        mask=active & (count > 0),
        other=-1,
    ).to(tl.int64)
    rgb = tl.load(
        integer_parameter + 3 + candidate * 2,
        mask=active & (count > 0),
        other=0,
    ).to(tl.int64)
    return (lower < count) & (candidate_key == key), rgb


@triton.jit
def _text_range_may_contain(integer_parameter, first_key, stop_key, active):
    count = tl.load(integer_parameter + 1, mask=active, other=0).to(tl.int64)
    lower = tl.zeros(first_key.shape, tl.int64)
    upper = count + tl.zeros(first_key.shape, tl.int64)
    for _ in tl.static_range(0, 64):
        middle = (lower + upper) >> 1
        candidate = tl.minimum(middle, tl.maximum(count - 1, 0))
        candidate_key = tl.load(
            integer_parameter + 2 + candidate * 2,
            mask=active & (count > 0),
            other=0,
        ).to(tl.int64)
        precedes = candidate_key < first_key
        lower = tl.where((middle < count) & precedes, middle + 1, lower)
        upper = tl.where((middle < count) & precedes, upper, middle)
    candidate = tl.minimum(lower, tl.maximum(count - 1, 0))
    candidate_key = tl.load(
        integer_parameter + 2 + candidate * 2,
        mask=active & (count > 0),
        other=stop_key,
    ).to(tl.int64)
    return (lower < count) & (candidate_key < stop_key)


@triton.jit
def _packed_rgb_channel(packed, channel):
    return ((packed >> (channel * 8)) & 255).to(tl.float32) / 255.0


@triton.jit
def _complex_progression(step, start, count):
    half = 0.5 * step
    denominator = tl.sin(half)
    magnitude = tl.where(
        tl.abs(denominator) < 1.0e-6,
        count.to(tl.float32),
        tl.sin(count.to(tl.float32) * half) / denominator,
    )
    angle = step * (
        start.to(tl.float32) + 0.5 * (count.to(tl.float32) - 1.0)
    )
    return magnitude * tl.cos(angle), magnitude * tl.sin(angle)


@triton.jit
def _background_sums(parameter, top, left, size, height, width, channel):
    horizontal = tl.sqrt(width.to(tl.float32) / height.to(tl.float32))
    vertical = 1.0 / horizontal
    dx = tl.where(
        width > 1,
        2.0 * horizontal / (width.to(tl.float32) - 1.0),
        0.0,
    )
    dy = tl.where(
        height > 1,
        2.0 * vertical / (height.to(tl.float32) - 1.0),
        0.0,
    )
    base = (
        tl.load(parameter + 24)
        - horizontal * tl.load(parameter + 25)
        - vertical * tl.load(parameter + 26)
    )
    step_x = dx * tl.load(parameter + 25)
    step_y = dy * tl.load(parameter + 26)
    gx_r, gx_i = _complex_progression(step_x, left, size)
    gy_r, gy_i = _complex_progression(step_y, top, size)
    product_r = gx_r * gy_r - gx_i * gy_i
    product_i = gx_r * gy_i + gx_i * gy_r
    sine_sum = tl.sin(base) * product_r + tl.cos(base) * product_i
    gx2_r, gx2_i = _complex_progression(2.0 * step_x, left, size)
    gy2_r, gy2_i = _complex_progression(2.0 * step_y, top, size)
    product2_r = gx2_r * gy2_r - gx2_i * gy2_i
    product2_i = gx2_r * gy2_i + gx2_i * gy2_r
    cosine2_sum = (
        tl.cos(2.0 * base) * product2_r
        - tl.sin(2.0 * base) * product2_i
    )
    area = size.to(tl.float32) * size.to(tl.float32)
    sine_square_sum = 0.5 * (area - cosine2_sum)
    background0 = tl.load(parameter + 18 + channel)
    background1 = tl.load(parameter + 21 + channel)
    midpoint = 0.5 * (background0 + background1)
    amplitude = 0.5 * (background1 - background0)
    value_sum = area * midpoint + amplitude * sine_sum
    square_sum = (
        area * midpoint * midpoint
        + 2.0 * midpoint * amplitude * sine_sum
        + amplitude * amplitude * sine_square_sum
    )
    return value_sum, square_sum


@triton.jit
def _dragon_point(
    parameter,
    artifact_id,
    artifact_float_values,
    descriptor,
    row,
    column,
    height,
    width,
    channel,
    active,
):
    horizontal = tl.sqrt(width.to(tl.float32) / height.to(tl.float32))
    vertical = 1.0 / horizontal
    x = tl.where(
        width > 1,
        (-1.0 + 2.0 * column.to(tl.float32) / (width - 1)) * horizontal,
        0.0,
    )
    y = tl.where(
        height > 1,
        (-1.0 + 2.0 * row.to(tl.float32) / (height - 1)) * vertical,
        0.0,
    )
    qw = tl.load(parameter + 1)
    qx = tl.load(parameter + 2)
    qy = tl.load(parameter + 3)
    qz = tl.load(parameter + 4)
    inverse_qnorm = tl.rsqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw *= inverse_qnorm
    qx *= inverse_qnorm
    qy *= inverse_qnorm
    qz *= inverse_qnorm
    angle = tl.load(parameter + 6)
    sine = tl.sin(angle)
    cosine = tl.cos(angle)
    plane_x = (
        x * cosine * tl.load(parameter + 7)
        + y * (-sine * tl.load(parameter + 7) + tl.load(parameter + 9))
        + tl.load(parameter + 10)
    )
    plane_y = (
        x * sine * tl.load(parameter + 8)
        + y * cosine * tl.load(parameter + 8)
        + tl.load(parameter + 11)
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
    offset = tl.load(parameter + 5)
    px = plane_x * r00 + plane_y * r01 + offset * r02
    py = plane_x * r10 + plane_y * r11 + offset * r12
    pz = plane_x * r20 + plane_y * r21 + offset * r22
    plane_offset = tl.load(descriptor + 5, mask=active, other=0)
    inside = tl.full(px.shape, True, tl.int1)
    for plane in range(20):
        normal = artifact_float_values + plane_offset + plane * 3
        projection = (
            px * tl.load(normal, mask=active, other=0.0)
            + py * tl.load(normal + 1, mask=active, other=0.0)
            + pz * tl.load(normal + 2, mask=active, other=0.0)
        )
        inside &= projection <= 0.7946544722917661
    rho = tl.sqrt(px * px + py * py)
    theta = libdevice.atan2(py, px)
    theta = tl.where(theta < 0.0, theta + 6.283185307179586, theta)
    vertical_position = tl.maximum(0.0, tl.minimum(1.0, pz / 1.70 + 0.5))
    turns_offset = tl.load(descriptor, mask=active, other=0)
    amplitudes_offset = tl.load(descriptor + 2, mask=active, other=0)
    turns = tl.load(
        artifact_float_values + turns_offset + artifact_id,
        mask=active,
        other=1.0,
    )
    amplitude = tl.load(
        artifact_float_values + amplitudes_offset + artifact_id,
        mask=active,
        other=0.0,
    )
    crinkle_offset = tl.load(descriptor + 3, mask=active, other=0)
    resolution = tl.load(descriptor + 4, mask=active, other=1)
    winding_count = tl.load(descriptor + 9, mask=active, other=0)
    best = tl.full(px.shape, float("inf"), tl.float32)
    for winding in range(5):
        u = (theta + 6.283185307179586 * winding) / (
            turns * 6.283185307179586
        )
        live = (winding < winding_count) & (u >= 0.0) & (u <= 1.0)
        bounded_u = tl.maximum(0.0, tl.minimum(1.0, u))
        gu = bounded_u * (resolution - 1)
        gv = vertical_position * (resolution - 1)
        r0 = gu.to(tl.int32)
        c0 = gv.to(tl.int32)
        r1 = tl.minimum(r0 + 1, resolution - 1)
        c1 = tl.minimum(c0 + 1, resolution - 1)
        rf = gu - r0
        cf = gv - c0
        grid = artifact_float_values + crinkle_offset
        upper = (
            tl.load(
                grid + r0 * resolution + c0, mask=active, other=0.0
            ) * (1.0 - cf)
            + tl.load(
                grid + r0 * resolution + c1, mask=active, other=0.0
            ) * cf
        )
        lower = (
            tl.load(
                grid + r1 * resolution + c0, mask=active, other=0.0
            ) * (1.0 - cf)
            + tl.load(
                grid + r1 * resolution + c1, mask=active, other=0.0
            ) * cf
        )
        crinkle = upper * (1.0 - rf) + lower * rf
        radius = 0.10 + 0.89 * bounded_u + amplitude * crinkle
        candidate = tl.where(live, rho - radius, float("inf"))
        best = tl.where(tl.abs(candidate) < tl.abs(best), candidate, best)
    coverage = tl.maximum(0.0, tl.minimum(1.0, (0.10 - tl.abs(best)) / 0.022))
    signed = tl.where(best > 0.0, 1.0, tl.where(best < 0.0, -1.0, 0.0))
    alpha = coverage * inside.to(tl.float32)
    phase = (
        tl.load(parameter + 24)
        + x * tl.load(parameter + 25)
        + y * tl.load(parameter + 26)
    )
    blend = 0.5 + 0.5 * tl.sin(phase)
    background = (
        tl.load(parameter + 18 + channel) * (1.0 - blend)
        + tl.load(parameter + 21 + channel) * blend
    )
    foreground = tl.where(
        signed > 0.0,
        tl.load(parameter + 12 + channel),
        tl.load(parameter + 15 + channel),
    )
    return background * (1.0 - alpha) + foreground * alpha


@triton.jit
def _dragon_classify(
    parameter,
    artifact_id,
    artifact_float_values,
    artifact_integer_values,
    descriptor,
    top,
    left,
    size,
    height,
    width,
    active,
):
    horizontal = tl.sqrt(width.to(tl.float32) / height.to(tl.float32))
    vertical = 1.0 / horizontal
    last_row = top + size - 1
    last_column = left + size - 1
    x0 = tl.where(
        width > 1,
        (-1.0 + 2.0 * left.to(tl.float32) / (width - 1)) * horizontal,
        0.0,
    )
    x1 = tl.where(
        width > 1,
        (-1.0 + 2.0 * last_column.to(tl.float32) / (width - 1)) * horizontal,
        0.0,
    )
    y0 = tl.where(
        height > 1,
        (-1.0 + 2.0 * top.to(tl.float32) / (height - 1)) * vertical,
        0.0,
    )
    y1 = tl.where(
        height > 1,
        (-1.0 + 2.0 * last_row.to(tl.float32) / (height - 1)) * vertical,
        0.0,
    )
    qw = tl.load(parameter + 1)
    qx = tl.load(parameter + 2)
    qy = tl.load(parameter + 3)
    qz = tl.load(parameter + 4)
    inverse_qnorm = tl.rsqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw *= inverse_qnorm
    qx *= inverse_qnorm
    qy *= inverse_qnorm
    qz *= inverse_qnorm
    angle = tl.load(parameter + 6)
    sine = tl.sin(angle)
    cosine = tl.cos(angle)
    ax = cosine * tl.load(parameter + 7)
    ay = -sine * tl.load(parameter + 7) + tl.load(parameter + 9)
    bx = sine * tl.load(parameter + 8)
    by = cosine * tl.load(parameter + 8)
    tx = tl.load(parameter + 10)
    ty = tl.load(parameter + 11)
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qw * qz)
    r02 = 2.0 * (qx * qz + qw * qy)
    r10 = 2.0 * (qx * qy + qw * qz)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qw * qx)
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    offset = tl.load(parameter + 5)
    px_min = tl.full(top.shape, float("inf"), tl.float32)
    px_max = tl.full(top.shape, -float("inf"), tl.float32)
    py_min = px_min
    py_max = px_max
    pz_min = px_min
    pz_max = px_max
    plane_offset = tl.load(descriptor + 5, mask=active, other=0)
    for corner in range(4):
        x = tl.where((corner & 1) == 0, x0, x1)
        y = tl.where((corner & 2) == 0, y0, y1)
        plane_x = x * ax + y * ay + tx
        plane_y = x * bx + y * by + ty
        px = plane_x * r00 + plane_y * r01 + offset * r02
        py = plane_x * r10 + plane_y * r11 + offset * r12
        pz = plane_x * r20 + plane_y * r21 + offset * r22
        px_min = tl.minimum(px_min, px)
        px_max = tl.maximum(px_max, px)
        py_min = tl.minimum(py_min, py)
        py_max = tl.maximum(py_max, py)
        pz_min = tl.minimum(pz_min, pz)
        pz_max = tl.maximum(pz_max, pz)
    clip_outside = tl.full(top.shape, False, tl.int1)
    clip_inside = tl.full(top.shape, True, tl.int1)
    for plane in range(20):
        projection_min = tl.full(top.shape, float("inf"), tl.float32)
        projection_max = tl.full(top.shape, -float("inf"), tl.float32)
        normal = artifact_float_values + plane_offset + plane * 3
        nx = tl.load(normal, mask=active, other=0.0)
        ny = tl.load(normal + 1, mask=active, other=0.0)
        nz = tl.load(normal + 2, mask=active, other=0.0)
        for corner in range(4):
            x = tl.where((corner & 1) == 0, x0, x1)
            y = tl.where((corner & 2) == 0, y0, y1)
            plane_x = x * ax + y * ay + tx
            plane_y = x * bx + y * by + ty
            px = plane_x * r00 + plane_y * r01 + offset * r02
            py = plane_x * r10 + plane_y * r11 + offset * r12
            pz = plane_x * r20 + plane_y * r21 + offset * r22
            projection = px * nx + py * ny + pz * nz
            projection_min = tl.minimum(projection_min, projection)
            projection_max = tl.maximum(projection_max, projection)
        clip_outside |= projection_min > 0.7946544722917661
        clip_inside &= projection_max <= 0.7946544722917661
    x_near = tl.where(
        (px_min <= 0.0) & (px_max >= 0.0),
        0.0,
        tl.minimum(tl.abs(px_min), tl.abs(px_max)),
    )
    y_near = tl.where(
        (py_min <= 0.0) & (py_max >= 0.0),
        0.0,
        tl.minimum(tl.abs(py_min), tl.abs(py_max)),
    )
    rho_min = tl.sqrt(x_near * x_near + y_near * y_near)
    rho_max = tl.sqrt(
        tl.maximum(px_min * px_min, px_max * px_max)
        + tl.maximum(py_min * py_min, py_max * py_max)
    )
    pyramid_offset = tl.load(descriptor + 7, mask=active, other=0)
    pyramid_levels = tl.load(descriptor + 8, mask=active, other=1)
    top_layout = artifact_integer_values + pyramid_offset + (pyramid_levels - 1) * 3
    lower_offset = tl.load(top_layout, mask=active, other=0)
    upper_offset = tl.load(top_layout + 1, mask=active, other=0)
    crinkle_min = tl.load(
        artifact_float_values + lower_offset, mask=active, other=0.0
    )
    crinkle_max = tl.load(
        artifact_float_values + upper_offset, mask=active, other=0.0
    )
    amplitudes_offset = tl.load(descriptor + 2, mask=active, other=0)
    amplitude = tl.load(
        artifact_float_values + amplitudes_offset + artifact_id,
        mask=active,
        other=0.0,
    )
    radius_min = 0.10 + amplitude * crinkle_min
    radius_max = 0.99 + amplitude * crinkle_max
    radial_outside = (
        (rho_min - radius_max >= 0.10)
        | (radius_min - rho_max >= 0.10)
    )
    positive_foreground = (
        clip_inside
        & (rho_min >= radius_max)
        & (rho_max - radius_min <= 0.078)
    )
    negative_foreground = (
        clip_inside
        & (rho_max <= radius_min)
        & (radius_max - rho_min <= 0.078)
    )
    return tl.where(
        clip_outside | radial_outside,
        1,
        tl.where(positive_foreground, 2, tl.where(negative_foreground, 3, 0)),
    )


@triton.jit
def _morton_coordinates(rank, height, width, MAX_BITS: tl.constexpr):
    remaining = rank
    row = tl.zeros(rank.shape, tl.int64)
    column = tl.zeros(rank.shape, tl.int64)
    local_height = height
    local_width = width
    for reverse_bit in range(MAX_BITS):
        bit = MAX_BITS - reverse_bit - 1
        half = 1 << bit
        upper = tl.minimum(tl.maximum(local_height, 0), half)
        lower = tl.minimum(tl.maximum(local_height - half, 0), half)
        left = tl.minimum(tl.maximum(local_width, 0), half)
        right = tl.minimum(tl.maximum(local_width - half, 0), half)
        first_size = upper * left
        second_size = upper * right
        third_size = lower * left
        after_first = remaining >= first_size
        remaining -= tl.where(after_first, first_size, 0)
        after_second = after_first & (remaining >= second_size)
        remaining -= tl.where(after_second, second_size, 0)
        after_third = after_second & (remaining >= third_size)
        remaining -= tl.where(after_third, third_size, 0)
        child = (
            after_first.to(tl.int64)
            + after_second.to(tl.int64)
            + after_third.to(tl.int64)
        )
        down = child >= 2
        rightward = (child & 1) != 0
        row += down.to(tl.int64) * half
        column += rightward.to(tl.int64) * half
        local_height = tl.where(
            down, local_height - half, tl.minimum(local_height, half)
        )
        local_width = tl.where(
            rightward, local_width - half, tl.minimum(local_width, half)
        )
    return row, column


@triton.jit
def _reset_kernel(work_count, required, status):
    tl.store(work_count, 0)


@triton.jit
def _prepare_rms_kernel(
    row_offsets,
    row_scales,
    document_square_sums,
    DOCUMENTS: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row_start = tl.load(row_offsets + SCALE)
    row_count = tl.load(row_offsets + SCALE + 1) - row_start
    first_scale = tl.load(row_scales + row_start, mask=row_count > 0, other=-1)
    live = (document < DOCUMENTS) & (first_scale == 0)
    tl.store(document_square_sums + document, 0.0, mask=live)


@triton.jit
def _initialize_work_kernel(
    row_start_ptr,
    row_count_ptr,
    row_documents,
    row_scales,
    row_ordinals,
    image_sizes,
    levels,
    work_count,
    required,
    status,
    work_rows,
    work_cells,
    work_slots,
    work_depths,
    work_tops,
    work_lefts,
    work_sizes,
    work_first_children,
    root_indices,
    CELLS: tl.constexpr,
    WORK_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    MAX_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row_start = tl.load(row_start_ptr)
    row_count = tl.load(row_count_ptr)
    row_local = index // (CELLS * 4)
    cell = (index // 4) % CELLS
    slot = index % 4
    row_index = row_start + row_local
    row_live = row_local < row_count
    scale = tl.load(row_scales + row_index, mask=row_live, other=0)
    slot_live = (scale != 0) | (slot == 0)
    live = row_live & slot_live & (row_index < ROW_CAPACITY)
    document = tl.load(row_documents + row_index, mask=live, other=0)
    level = tl.load(levels + document, mask=live, other=0)
    exponent = tl.where(scale <= 1, level, level - scale + 1)
    span = 1 << exponent
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    shape_height = (height + span - 1) // span
    shape_width = (width + span - 1) // span
    rank = tl.load(row_ordinals + row_index, mask=live, other=0) * CELLS + cell
    cell_live = live & (rank < shape_height * shape_width)
    cell_row, cell_column = _morton_coordinates(
        rank, shape_height, shape_width, MAX_BITS
    )
    half = span // 2
    task_size = tl.where(scale == 0, span, half)
    task_top = cell_row * span + tl.where((slot & 2) != 0, half, 0)
    task_left = cell_column * span + tl.where((slot & 1) != 0, half, 0)
    allocated = tl.atomic_add(work_count, 1, mask=cell_live)
    tl.atomic_max(required, allocated + 1, mask=cell_live)
    store_live = cell_live & (allocated < WORK_CAPACITY)
    tl.atomic_or(status, 1, mask=cell_live & ~store_live)
    tl.store(work_rows + allocated, row_index, mask=store_live)
    tl.store(work_cells + allocated, cell, mask=store_live)
    tl.store(work_slots + allocated, slot, mask=store_live)
    tl.store(work_depths + allocated, 0, mask=store_live)
    tl.store(work_tops + allocated, task_top, mask=store_live)
    tl.store(work_lefts + allocated, task_left, mask=store_live)
    tl.store(work_sizes + allocated, task_size, mask=store_live)
    tl.store(work_first_children + allocated, -1, mask=store_live)
    root_position = row_index * CELLS * 4 + cell * 4 + slot
    # A failed capacity attempt is replayed by the preparation boundary, but
    # all kernels in that attempt still execute asynchronously.  Publish a
    # bounded placeholder root so the later fixed launch schedule cannot turn
    # the reported overflow into an out-of-bounds read.
    safe_root = tl.minimum(allocated, WORK_CAPACITY - 1)
    tl.store(root_indices + root_position, safe_root, mask=cell_live)


@triton.jit
def _expand_work_kernel(
    document_kind_ids,
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    document_integer_values,
    document_integer_offsets,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    row_documents,
    image_sizes,
    work_count,
    required,
    status,
    work_rows,
    work_cells,
    work_slots,
    work_depths,
    work_tops,
    work_lefts,
    work_sizes,
    work_first_children,
    work_classes,
    work_sums,
    work_square_sums,
    DEPTH: tl.constexpr,
    WORK_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    task = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(work_count), WORK_CAPACITY)
    live = task < count
    depth = tl.load(work_depths + task, mask=live, other=-1)
    live &= depth == DEPTH
    row_index = tl.load(work_rows + task, mask=live, other=0)
    current_cell = tl.load(work_cells + task, mask=live, other=0)
    current_slot = tl.load(work_slots + task, mask=live, other=0)
    document = tl.load(row_documents + row_index, mask=live, other=0)
    kind = tl.load(document_kind_ids + document, mask=live, other=0)
    is_dragon = kind == DRAGON_KIND
    is_text = kind == TEXT_KIND
    supported = is_dragon | is_text
    tl.atomic_or(status, 2, mask=live & ~supported)
    live &= supported
    artifact_id = tl.load(document_artifact_ids + document, mask=live, other=0)
    parameter_offset = tl.load(document_float_offsets + document, mask=live, other=0)
    parameter = document_float_values + parameter_offset
    integer_offset = tl.load(
        document_integer_offsets + document, mask=live, other=0
    )
    integer_parameter = document_integer_values + integer_offset
    # Runtime kind dispatch must never use a text descriptor to address the
    # Dragon artifact slabs.  The Dragon result is discarded for text lanes,
    # but Triton still evaluates the vector expression before ``tl.where``.
    dragon_descriptor = descriptors + DRAGON_KIND * DESCRIPTOR_WIDTH
    dragon_artifact_id = tl.where(is_dragon, artifact_id, 0)
    top = tl.load(work_tops + task, mask=live, other=0)
    left = tl.load(work_lefts + task, mask=live, other=0)
    size = tl.load(work_sizes + task, mask=live, other=1)
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    outside = (top >= height) | (left >= width)
    fully_inside = ((top + size) <= height) & ((left + size) <= width)
    dragon_classification = _dragon_classify(
        parameter,
        dragon_artifact_id,
        artifact_float_values,
        artifact_integer_values,
        dragon_descriptor,
        top,
        left,
        size,
        height,
        width,
        live & is_dragon,
    )
    clipped_bottom = tl.minimum(top + size, height)
    clipped_right = tl.minimum(left + size, width)
    first_key = top * width + left
    stop_key = (clipped_bottom - 1) * width + clipped_right
    text_may_contain = _text_range_may_contain(
        integer_parameter, first_key, stop_key, live & is_text
    )
    classification = tl.where(
        is_text,
        tl.where(text_may_contain, 0, 1),
        dragon_classification,
    )
    leaf = size == 1
    resolved = outside | (fully_inside & (classification != 0)) | leaf
    resolved_class = tl.where(
        outside,
        5,
        tl.where(leaf & (classification == 0), 4, classification),
    )
    tl.store(
        work_classes + task,
        resolved_class,
        mask=live,
    )
    area = size.to(tl.float32) * size.to(tl.float32)
    for channel in range(CHANNELS):
        dragon_background_sum, dragon_background_square = _background_sums(
            parameter, top, left, size, height, width, channel
        )
        dragon_foreground = tl.where(
            dragon_classification == 2,
            tl.load(parameter + 12 + channel),
            tl.load(parameter + 15 + channel),
        )
        dragon_point = _dragon_point(
            parameter,
            dragon_artifact_id,
            artifact_float_values,
            dragon_descriptor,
            top,
            left,
            height,
            width,
            channel,
            live & is_dragon,
        )
        text_background_rgb = tl.load(
            integer_parameter, mask=live & is_text, other=0
        ).to(tl.int64)
        text_background = _packed_rgb_channel(text_background_rgb, channel)
        text_found, text_rgb = _text_lookup(
            integer_parameter, top * width + left, live & is_text
        )
        text_point = tl.where(
            text_found,
            _packed_rgb_channel(text_rgb, channel),
            text_background,
        )
        background_sum = tl.where(
            is_text,
            text_background * area,
            dragon_background_sum,
        )
        background_square = tl.where(
            is_text,
            text_background * text_background * area,
            dragon_background_square,
        )
        foreground = tl.where(is_text, text_point, dragon_foreground)
        point = tl.where(is_text, text_point, dragon_point)
        value_sum = tl.where(
            outside,
            0.0,
            tl.where(
                classification == 1,
                background_sum,
                tl.where(classification >= 2, foreground * area, point),
            ),
        )
        square_sum = tl.where(
            outside,
            0.0,
            tl.where(
                classification == 1,
                background_square,
                tl.where(
                    classification >= 2,
                    foreground * foreground * area,
                    point * point,
                ),
            ),
        )
        tl.store(
            work_sums + task * CHANNELS + channel,
            value_sum,
            mask=live & resolved,
        )
        tl.store(
            work_square_sums + task * CHANNELS + channel,
            square_sum,
            mask=live & resolved,
        )
    split = live & ~resolved
    first_child = tl.atomic_add(work_count, 4, mask=split)
    tl.atomic_max(required, first_child + 4, mask=split)
    fits = first_child + 3 < WORK_CAPACITY
    tl.store(
        work_first_children + task,
        tl.where(fits, first_child, -1),
        mask=split,
    )
    tl.atomic_or(status, 1, mask=split & ~fits)
    half = size // 2
    for slot in range(4):
        child = first_child + slot
        child_live = split & fits
        tl.store(work_rows + child, row_index, mask=child_live)
        tl.store(work_cells + child, current_cell, mask=child_live)
        tl.store(work_slots + child, current_slot, mask=child_live)
        tl.store(work_depths + child, DEPTH + 1, mask=child_live)
        tl.store(
            work_tops + child,
            top + tl.where((slot & 2) != 0, half, 0),
            mask=child_live,
        )
        tl.store(
            work_lefts + child,
            left + tl.where((slot & 1) != 0, half, 0),
            mask=child_live,
        )
        tl.store(work_sizes + child, half, mask=child_live)
        tl.store(work_first_children + child, -1, mask=child_live)
    for channel in range(CHANNELS):
        tl.store(
            work_sums + task * CHANNELS + channel,
            0.0,
            mask=split & ~fits,
        )
        tl.store(
            work_square_sums + task * CHANNELS + channel,
            0.0,
            mask=split & ~fits,
        )


@triton.jit
def _reduce_work_kernel(
    work_count,
    work_depths,
    work_first_children,
    work_sums,
    work_square_sums,
    DEPTH: tl.constexpr,
    WORK_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    task = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.minimum(tl.load(work_count), WORK_CAPACITY)
    live = task < count
    depth = tl.load(work_depths + task, mask=live, other=-1)
    first_child = tl.load(work_first_children + task, mask=live, other=-1)
    live &= (depth == DEPTH) & (first_child >= 0)
    for channel in range(CHANNELS):
        total = tl.zeros(task.shape, tl.float32)
        square_total = tl.zeros(task.shape, tl.float32)
        for slot in range(4):
            child = first_child + slot
            total += tl.load(
                work_sums + child * CHANNELS + channel,
                mask=live,
                other=0.0,
            )
            square_total += tl.load(
                work_square_sums + child * CHANNELS + channel,
                mask=live,
                other=0.0,
            )
        tl.store(work_sums + task * CHANNELS + channel, total, mask=live)
        tl.store(
            work_square_sums + task * CHANNELS + channel,
            square_total,
            mask=live,
        )


@triton.jit
def _stack_read(values, stack_pointer, stack_slots):
    return tl.sum(
        tl.where(
            stack_slots == stack_pointer[:, None],
            values,
            0,
        ),
        axis=1,
    )


@triton.jit
def _stack_write(values, stack_pointer, stack_slots, update, active):
    selected = active[:, None] & (
        stack_slots == stack_pointer[:, None]
    )
    return tl.where(selected, update[:, None], values)


@triton.jit
def _evaluate_field_node(
    kind,
    artifact_id,
    parameter,
    integer_parameter,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    top,
    left,
    size,
    height,
    width,
    active,
):
    is_dragon = kind == DRAGON_KIND
    is_text = kind == TEXT_KIND
    dragon_descriptor = descriptors + DRAGON_KIND * DESCRIPTOR_WIDTH
    dragon_artifact_id = tl.where(is_dragon, artifact_id, 0)
    outside = (top >= height) | (left >= width)
    fully_inside = ((top + size) <= height) & ((left + size) <= width)
    dragon_classification = _dragon_classify(
        parameter,
        dragon_artifact_id,
        artifact_float_values,
        artifact_integer_values,
        dragon_descriptor,
        top,
        left,
        size,
        height,
        width,
        active & is_dragon,
    )
    clipped_bottom = tl.minimum(top + size, height)
    clipped_right = tl.minimum(left + size, width)
    first_key = top * width + left
    stop_key = (clipped_bottom - 1) * width + clipped_right
    text_may_contain = _text_range_may_contain(
        integer_parameter,
        first_key,
        stop_key,
        active & is_text,
    )
    classification = tl.where(
        is_text,
        tl.where(text_may_contain, 0, 1),
        dragon_classification,
    )
    leaf = size == 1
    resolved = outside | (fully_inside & (classification != 0)) | leaf
    resolved_class = tl.where(
        outside,
        5,
        tl.where(leaf & (classification == 0), 4, classification),
    )
    area = size.to(tl.float32) * size.to(tl.float32)
    sum0 = tl.zeros(top.shape, tl.float32)
    sum1 = tl.zeros(top.shape, tl.float32)
    sum2 = tl.zeros(top.shape, tl.float32)
    square0 = tl.zeros(top.shape, tl.float32)
    square1 = tl.zeros(top.shape, tl.float32)
    square2 = tl.zeros(top.shape, tl.float32)
    for channel in range(CHANNELS):
        dragon_background_sum, dragon_background_square = _background_sums(
            parameter, top, left, size, height, width, channel
        )
        dragon_foreground = tl.where(
            dragon_classification == 2,
            tl.load(parameter + 12 + channel),
            tl.load(parameter + 15 + channel),
        )
        dragon_point = _dragon_point(
            parameter,
            dragon_artifact_id,
            artifact_float_values,
            dragon_descriptor,
            top,
            left,
            height,
            width,
            channel,
            active & is_dragon,
        )
        text_background_rgb = tl.load(
            integer_parameter, mask=active & is_text, other=0
        ).to(tl.int64)
        text_background = _packed_rgb_channel(
            text_background_rgb, channel
        )
        text_found, text_rgb = _text_lookup(
            integer_parameter,
            top * width + left,
            active & is_text,
        )
        text_point = tl.where(
            text_found,
            _packed_rgb_channel(text_rgb, channel),
            text_background,
        )
        background_sum = tl.where(
            is_text,
            text_background * area,
            dragon_background_sum,
        )
        background_square = tl.where(
            is_text,
            text_background * text_background * area,
            dragon_background_square,
        )
        foreground = tl.where(is_text, text_point, dragon_foreground)
        point = tl.where(is_text, text_point, dragon_point)
        value_sum = tl.where(
            outside,
            0.0,
            tl.where(
                classification == 1,
                background_sum,
                tl.where(classification >= 2, foreground * area, point),
            ),
        )
        square_sum = tl.where(
            outside,
            0.0,
            tl.where(
                classification == 1,
                background_square,
                tl.where(
                    classification >= 2,
                    foreground * foreground * area,
                    point * point,
                ),
            ),
        )
        if channel == 0:
            sum0 = value_sum
            square0 = square_sum
        elif channel == 1:
            sum1 = value_sum
            square1 = square_sum
        else:
            sum2 = value_sum
            square2 = square_sum
    return (
        resolved,
        resolved_class,
        sum0,
        sum1,
        sum2,
        square0,
        square1,
        square2,
    )


@triton.jit
def _evaluate_roots_dfs_kernel(
    document_kind_ids,
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    document_integer_values,
    document_integer_offsets,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    row_offsets,
    row_documents,
    row_scales,
    row_ordinals,
    image_sizes,
    levels,
    required,
    status,
    work_classes,
    work_sums,
    work_square_sums,
    root_indices,
    CELLS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    ROOT_CAPACITY: tl.constexpr,
    MAX_BITS: tl.constexpr,
    STACK_SIZE: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    index = tl.program_id(0) * BLOCK + lane
    row_start = tl.load(row_offsets + SCALE)
    row_count = tl.load(row_offsets + SCALE + 1) - row_start
    row_local = index // (CELLS * 4)
    cell = (index // 4) % CELLS
    slot = index % 4
    row_index = row_start + row_local
    row_live = row_local < row_count
    scale = tl.load(row_scales + row_index, mask=row_live, other=0)
    slot_live = (scale != 0) | (slot == 0)
    active = row_live & slot_live & (row_index < ROW_CAPACITY)
    document = tl.load(row_documents + row_index, mask=active, other=0)
    kind = tl.load(document_kind_ids + document, mask=active, other=0)
    supported = (kind == DRAGON_KIND) | (kind == TEXT_KIND)
    tl.atomic_or(status, 2, mask=active & ~supported)
    active &= supported
    level = tl.load(levels + document, mask=active, other=0)
    exponent = tl.where(scale <= 1, level, level - scale + 1)
    span = 1 << exponent
    height = tl.load(image_sizes + document * 2, mask=active, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=active, other=1)
    shape_height = (height + span - 1) // span
    shape_width = (width + span - 1) // span
    rank = tl.load(row_ordinals + row_index, mask=active, other=0) * CELLS + cell
    active &= rank < shape_height * shape_width
    cell_row, cell_column = _morton_coordinates(
        rank, shape_height, shape_width, MAX_BITS
    )
    half = span // 2
    root_size = tl.where(scale == 0, span, half)
    root_top = cell_row * span + tl.where((slot & 2) != 0, half, 0)
    root_left = cell_column * span + tl.where((slot & 1) != 0, half, 0)
    root_position = row_index * CELLS * 4 + cell * 4 + slot
    fits = root_position < ROOT_CAPACITY
    tl.atomic_or(status, 1, mask=active & ~fits)
    tl.atomic_max(required, root_position + 1, mask=active)
    active &= fits
    tl.store(root_indices + root_position, root_position, mask=active)
    stack_slots = tl.arange(0, STACK_SIZE)[None, :]
    top_stack = tl.zeros((BLOCK, STACK_SIZE), tl.int64)
    left_stack = tl.zeros((BLOCK, STACK_SIZE), tl.int64)
    size_stack = tl.full((BLOCK, STACK_SIZE), 1, tl.int64)
    child_stack = tl.zeros((BLOCK, STACK_SIZE), tl.int32)
    sum0_stack = tl.zeros((BLOCK, STACK_SIZE), tl.float32)
    sum1_stack = tl.zeros((BLOCK, STACK_SIZE), tl.float32)
    sum2_stack = tl.zeros((BLOCK, STACK_SIZE), tl.float32)
    square0_stack = tl.zeros((BLOCK, STACK_SIZE), tl.float32)
    square1_stack = tl.zeros((BLOCK, STACK_SIZE), tl.float32)
    square2_stack = tl.zeros((BLOCK, STACK_SIZE), tl.float32)
    stack_pointer = tl.zeros((BLOCK,), tl.int32)
    top_stack = _stack_write(
        top_stack, stack_pointer, stack_slots, root_top, active
    )
    left_stack = _stack_write(
        left_stack, stack_pointer, stack_slots, root_left, active
    )
    size_stack = _stack_write(
        size_stack, stack_pointer, stack_slots, root_size, active
    )
    artifact_id = tl.load(
        document_artifact_ids + document, mask=active, other=0
    )
    float_offset = tl.load(
        document_float_offsets + document, mask=active, other=0
    )
    integer_offset = tl.load(
        document_integer_offsets + document, mask=active, other=0
    )
    parameter = document_float_values + float_offset
    integer_parameter = document_integer_values + integer_offset
    root_class = tl.zeros((BLOCK,), tl.int32)
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        top = _stack_read(top_stack, stack_pointer, stack_slots)
        left = _stack_read(left_stack, stack_pointer, stack_slots)
        size = _stack_read(size_stack, stack_pointer, stack_slots)
        child = _stack_read(child_stack, stack_pointer, stack_slots)
        entering = active & (child == 0)
        (
            resolved,
            resolved_class,
            node_sum0,
            node_sum1,
            node_sum2,
            node_square0,
            node_square1,
            node_square2,
        ) = _evaluate_field_node(
            kind,
            artifact_id,
            parameter,
            integer_parameter,
            artifact_float_values,
            artifact_integer_values,
            descriptors,
            top,
            left,
            size,
            height,
            width,
            entering,
        )
        completed_leaf = entering & resolved
        completed_branch = active & (child == 4)
        completed = completed_leaf | completed_branch
        node_sum0 = tl.where(
            completed_branch,
            _stack_read(sum0_stack, stack_pointer, stack_slots),
            node_sum0,
        )
        node_sum1 = tl.where(
            completed_branch,
            _stack_read(sum1_stack, stack_pointer, stack_slots),
            node_sum1,
        )
        node_sum2 = tl.where(
            completed_branch,
            _stack_read(sum2_stack, stack_pointer, stack_slots),
            node_sum2,
        )
        node_square0 = tl.where(
            completed_branch,
            _stack_read(square0_stack, stack_pointer, stack_slots),
            node_square0,
        )
        node_square1 = tl.where(
            completed_branch,
            _stack_read(square1_stack, stack_pointer, stack_slots),
            node_square1,
        )
        node_square2 = tl.where(
            completed_branch,
            _stack_read(square2_stack, stack_pointer, stack_slots),
            node_square2,
        )
        root_complete = completed & (stack_pointer == 0)
        root_class = tl.where(
            root_complete & completed_leaf,
            resolved_class,
            root_class,
        )
        tl.store(
            work_classes + root_position,
            root_class,
            mask=root_complete,
        )
        tl.store(
            work_sums + root_position * CHANNELS,
            node_sum0,
            mask=root_complete,
        )
        tl.store(
            work_sums + root_position * CHANNELS + 1,
            node_sum1,
            mask=root_complete,
        )
        tl.store(
            work_sums + root_position * CHANNELS + 2,
            node_sum2,
            mask=root_complete,
        )
        tl.store(
            work_square_sums + root_position * CHANNELS,
            node_square0,
            mask=root_complete,
        )
        tl.store(
            work_square_sums + root_position * CHANNELS + 1,
            node_square1,
            mask=root_complete,
        )
        tl.store(
            work_square_sums + root_position * CHANNELS + 2,
            node_square2,
            mask=root_complete,
        )
        active &= ~root_complete
        parent_pointer = stack_pointer - 1
        return_to_parent = completed & (stack_pointer > 0)
        sum0_stack = _stack_write(
            sum0_stack,
            parent_pointer,
            stack_slots,
            _stack_read(sum0_stack, parent_pointer, stack_slots) + node_sum0,
            return_to_parent,
        )
        sum1_stack = _stack_write(
            sum1_stack,
            parent_pointer,
            stack_slots,
            _stack_read(sum1_stack, parent_pointer, stack_slots) + node_sum1,
            return_to_parent,
        )
        sum2_stack = _stack_write(
            sum2_stack,
            parent_pointer,
            stack_slots,
            _stack_read(sum2_stack, parent_pointer, stack_slots) + node_sum2,
            return_to_parent,
        )
        square0_stack = _stack_write(
            square0_stack,
            parent_pointer,
            stack_slots,
            _stack_read(square0_stack, parent_pointer, stack_slots)
            + node_square0,
            return_to_parent,
        )
        square1_stack = _stack_write(
            square1_stack,
            parent_pointer,
            stack_slots,
            _stack_read(square1_stack, parent_pointer, stack_slots)
            + node_square1,
            return_to_parent,
        )
        square2_stack = _stack_write(
            square2_stack,
            parent_pointer,
            stack_slots,
            _stack_read(square2_stack, parent_pointer, stack_slots)
            + node_square2,
            return_to_parent,
        )
        stack_pointer = tl.where(return_to_parent, parent_pointer, stack_pointer)
        child = _stack_read(child_stack, stack_pointer, stack_slots)
        split = active & ~completed & (child < 4)
        overflow = split & (stack_pointer + 1 >= STACK_SIZE)
        tl.atomic_or(status, 4, mask=overflow)
        split &= ~overflow
        active &= ~overflow
        child_stack = _stack_write(
            child_stack,
            stack_pointer,
            stack_slots,
            child + 1,
            split,
        )
        child_size = size // 2
        child_slot = child
        stack_pointer = tl.where(split, stack_pointer + 1, stack_pointer)
        zeros = tl.zeros(child.shape, tl.float32)
        sum0_stack = _stack_write(
            sum0_stack, stack_pointer, stack_slots, zeros, split
        )
        sum1_stack = _stack_write(
            sum1_stack, stack_pointer, stack_slots, zeros, split
        )
        sum2_stack = _stack_write(
            sum2_stack, stack_pointer, stack_slots, zeros, split
        )
        square0_stack = _stack_write(
            square0_stack, stack_pointer, stack_slots, zeros, split
        )
        square1_stack = _stack_write(
            square1_stack, stack_pointer, stack_slots, zeros, split
        )
        square2_stack = _stack_write(
            square2_stack, stack_pointer, stack_slots, zeros, split
        )
        top_stack = _stack_write(
            top_stack,
            stack_pointer,
            stack_slots,
            top + tl.where((child_slot & 2) != 0, child_size, 0),
            split,
        )
        left_stack = _stack_write(
            left_stack,
            stack_pointer,
            stack_slots,
            left + tl.where((child_slot & 1) != 0, child_size, 0),
            split,
        )
        size_stack = _stack_write(
            size_stack,
            stack_pointer,
            stack_slots,
            child_size,
            split,
        )
        child_stack = _stack_write(
            child_stack,
            stack_pointer,
            stack_slots,
            tl.zeros(child.shape, tl.int32),
            split,
        )


@triton.jit
def _emit_rows_kernel(
    row_offsets,
    row_documents,
    row_scales,
    row_ordinals,
    image_sizes,
    levels,
    relative_epsilon,
    row_values,
    row_valid_counts,
    row_significant,
    row_variation,
    document_rms,
    document_square_sums,
    document_kind_ids,
    document_float_values,
    document_float_offsets,
    work_classes,
    work_sums,
    work_square_sums,
    root_indices,
    CELLS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row_local = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row_start = tl.load(row_offsets + SCALE)
    row_count = tl.load(row_offsets + SCALE + 1) - row_start
    row_index = row_start + row_local
    live = (row_local < row_count) & (row_index < ROW_CAPACITY)
    document = tl.load(row_documents + row_index, mask=live, other=0)
    kind = tl.load(document_kind_ids + document, mask=live, other=0)
    is_dragon = kind == DRAGON_KIND
    is_text = kind == TEXT_KIND
    scale = tl.load(row_scales + row_index, mask=live, other=0)
    level = tl.load(levels + document, mask=live, other=0)
    exponent = tl.where(scale <= 1, level, level - scale + 1)
    span = 1 << exponent
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    shape_height = (height + span - 1) // span
    shape_width = (width + span - 1) // span
    ordinal = tl.load(row_ordinals + row_index, mask=live, other=0)
    valid_cells = tl.minimum(
        tl.maximum(shape_height * shape_width - ordinal * CELLS, 0), CELLS
    )
    maximum = tl.zeros(row_local.shape, tl.float32)
    variation = tl.zeros(row_local.shape, tl.float32)
    parameter_offset = tl.load(document_float_offsets + document, mask=live, other=0)
    parameter = document_float_values + parameter_offset
    for cell in range(CELLS):
        cell_live = live & (cell < valid_cells)
        approximation_live = cell_live & (scale == 0)
        detail_live = cell_live & (scale != 0)
        roots = row_index * CELLS * 4 + cell * 4
        first = tl.load(root_indices + roots, mask=cell_live, other=0)
        ur_root = tl.load(root_indices + roots + 1, mask=detail_live, other=0)
        ll_root = tl.load(root_indices + roots + 2, mask=detail_live, other=0)
        lr_root = tl.load(root_indices + roots + 3, mask=detail_live, other=0)
        for channel in range(CHANNELS):
            approximation = tl.load(
                work_sums + first * CHANNELS + channel,
                mask=approximation_live,
                other=0.0,
            ) / span.to(tl.float32)
            approximation_index = channel * CELLS + cell
            tl.store(
                row_values + row_index * ROW_WIDTH + approximation_index,
                approximation,
                mask=approximation_live,
            )
            square = tl.load(
                work_square_sums + first * CHANNELS + channel,
                mask=approximation_live,
                other=0.0,
            )
            tl.atomic_add(
                document_square_sums + document,
                square,
                mask=approximation_live,
            )
            maximum = tl.maximum(
                maximum,
                tl.where(approximation_live, tl.abs(approximation), 0.0),
            )
            ul = tl.load(
                work_sums + first * CHANNELS + channel,
                mask=detail_live,
                other=0.0,
            )
            ur = tl.load(
                work_sums + ur_root * CHANNELS + channel,
                mask=detail_live,
                other=0.0,
            )
            ll = tl.load(
                work_sums + ll_root * CHANNELS + channel,
                mask=detail_live,
                other=0.0,
            )
            lr = tl.load(
                work_sums + lr_root * CHANNELS + channel,
                mask=detail_live,
                other=0.0,
            )
            values0 = (ul - ur + ll - lr) / span.to(tl.float32)
            values1 = (ul + ur - ll - lr) / span.to(tl.float32)
            values2 = (ul - ur - ll + lr) / span.to(tl.float32)
            for orientation in range(3):
                detail = tl.where(
                    orientation == 0,
                    values0,
                    tl.where(orientation == 1, values1, values2),
                )
                output_index = (
                    orientation * CHANNELS * CELLS
                    + channel * CELLS
                    + cell
                )
                tl.store(
                    row_values + row_index * ROW_WIDTH + output_index,
                    detail,
                    mask=detail_live,
                )
                maximum = tl.maximum(
                    maximum,
                    tl.where(detail_live, tl.abs(detail), 0.0),
                )
        class0 = tl.load(work_classes + first, mask=cell_live, other=0)
        class1 = tl.load(work_classes + ur_root, mask=detail_live, other=0)
        class2 = tl.load(work_classes + ll_root, mask=detail_live, other=0)
        class3 = tl.load(work_classes + lr_root, mask=detail_live, other=0)
        same_constant = (
            ((scale == 0) & (class0 >= 2) & (class0 <= 3))
            | (
                (scale != 0)
                & (class0 >= 2)
                & (class0 <= 3)
                & (class0 == class1)
                & (class0 == class2)
                & (class0 == class3)
            )
        )
        all_background = (
            ((scale == 0) & (class0 == 1))
            | (
                (scale != 0)
                & (class0 == 1)
                & (class1 == 1)
                & (class2 == 1)
                & (class3 == 1)
            )
        )
        colors_min = tl.full(row_local.shape, float("inf"), tl.float32)
        colors_max = tl.full(row_local.shape, -float("inf"), tl.float32)
        background_delta = tl.zeros(row_local.shape, tl.float32)
        for channel in range(CHANNELS):
            for color in range(4):
                color_value = tl.load(
                    parameter + 12 + color * 3 + channel,
                    mask=cell_live & is_dragon,
                    other=0.0,
                )
                colors_min = tl.minimum(colors_min, color_value)
                colors_max = tl.maximum(colors_max, color_value)
            background_delta = tl.maximum(
                background_delta,
                tl.abs(
                    tl.load(
                        parameter + 21 + channel,
                        mask=cell_live & is_dragon,
                        other=0.0,
                    )
                    - tl.load(
                        parameter + 18 + channel,
                        mask=cell_live & is_dragon,
                        other=0.0,
                    )
                ),
            )
        horizontal = tl.sqrt(width.to(tl.float32) / height.to(tl.float32))
        vertical = 1.0 / horizontal
        phase_span = (
            2.0
            * horizontal
            * tl.abs(tl.load(
                parameter + 25, mask=cell_live & is_dragon, other=0.0
            ))
            * span.to(tl.float32)
            / tl.maximum(width.to(tl.float32) - 1.0, 1.0)
            + 2.0
            * vertical
            * tl.abs(tl.load(
                parameter + 26, mask=cell_live & is_dragon, other=0.0
            ))
            * span.to(tl.float32)
            / tl.maximum(height.to(tl.float32) - 1.0, 1.0)
        )
        background_bound = (
            0.5 * background_delta * phase_span * span.to(tl.float32)
        )
        full_bound = (colors_max - colors_min) * span.to(tl.float32)
        dragon_bound = tl.where(
            same_constant,
            0.0,
            tl.where(all_background, background_bound, full_bound),
        )
        text_bound = tl.where(all_background, 0.0, span.to(tl.float32))
        cell_bound = tl.where(is_text, text_bound, dragon_bound)
        variation = tl.maximum(
            variation,
            tl.where(cell_live, cell_bound, 0.0),
        )
    per_cell = tl.where(scale == 0, CHANNELS, 3 * CHANNELS)
    tl.store(row_valid_counts + row_index, valid_cells * per_cell, mask=live)
    rms = tl.load(document_rms + document, mask=live, other=0.0)
    epsilon = rms * tl.load(relative_epsilon + document, mask=live, other=0.0)
    tl.store(row_significant + row_index, (scale == 0) | (maximum > epsilon), mask=live)
    tl.store(row_variation + row_index, variation, mask=live)


@triton.jit
def _finalize_rms_kernel(
    row_offsets,
    row_scales,
    document_square_sums,
    image_sizes,
    document_rms,
    DOCUMENTS: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row_start = tl.load(row_offsets + SCALE)
    row_count = tl.load(row_offsets + SCALE + 1) - row_start
    first_scale = tl.load(row_scales + row_start, mask=row_count > 0, other=-1)
    live = (document < DOCUMENTS) & (first_scale == 0)
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    square_sum = tl.load(document_square_sums + document, mask=live, other=0.0)
    tl.store(
        document_rms + document,
        tl.sqrt(square_sum / (height * width * CHANNELS).to(tl.float32)),
        mask=live,
    )


def _execute_cuda(
    document_kind_ids,
    document_artifact_ids,
    document_parameter_bytes,
    document_parameter_offsets,
    document_float_values,
    document_float_offsets,
    document_integer_values,
    document_integer_offsets,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    row_offsets,
    scale_index,
    row_documents,
    row_scales,
    row_ordinals,
    row_bounds,
    row_spans,
    image_sizes,
    levels,
    relative_epsilon,
    maximum_morton_bit_count,
    maximum_field_depth,
    row_values,
    row_valid_counts,
    row_significant,
    row_variation,
    document_rms,
    document_square_sums,
    work_count,
    required_work_capacity,
    status,
    work_rows,
    work_cells,
    work_slots,
    work_depths,
    work_tops,
    work_lefts,
    work_sizes,
    work_first_children,
    work_classes,
    work_sums,
    work_square_sums,
    root_indices,
):
    del (
        document_parameter_bytes,
        document_parameter_offsets,
        row_bounds,
        row_spans,
    )
    block = 128
    row_capacity = row_documents.shape[0]
    work_capacity = work_rows.shape[0]
    cells = root_indices.shape[0] // (row_capacity * 4)
    row_width = row_values.shape[1]
    document_count = image_sizes.shape[0]
    _prepare_rms_kernel[(triton.cdiv(document_count, block),)](
        row_offsets,
        row_scales,
        document_square_sums,
        DOCUMENTS=document_count,
        SCALE=scale_index,
        BLOCK=block,
    )
    initialization_capacity = row_capacity * cells * 4
    dfs_block = 8
    stack_size = triton.next_power_of_2(maximum_field_depth + 1)
    _evaluate_roots_dfs_kernel[(
        triton.cdiv(initialization_capacity, dfs_block),
    )](
        document_kind_ids,
        document_artifact_ids,
        document_float_values,
        document_float_offsets,
        document_integer_values,
        document_integer_offsets,
        artifact_float_values,
        artifact_integer_values,
        descriptors,
        row_offsets,
        row_documents,
        row_scales,
        row_ordinals,
        image_sizes,
        levels,
        required_work_capacity,
        status,
        work_classes,
        work_sums,
        work_square_sums,
        root_indices,
        CELLS=cells,
        ROW_CAPACITY=row_capacity,
        ROOT_CAPACITY=work_capacity,
        MAX_BITS=maximum_morton_bit_count,
        STACK_SIZE=stack_size,
        SCALE=scale_index,
        BLOCK=dfs_block,
    )
    _emit_rows_kernel[(triton.cdiv(row_capacity, block),)](
        row_offsets,
        row_documents,
        row_scales,
        row_ordinals,
        image_sizes,
        levels,
        relative_epsilon,
        row_values,
        row_valid_counts,
        row_significant,
        row_variation,
        document_rms,
        document_square_sums,
        document_kind_ids,
        document_float_values,
        document_float_offsets,
        work_classes,
        work_sums,
        work_square_sums,
        root_indices,
        CELLS=cells,
        ROW_WIDTH=row_width,
        ROW_CAPACITY=row_capacity,
        SCALE=scale_index,
        BLOCK=block,
    )
    _finalize_rms_kernel[(triton.cdiv(document_count, block),)](
        row_offsets,
        row_scales,
        document_square_sums,
        image_sizes,
        document_rms,
        DOCUMENTS=document_count,
        SCALE=scale_index,
        BLOCK=block,
    )


_CUDA = torch.library.Library("attn_demo", "IMPL", "CUDA")
_CUDA.impl("execute_packed_analytic_field", _execute_cuda)


__all__ = []
