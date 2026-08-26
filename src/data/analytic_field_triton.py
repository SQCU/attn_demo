"""CUDA implementation of exact discrete packed analytic field rows."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .sparse_haar_addressing import compact_rectangular_morton_rank


DRAGON_KIND = 1
TEXT_KIND = 2
TEXT_SOLID_RENDERER = 2
TEXT_CHECKERBOARD_RENDERER = 3
TEXT_DRAGON_RENDERER = 4
MIXED_RENDERER = -1
DESCRIPTOR_WIDTH = 16
CHANNELS = 3
FIELD_STACK_SIZE = 32
DRAGON_KIND_TL = tl.constexpr(DRAGON_KIND)
TEXT_KIND_TL = tl.constexpr(TEXT_KIND)
TEXT_SOLID_RENDERER_TL = tl.constexpr(TEXT_SOLID_RENDERER)
TEXT_CHECKERBOARD_RENDERER_TL = tl.constexpr(TEXT_CHECKERBOARD_RENDERER)
TEXT_DRAGON_RENDERER_TL = tl.constexpr(TEXT_DRAGON_RENDERER)
MIXED_RENDERER_TL = tl.constexpr(MIXED_RENDERER)
DESCRIPTOR_WIDTH_TL = tl.constexpr(DESCRIPTOR_WIDTH)
CHANNELS_TL = tl.constexpr(CHANNELS)


TEXT_OPTICAL_DENSITY_BITS = 21
TEXT_OPTICAL_DENSITY_MASK = (1 << TEXT_OPTICAL_DENSITY_BITS) - 1
TEXT_OPTICAL_DENSITY_SCALE = 4096.0
TEXT_OPTICAL_DENSITY_BITS_TL = tl.constexpr(TEXT_OPTICAL_DENSITY_BITS)
TEXT_OPTICAL_DENSITY_MASK_TL = tl.constexpr(TEXT_OPTICAL_DENSITY_MASK)
TEXT_OPTICAL_DENSITY_SCALE_TL = tl.constexpr(TEXT_OPTICAL_DENSITY_SCALE)


@triton.jit
def _combine_alpha(accumulated, incoming):
    return tl.minimum(
        TEXT_OPTICAL_DENSITY_MASK_TL,
        accumulated + incoming,
    )


@triton.jit
def text_overlay_value(
    document,
    artifact_id,
    row,
    column,
    density0,
    density1,
    density2,
    document_float_values,
    document_float_offsets,
    document_integer_values,
    document_integer_offsets,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    image_sizes,
    live,
    maximum_morton_bit_count,
    BACKGROUND: tl.constexpr,
):
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    float_offset = tl.load(
        document_float_offsets + document, mask=live, other=0
    )
    integer_offset = tl.load(
        document_integer_offsets + document, mask=live, other=0
    )
    parameter = document_float_values + float_offset
    integer_parameter = document_integer_values + integer_offset
    base = BACKGROUND(
        artifact_id,
        parameter,
        integer_parameter,
        artifact_float_values,
        artifact_integer_values,
        descriptors,
        row,
        column,
        tl.full(row.shape, 1, tl.int64),
        height,
        width,
        live,
        maximum_morton_bit_count,
    )
    foreground = tl.load(integer_parameter + 1, mask=live, other=0)
    alpha0 = tl.where(
        density0 == TEXT_OPTICAL_DENSITY_MASK_TL,
        1.0,
        1.0
        - tl.exp(-density0.to(tl.float32) / TEXT_OPTICAL_DENSITY_SCALE_TL),
    )
    alpha1 = tl.where(
        density1 == TEXT_OPTICAL_DENSITY_MASK_TL,
        1.0,
        1.0
        - tl.exp(-density1.to(tl.float32) / TEXT_OPTICAL_DENSITY_SCALE_TL),
    )
    alpha2 = tl.where(
        density2 == TEXT_OPTICAL_DENSITY_MASK_TL,
        1.0,
        1.0
        - tl.exp(-density2.to(tl.float32) / TEXT_OPTICAL_DENSITY_SCALE_TL),
    )
    foreground0 = (foreground & 255).to(tl.float32) * (1.0 / 255.0)
    foreground1 = ((foreground >> 8) & 255).to(tl.float32) * (1.0 / 255.0)
    foreground2 = ((foreground >> 16) & 255).to(tl.float32) * (1.0 / 255.0)
    composite0 = base[2] * (1.0 - alpha0) + foreground0 * alpha0
    composite1 = base[3] * (1.0 - alpha1) + foreground1 * alpha1
    composite2 = base[4] * (1.0 - alpha2) + foreground2 * alpha2
    return (
        composite0 - base[2],
        composite1 - base[3],
        composite2 - base[4],
        composite0 * composite0
        + composite1 * composite1
        + composite2 * composite2
        - base[5]
        - base[6]
        - base[7],
    )


@triton.jit
def _text_region_alpha(
    integer_parameter,
    artifact_integer_values,
    text_descriptor,
    top,
    left,
    size,
    image_height,
    image_width,
    active,
):
    artifact = artifact_integer_values + tl.load(text_descriptor)
    coverage_offsets = artifact + tl.load(artifact + 9)
    coverage_y = artifact + tl.load(artifact + 10)
    coverage_x = artifact + tl.load(artifact + 11)
    coverage_alpha = artifact + tl.load(artifact + 12)
    contrast = tl.load(artifact + 20).to(tl.float32) * (1.0 / 65536.0)
    count = tl.load(integer_parameter + 2, mask=active, other=0).to(tl.int64)
    shift_x = tl.load(integer_parameter + 3, mask=active, other=0).to(tl.float32) * (1.0 / 65536.0)
    shift_y = tl.load(integer_parameter + 4, mask=active, other=0).to(tl.float32) * (1.0 / 65536.0)
    leaf_capacity = tl.load(integer_parameter + 5, mask=active, other=1).to(tl.int64)
    tree_offset = tl.load(integer_parameter + 6, mask=active, other=15).to(tl.int64)
    scene_height = tl.load(integer_parameter + 7, mask=active, other=1).to(tl.int64)
    scene_width = tl.load(integer_parameter + 8, mask=active, other=1).to(tl.int64)
    glyph_scale = tl.load(integer_parameter + 12, mask=active, other=65536).to(
        tl.float32
    ) * (1.0 / 65536.0)
    glyph_offset_x = tl.load(
        integer_parameter + 13, mask=active, other=0
    ).to(tl.float32) * (1.0 / 65536.0)
    glyph_offset_y = tl.load(
        integer_parameter + 14, mask=active, other=0
    ).to(tl.float32) * (1.0 / 65536.0)
    query_height = tl.maximum(image_height, 1)
    query_width = tl.maximum(image_width, 1)
    scene_top = (top * scene_height) // query_height
    scene_left = (left * scene_width) // query_width
    scene_bottom = (
        (top + size) * scene_height + query_height - 1
    ) // query_height
    scene_right = (
        (left + size) * scene_width + query_width - 1
    ) // query_width
    query_top = tl.floor(
        (scene_top.to(tl.float32) - glyph_offset_y) / glyph_scale
    ).to(tl.int64)
    query_left = tl.floor(
        (scene_left.to(tl.float32) - glyph_offset_x) / glyph_scale
    ).to(tl.int64)
    query_bottom = tl.ceil(
        (scene_bottom.to(tl.float32) - glyph_offset_y) / glyph_scale
    ).to(tl.int64)
    query_right = tl.ceil(
        (scene_right.to(tl.float32) - glyph_offset_x) / glyph_scale
    ).to(tl.int64)
    node_index = tl.full(top.shape, 1, tl.int64)
    present = tl.zeros(top.shape, tl.int1)
    alpha0 = tl.zeros(top.shape, tl.int64)
    alpha1 = tl.zeros(top.shape, tl.int64)
    alpha2 = tl.zeros(top.shape, tl.int64)
    scanning = active & (count > 0)
    while tl.sum(scanning.to(tl.int32), axis=0) > 0:
        node = integer_parameter + tree_offset + node_index * 4
        node_top = tl.load(node, mask=scanning, other=1 << 30).to(tl.int64)
        node_left = tl.load(node + 1, mask=scanning, other=1 << 30).to(tl.int64)
        node_bottom = tl.load(node + 2, mask=scanning, other=-(1 << 30)).to(tl.int64)
        node_right = tl.load(node + 3, mask=scanning, other=-(1 << 30)).to(tl.int64)
        intersects = scanning & (
            (node_left < query_right)
            & (node_right > query_left)
            & (node_top < query_bottom)
            & (node_bottom > query_top)
        )
        is_leaf = node_index >= leaf_capacity
        glyph_index = node_index - leaf_capacity
        valid_leaf = is_leaf & (glyph_index < count)
        found = intersects & valid_leaf
        present |= found
        record = integer_parameter + 15 + glyph_index * 3
        phase_glyph = tl.load(record, mask=found, other=0).to(tl.int64)
        glyph_left = tl.load(record + 1, mask=found, other=0).to(tl.int64)
        glyph_top = tl.load(record + 2, mask=found, other=0).to(tl.int64)
        leaf_glyph = found & (size == 1)
        coverage_start = tl.load(
            coverage_offsets + phase_glyph, mask=leaf_glyph, other=0
        ).to(tl.int64)
        coverage_stop = tl.load(
            coverage_offsets + phase_glyph + 1, mask=leaf_glyph, other=0
        ).to(tl.int64)
        sample_scene_row = tl.floor(
            (top.to(tl.float32) + 0.5) * scene_height.to(tl.float32)
            / query_height.to(tl.float32)
        )
        sample_scene_column = tl.floor(
            (left.to(tl.float32) + 0.5) * scene_width.to(tl.float32)
            / query_width.to(tl.float32)
        )
        for channel in range(CHANNELS_TL):
            channel_offset = channel - 1
            sample_row = tl.floor(
                (sample_scene_row - glyph_offset_y) / glyph_scale
                - channel_offset * shift_y
            ).to(tl.int64)
            sample_column = tl.floor(
                (sample_scene_column - glyph_offset_x) / glyph_scale
                - channel_offset * shift_x
            ).to(tl.int64)
            relative_row = sample_row - glyph_top
            relative_column = sample_column - glyph_left
            target = (relative_row << 32) | relative_column
            low = coverage_start
            high = coverage_stop
            searching_coverage = leaf_glyph & (low < high)
            while tl.sum(searching_coverage.to(tl.int32), axis=0) > 0:
                middle = (low + high) // 2
                candidate = (
                    tl.load(
                        coverage_y + middle,
                        mask=searching_coverage,
                        other=0,
                    ).to(tl.int64)
                    << 32
                ) | tl.load(
                    coverage_x + middle,
                    mask=searching_coverage,
                    other=0,
                ).to(tl.int64)
                lower = searching_coverage & (candidate < target)
                low = tl.where(lower, middle + 1, low)
                high = tl.where(
                    searching_coverage & ~lower, middle, high
                )
                searching_coverage = leaf_glyph & (low < high)
            selected = leaf_glyph & (low < coverage_stop)
            selected_key = (
                tl.load(coverage_y + low, mask=selected, other=-1).to(
                    tl.int64
                )
                << 32
            ) | tl.load(
                coverage_x + low, mask=selected, other=-1
            ).to(tl.int64)
            selected &= selected_key == target
            source_alpha = tl.load(
                coverage_alpha + low, mask=selected, other=0
            ).to(tl.float32) * contrast
            contribution = tl.minimum(
                255, tl.floor(source_alpha + 0.5).to(tl.int64)
            )
            selected &= contribution > 0
            if channel == 0:
                alpha0 = tl.where(
                    selected,
                    _combine_alpha(alpha0, contribution),
                    alpha0,
                )
            elif channel == 1:
                alpha1 = tl.where(
                    selected,
                    _combine_alpha(alpha1, contribution),
                    alpha1,
                )
            else:
                alpha2 = tl.where(
                    selected,
                    _combine_alpha(alpha2, contribution),
                    alpha2,
                )
        descend = intersects & ~is_leaf
        ascending_node = node_index
        ascending = scanning & ~descend & ((ascending_node & 1) == 1)
        while tl.sum(ascending.to(tl.int32), axis=0) > 0:
            ascending_node = tl.where(ascending, ascending_node >> 1, ascending_node)
            ascending = scanning & ~descend & (ascending_node > 0) & ((ascending_node & 1) == 1)
        sibling = tl.where(ascending_node > 0, ascending_node + 1, 0)
        node_index = tl.where(descend, node_index * 2, sibling)
        node_index = tl.where(present & (size != 1), 0, node_index)
        scanning = active & (node_index > 0) & ((size == 1) | ~present)
    return present, alpha0 | (alpha1 << 8) | (alpha2 << 16)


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
def _background_phase_moments(parameter, top, left, size, height, width):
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
    return area, sine_sum, sine_square_sum


@triton.jit
def _background_channel_sums(
    parameter,
    area,
    sine_sum,
    sine_square_sum,
    channel,
):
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
def _dragon_point_geometry(
    parameter,
    artifact_id,
    artifact_float_values,
    descriptor,
    row,
    column,
    height,
    width,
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
    plane_offset = tl.load(descriptor + 5)
    inside = tl.full(px.shape, True, tl.int1)
    lanes = tl.zeros_like(row)
    for plane in range(20):
        normal = artifact_float_values + plane_offset + plane * 3 + lanes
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
    turns_offset = tl.load(descriptor)
    amplitudes_offset = tl.load(descriptor + 2)
    sheet = tl.load(parameter).to(tl.int64)
    turns = tl.load(
        artifact_float_values + turns_offset + sheet,
        mask=active,
        other=1.0,
    )
    amplitude = tl.load(
        artifact_float_values + amplitudes_offset + sheet,
        mask=active,
        other=0.0,
    )
    crinkle_offset = tl.load(descriptor + 3)
    resolution = tl.load(descriptor + 4)
    winding_count = tl.load(descriptor + 9)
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
    best = tl.where(tl.abs(best) < float("inf"), best, rho - 0.99)
    coverage = tl.maximum(0.0, tl.minimum(1.0, (0.10 - tl.abs(best)) / 0.022))
    signed = tl.where(best > 0.0, 1.0, tl.where(best < 0.0, -1.0, 0.0))
    alpha = coverage * inside.to(tl.float32)
    phase = (
        tl.load(parameter + 24)
        + x * tl.load(parameter + 25)
        + y * tl.load(parameter + 26)
    )
    blend = 0.5 + 0.5 * tl.sin(phase)
    return alpha, signed, blend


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
    plane_offset = tl.load(descriptor + 5)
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
    lanes = tl.zeros_like(top)
    for plane in range(20):
        projection_min = tl.full(top.shape, float("inf"), tl.float32)
        projection_max = tl.full(top.shape, -float("inf"), tl.float32)
        normal = artifact_float_values + plane_offset + plane * 3 + lanes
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
    pyramid_offset = tl.load(descriptor + 7)
    pyramid_levels = tl.load(descriptor + 8)
    top_layout = (
        artifact_integer_values + pyramid_offset + (pyramid_levels - 1) * 3 + lanes
    )
    lower_offset = tl.load(top_layout, mask=active, other=0)
    upper_offset = tl.load(top_layout + 1, mask=active, other=0)
    crinkle_min = tl.load(
        artifact_float_values + lower_offset, mask=active, other=0.0
    )
    crinkle_max = tl.load(
        artifact_float_values + upper_offset, mask=active, other=0.0
    )
    amplitudes_offset = tl.load(descriptor + 2)
    sheet = tl.load(parameter).to(tl.int64)
    amplitude = tl.load(
        artifact_float_values + amplitudes_offset + sheet,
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
def _checkerboard_classify(parameter, top, left, size, height, width):
    last_row = tl.minimum(top + size - 1, height - 1)
    last_column = tl.minimum(left + size - 1, width - 1)
    angle = tl.load(parameter + 24)
    cycles = tl.load(parameter + 25)
    cosine = tl.cos(angle)
    sine = tl.sin(angle)
    u_min = tl.full(top.shape, float("inf"), tl.float32)
    u_max = tl.full(top.shape, -float("inf"), tl.float32)
    v_min = u_min
    v_max = u_max
    for corner in range(4):
        row = tl.where((corner & 2) == 0, top, last_row)
        column = tl.where((corner & 1) == 0, left, last_column)
        x = (column.to(tl.float32) + 0.5) / width.to(tl.float32) - 0.5
        y = (row.to(tl.float32) + 0.5) / height.to(tl.float32) - 0.5
        u = cycles * (cosine * x - sine * y)
        v = cycles * (sine * x + cosine * y)
        u_min = tl.minimum(u_min, u)
        u_max = tl.maximum(u_max, u)
        v_min = tl.minimum(v_min, v)
        v_max = tl.maximum(v_max, v)
    u0 = tl.floor(u_min).to(tl.int64)
    u1 = tl.floor(u_max).to(tl.int64)
    v0 = tl.floor(v_min).to(tl.int64)
    v1 = tl.floor(v_max).to(tl.int64)
    constant = (u0 == u1) & (v0 == v1)
    parity = (u0 + v0) & 1
    return tl.where(constant, 2 + parity, 0).to(tl.int32)


@triton.jit
def _morton_coordinates(rank, height, width, max_bits):
    remaining = rank
    row = tl.zeros(rank.shape, tl.int64)
    column = tl.zeros(rank.shape, tl.int64)
    local_height = height
    local_width = width
    bit = max_bits - 1
    while bit >= 0:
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
        bit -= 1
    return row, column


@triton.jit
def _evaluate_field_node_from_text(
    artifact_id,
    parameter,
    integer_parameter,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    text_present,
    text_alpha,
    top,
    left,
    size,
    height,
    width,
    active,
    KIND: tl.constexpr,
    max_bits,
):
    outside = (top >= height) | (left >= width)
    fully_inside = ((top + size) <= height) & ((left + size) <= width)
    area = size.to(tl.float32) * size.to(tl.float32)
    dragon_descriptor = (
        descriptors + DRAGON_KIND_TL * DESCRIPTOR_WIDTH_TL
    )
    if KIND == DRAGON_KIND_TL:
        classification = _dragon_classify(
            parameter,
            artifact_id,
            artifact_float_values,
            artifact_integer_values,
            dragon_descriptor,
            top,
            left,
            size,
            height,
            width,
            active,
        )
    else:
        if KIND == TEXT_SOLID_RENDERER_TL:
            classification = tl.full(top.shape, 1, tl.int32)
        elif KIND == TEXT_CHECKERBOARD_RENDERER_TL:
            classification = _checkerboard_classify(
                parameter, top, left, size, height, width
            )
        else:
            classification = _dragon_classify(
                parameter,
                artifact_id,
                artifact_float_values,
                artifact_integer_values,
                dragon_descriptor,
                top,
                left,
                size,
                height,
                width,
                active,
            )
    leaf = size == 1
    if KIND != DRAGON_KIND_TL:
        resolved = (
            outside
            | leaf
            | (fully_inside & ~text_present & (classification != 0))
        )
    else:
        resolved = outside | (fully_inside & (classification != 0)) | leaf
    if KIND != DRAGON_KIND_TL:
        resolved_class = tl.where(
            outside,
            5,
            tl.where(
                leaf & ((classification == 0) | text_present),
                4,
                classification,
            ),
        )
    else:
        resolved_class = tl.where(
            outside,
            5,
            tl.where(leaf & (classification == 0), 4, classification),
        )
    sum0 = tl.zeros(top.shape, tl.float32)
    sum1 = tl.zeros(top.shape, tl.float32)
    sum2 = tl.zeros(top.shape, tl.float32)
    square0 = tl.zeros(top.shape, tl.float32)
    square1 = tl.zeros(top.shape, tl.float32)
    square2 = tl.zeros(top.shape, tl.float32)
    if KIND == DRAGON_KIND_TL or KIND == TEXT_DRAGON_RENDERER_TL:
        (
            background_area,
            background_sine_sum,
            background_sine_square,
        ) = _background_phase_moments(
            parameter, top, left, size, height, width
        )
        dragon_alpha, dragon_signed, dragon_blend = _dragon_point_geometry(
            parameter,
            artifact_id,
            artifact_float_values,
            dragon_descriptor,
            top,
            left,
            height,
            width,
            active,
        )
    for channel in range(CHANNELS_TL):
        if KIND == DRAGON_KIND_TL:
            background_sum, background_square = _background_channel_sums(
                parameter,
                background_area,
                background_sine_sum,
                background_sine_square,
                channel,
            )
            foreground = tl.where(
                classification == 2,
                tl.load(parameter + 12 + channel),
                tl.load(parameter + 15 + channel),
            )
            point_background = (
                tl.load(parameter + 18 + channel) * (1.0 - dragon_blend)
                + tl.load(parameter + 21 + channel) * dragon_blend
            )
            point_foreground = tl.where(
                dragon_signed > 0.0,
                tl.load(parameter + 12 + channel),
                tl.load(parameter + 15 + channel),
            )
            point = (
                point_background * (1.0 - dragon_alpha)
                + point_foreground * dragon_alpha
            )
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
        else:
            solid_value = tl.load(parameter + 18 + channel)
            if KIND == TEXT_SOLID_RENDERER_TL:
                base_sum = solid_value * area
                base_square = solid_value * solid_value * area
                base_point = solid_value
            elif KIND == TEXT_CHECKERBOARD_RENDERER_TL:
                checker_value = tl.where(
                    classification == 2,
                    tl.load(parameter + 18 + channel),
                    tl.load(parameter + 21 + channel),
                )
                base_sum = checker_value * area
                base_square = checker_value * checker_value * area
                base_point = checker_value
            else:
                dragon_background_sum, dragon_background_square = (
                    _background_channel_sums(
                        parameter,
                        background_area,
                        background_sine_sum,
                        background_sine_square,
                        channel,
                    )
                )
                dragon_foreground = tl.where(
                    classification == 2,
                    tl.load(parameter + 12 + channel),
                    tl.load(parameter + 15 + channel),
                )
                point_background = (
                    tl.load(parameter + 18 + channel) * (1.0 - dragon_blend)
                    + tl.load(parameter + 21 + channel) * dragon_blend
                )
                point_foreground = tl.where(
                    dragon_signed > 0.0,
                    tl.load(parameter + 12 + channel),
                    tl.load(parameter + 15 + channel),
                )
                dragon_point = (
                    point_background * (1.0 - dragon_alpha)
                    + point_foreground * dragon_alpha
                )
                base_sum = tl.where(
                    classification == 1,
                    dragon_background_sum,
                    tl.where(
                        classification >= 2,
                        dragon_foreground * area,
                        dragon_point,
                    ),
                )
                base_square = tl.where(
                    classification == 1,
                    dragon_background_square,
                    tl.where(
                        classification >= 2,
                        dragon_foreground * dragon_foreground * area,
                        dragon_point * dragon_point,
                    ),
                )
                base_point = dragon_point
            alpha = (
                ((text_alpha >> (channel * 8)) & 255).to(tl.float32)
                * (1.0 / 255.0)
            )
            foreground_rgb = tl.load(
                integer_parameter + 1,
                mask=active & text_present,
                other=0,
            ).to(tl.int64)
            foreground = (
                ((foreground_rgb >> (channel * 8)) & 255).to(tl.float32)
                * (1.0 / 255.0)
            )
            composited = base_point * (1.0 - alpha) + foreground * alpha
            value_sum = tl.where(
                outside,
                0.0,
                tl.where(text_present & leaf, composited, base_sum),
            )
            square_sum = tl.where(
                outside,
                0.0,
                tl.where(
                    text_present & leaf,
                    composited * composited,
                    base_square,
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
def _evaluate_field_node(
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
    KIND: tl.constexpr,
    INCLUDE_TEXT: tl.constexpr,
    max_bits,
):
    """Evaluate one background from one shared spatial text relation."""

    if KIND != DRAGON_KIND_TL and INCLUDE_TEXT:
        text_descriptor = descriptors + TEXT_KIND_TL * DESCRIPTOR_WIDTH_TL
        text_present, text_alpha = _text_region_alpha(
            integer_parameter,
            artifact_integer_values,
            text_descriptor,
            top,
            left,
            size,
            height,
            width,
            active,
        )
    else:
        text_present = tl.zeros(top.shape, tl.int1)
        text_alpha = tl.zeros(top.shape, tl.int64)
    return _evaluate_field_node_from_text(
        artifact_id,
        parameter,
        integer_parameter,
        artifact_float_values,
        artifact_integer_values,
        descriptors,
        text_present,
        text_alpha,
        top,
        left,
        size,
        height,
        width,
        active,
        KIND=KIND,
        max_bits=max_bits,
    )


@triton.jit
def _evaluate_dragon_field_node(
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
    max_bits,
):
    """Evaluate the Dragon algebra once for a Dragon document."""

    return _evaluate_field_node(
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
        KIND=DRAGON_KIND_TL,
        INCLUDE_TEXT=False,
        max_bits=max_bits,
    )


@triton.jit
def _evaluate_text_solid_background_node(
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
    max_bits,
):
    return _evaluate_field_node(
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
        KIND=TEXT_SOLID_RENDERER_TL,
        INCLUDE_TEXT=False,
        max_bits=max_bits,
    )


@triton.jit
def _evaluate_text_checkerboard_background_node(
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
    max_bits,
):
    return _evaluate_field_node(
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
        KIND=TEXT_CHECKERBOARD_RENDERER_TL,
        INCLUDE_TEXT=False,
        max_bits=max_bits,
    )


@triton.jit
def _evaluate_text_dragon_background_node(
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
    max_bits,
):
    return _evaluate_field_node(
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
        KIND=TEXT_DRAGON_RENDERER_TL,
        INCLUDE_TEXT=False,
        max_bits=max_bits,
    )


@triton.jit
def _evaluate_text_field_node(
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
    max_bits,
    RENDERER_KIND: tl.constexpr,
):
    """Evaluate one text renderer without executing the other two algebras."""

    return _evaluate_field_node(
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
        KIND=RENDERER_KIND,
        INCLUDE_TEXT=True,
        max_bits=max_bits,
    )


@triton.jit
def _finalize_sparse_region_rms_kernel(
    image_sizes,
    document_energy,
    document_rms,
    documents,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    energy = tl.maximum(
        tl.load(document_energy + document, mask=live, other=0.0), 0.0
    )
    tl.store(
        document_rms + document,
        tl.sqrt(energy / (height * width * CHANNELS_TL).to(tl.float32)),
        mask=live,
    )




def finalize_sparse_analytic_rms(
    image_sizes: torch.Tensor,
    document_energy: torch.Tensor,
    document_rms: torch.Tensor,
) -> None:
    """Publish image RMS from the one source-independent field traversal."""

    documents = image_sizes.shape[0]
    _finalize_sparse_region_rms_kernel[(triton.cdiv(documents, 128),)](
        image_sizes,
        document_energy,
        document_rms,
        documents,
        BLOCK=128,
    )




# Public Triton functionals used by the coefficient-tree lowering.  They are
# the one numerical definition of analytic field moments and Morton geometry;
# the tree scheduler owns only address publication and reduction order.
analytic_dragon_field_node_moments = _evaluate_dragon_field_node
analytic_text_solid_background_node_moments = (
    _evaluate_text_solid_background_node
)
analytic_text_checkerboard_background_node_moments = (
    _evaluate_text_checkerboard_background_node
)
analytic_text_dragon_background_node_moments = (
    _evaluate_text_dragon_background_node
)
analytic_text_field_node_moments = _evaluate_text_field_node
analytic_background_phase_moments = _background_phase_moments
analytic_background_channel_sums = _background_channel_sums
analytic_morton_coordinates = _morton_coordinates


__all__ = [
    "analytic_dragon_field_node_moments",
    "analytic_background_channel_sums",
    "analytic_background_phase_moments",
    "analytic_morton_coordinates",
    "analytic_text_checkerboard_background_node_moments",
    "analytic_text_dragon_background_node_moments",
    "analytic_text_solid_background_node_moments",
    "analytic_text_field_node_moments",
    "finalize_sparse_analytic_rms",
]
