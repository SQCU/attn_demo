"""CUDA implementation of exact discrete packed analytic field rows."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .sparse_haar_addressing import (
    compact_rectangular_morton_rank,
    find_or_insert_sparse_coefficient_key,
)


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
def _text_hash64(value):
    additive = tl.full(value.shape, -7046029254386353131, tl.int64).to(tl.uint64)
    multiplier_a = tl.full(value.shape, -4658895280553007687, tl.int64).to(tl.uint64)
    multiplier_b = tl.full(value.shape, -7723592293110705685, tl.int64).to(tl.uint64)
    value += additive
    value = (value ^ (value >> 30)) * multiplier_a
    value = (value ^ (value >> 27)) * multiplier_b
    return value ^ (value >> 31)


@triton.jit
def _insert_text_sample(
    hash_documents,
    hash_rows,
    hash_columns,
    hash_optical_density,
    active_slots,
    active_slot_count,
    epoch,
    document,
    row,
    column,
    packed_alpha,
    active,
    capacity,
    active_slot_capacity,
):
    epoch_tag = epoch << 32
    document_tag = epoch_tag | document
    claimed = epoch_tag | 0xFFFFFFFF
    mixed = _text_hash64(document.to(tl.uint64))
    mixed ^= _text_hash64(row.to(tl.uint64))
    mixed ^= _text_hash64(column.to(tl.uint64))
    slot = (mixed % capacity.to(tl.uint64)).to(tl.int64)
    probes = tl.zeros(document.shape, tl.int64)
    matched = tl.zeros(document.shape, tl.int1)
    created_any = tl.zeros(document.shape, tl.int1)
    created_slot = tl.zeros(document.shape, tl.int64)
    searching = active
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        document_pointer = hash_documents + slot
        observed = tl.load(document_pointer, mask=searching, other=-1)
        stale = searching & ((observed >> 32) != epoch)
        prior = tl.atomic_cas(
            document_pointer,
            observed,
            tl.where(stale, claimed, observed),
        )
        created = stale & (prior == observed)
        created_any |= created
        created_slot = tl.where(created, slot, created_slot)
        tl.store(hash_rows + slot, row, mask=created)
        tl.store(hash_columns + slot, column, mask=created)
        tl.store(hash_optical_density + slot, 0, mask=created)
        tl.atomic_xchg(document_pointer, document_tag, mask=created)
        present = tl.where(stale, prior, observed)
        pending = searching & (present == claimed)
        existing = searching & (present == document_tag)
        same = existing & (
            (tl.load(hash_rows + slot, mask=existing, other=-1) == row)
            & (tl.load(hash_columns + slot, mask=existing, other=-1) == column)
        )
        accepted = created | same
        matched |= accepted
        collision = searching & ~accepted & ~pending
        probes += collision.to(tl.int64)
        slot = tl.where(collision, (slot + 1) % capacity, slot)
        searching = active & ~matched & (probes < capacity)

    created_prefix = tl.cumsum(created_any.to(tl.int32), axis=0) - created_any.to(
        tl.int32
    )
    created_count = tl.sum(created_any.to(tl.int32), axis=0)
    created_base = tl.atomic_add(
        active_slot_count, created_count, mask=created_count != 0
    )
    active_position = created_base + created_prefix
    stored_created = created_any & (active_position < active_slot_capacity)
    tl.store(
        active_slots + active_position, created_slot, mask=stored_created
    )

    updating = matched & (packed_alpha != 0)
    density_pointer = hash_optical_density + slot
    old = tl.load(density_pointer, mask=updating, other=0).to(tl.int64)
    while tl.sum(updating.to(tl.int32), axis=0) > 0:
        new = old
        for channel in range(CHANNELS_TL):
            incoming = (packed_alpha >> (channel * 8)) & 255
            transmittance = tl.maximum(
                1.0 - incoming.to(tl.float32) * (1.0 / 255.0),
                1.0 / 255.0,
            )
            incoming_density = tl.where(
                incoming == 255,
                TEXT_OPTICAL_DENSITY_MASK_TL,
                tl.minimum(
                    TEXT_OPTICAL_DENSITY_MASK_TL,
                    tl.floor(
                        -libdevice.log(transmittance)
                        * TEXT_OPTICAL_DENSITY_SCALE_TL
                        + 0.5
                    ).to(tl.int64),
                ),
            )
            shift = channel * TEXT_OPTICAL_DENSITY_BITS_TL
            prior_density = (old >> shift) & TEXT_OPTICAL_DENSITY_MASK_TL
            combined = tl.minimum(
                TEXT_OPTICAL_DENSITY_MASK_TL,
                prior_density + incoming_density,
            )
            new = (
                new & ~(TEXT_OPTICAL_DENSITY_MASK_TL << shift)
            ) | (
                combined << shift
            )
        observed = tl.atomic_cas(
            tl.where(updating, density_pointer, hash_optical_density),
            tl.where(updating, old, tl.full(old.shape, -1, tl.int64)),
            new,
        )
        succeeded = observed == old
        old = observed
        updating &= ~succeeded
    return (active & ~matched) | (created_any & ~stored_created)


@triton.jit
def _count_text_glyphs_kernel(
    document_kind_ids,
    document_integer_values,
    document_integer_offsets,
    glyph_counts,
    documents,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    integer_offset = tl.load(
        document_integer_offsets + document, mask=live, other=0
    )
    text = live & (
        tl.load(document_kind_ids + document, mask=live, other=0)
        == TEXT_KIND_TL
    )
    count = tl.load(
        document_integer_values + integer_offset + 2,
        mask=text,
        other=0,
    )
    tl.store(glyph_counts + document, count, mask=live)


@triton.jit
def _combine_alpha(accumulated, incoming):
    return tl.minimum(
        TEXT_OPTICAL_DENSITY_MASK_TL,
        accumulated + incoming,
    )


@triton.jit
def _text_overlay_value(
    document,
    artifact_id,
    row,
    column,
    packed_density,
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
    base = _evaluate_text_background_node(
        TEXT_SOLID_RENDERER_TL + (artifact_id & 3),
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
    density0 = packed_density & TEXT_OPTICAL_DENSITY_MASK_TL
    density1 = (
        packed_density >> TEXT_OPTICAL_DENSITY_BITS_TL
    ) & TEXT_OPTICAL_DENSITY_MASK_TL
    density2 = (
        packed_density >> (2 * TEXT_OPTICAL_DENSITY_BITS_TL)
    ) & TEXT_OPTICAL_DENSITY_MASK_TL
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


@triton.jit(
    do_not_specialize=[
        "active_slot_capacity",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["active_slot_capacity"],
)
def _evaluate_text_overlay_values_kernel(
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    document_integer_values,
    document_integer_offsets,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    image_sizes,
    document_energy,
    point_document_ids,
    point_rows,
    point_columns,
    point_optical_density,
    active_slots,
    active_slot_count,
    active_slot_capacity,
    point_values,
    documents,
    maximum_morton_bit_count,
    BLOCK: tl.constexpr,
):
    logical = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    stride = tl.num_programs(0) * BLOCK
    logical_count = tl.minimum(tl.load(active_slot_count), active_slot_capacity)
    active = logical < logical_count
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        point = tl.load(active_slots + logical, mask=active, other=0)
        document = tl.load(
            point_document_ids + point, mask=active, other=0
        ) & 0xFFFFFFFF
        live = active & (document >= 0) & (document < documents)
        artifact_id = tl.load(
            document_artifact_ids + document, mask=live, other=0
        )
        row = tl.load(point_rows + point, mask=live, other=0)
        column = tl.load(point_columns + point, mask=live, other=0)
        packed_density = tl.load(
            point_optical_density + point, mask=live, other=0
        ).to(tl.int64)
        delta0, delta1, delta2, correction = _text_overlay_value(
            document,
            artifact_id,
            row,
            column,
            packed_density,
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
        )
        tl.store(point_values + point * 3, delta0, mask=live)
        tl.store(point_values + point * 3 + 1, delta1, mask=live)
        tl.store(point_values + point * 3 + 2, delta2, mask=live)
        tl.atomic_add(document_energy + document, correction, mask=live)
        logical += stride
        active = logical < logical_count


@triton.jit(
    do_not_specialize=["documents", "hash_capacity"],
    do_not_specialize_on_alignment=["hash_capacity"],
)
def _expand_text_sample_hash_kernel(
    document_kind_ids,
    document_integer_values,
    document_integer_offsets,
    artifact_integer_values,
    descriptors,
    image_sizes,
    hash_documents,
    hash_rows,
    hash_columns,
    hash_optical_density,
    active_slots,
    active_slot_count,
    hash_epoch,
    glyph_offsets,
    required_capacity,
    status,
    documents,
    hash_capacity,
    active_slot_capacity,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    text_descriptor = descriptors + TEXT_KIND_TL * DESCRIPTOR_WIDTH_TL
    artifact = artifact_integer_values + tl.load(text_descriptor)
    phase_boxes = artifact + tl.load(artifact + 8)
    coverage_offsets = artifact + tl.load(artifact + 9)
    coverage_y = artifact + tl.load(artifact + 10)
    coverage_x = artifact + tl.load(artifact + 11)
    coverage_alpha = artifact + tl.load(artifact + 12)
    contrast = tl.load(artifact + 20).to(tl.float32) * (1.0 / 65536.0)
    epoch = tl.load(hash_epoch).to(tl.int64)
    glyph_total = tl.load(glyph_offsets + documents).to(tl.int64)
    glyph = tl.program_id(0).to(tl.int64)
    glyph_stride = tl.num_programs(0).to(tl.int64)
    while glyph < glyph_total:
        low_document = tl.zeros((), tl.int64)
        high_document = documents.to(tl.int64)
        while low_document < high_document:
            middle_document = (low_document + high_document) // 2
            middle_stop = tl.load(glyph_offsets + middle_document + 1)
            before_stop = glyph < middle_stop
            low_document = tl.where(
                before_stop, low_document, middle_document + 1
            )
            high_document = tl.where(
                before_stop, middle_document, high_document
            )
        document = low_document
        glyph_index = glyph - tl.load(glyph_offsets + document)
        integer_offset = tl.load(document_integer_offsets + document)
        integer_parameter = document_integer_values + integer_offset
        shift_x = tl.load(integer_parameter + 3).to(tl.float32) * (
            1.0 / 65536.0
        )
        shift_y = tl.load(integer_parameter + 4).to(tl.float32) * (
            1.0 / 65536.0
        )
        scene_height = tl.load(integer_parameter + 7).to(tl.int64)
        scene_width = tl.load(integer_parameter + 8).to(tl.int64)
        glyph_scale = tl.load(integer_parameter + 12).to(tl.float32) * (
            1.0 / 65536.0
        )
        glyph_offset_x = tl.load(integer_parameter + 13).to(tl.float32) * (
            1.0 / 65536.0
        )
        glyph_offset_y = tl.load(integer_parameter + 14).to(tl.float32) * (
            1.0 / 65536.0
        )
        query_height = tl.maximum(
            tl.load(image_sizes + document * 2), 1
        ).to(tl.int64)
        query_width = tl.maximum(
            tl.load(image_sizes + document * 2 + 1), 1
        ).to(tl.int64)
        record = integer_parameter + 15 + glyph_index * 3
        phase_glyph = tl.load(record).to(tl.int64)
        glyph_left = tl.load(record + 1).to(tl.int64)
        glyph_top = tl.load(record + 2).to(tl.int64)
        phase_box = phase_boxes + phase_glyph * 6
        glyph_width = tl.load(phase_box + 4).to(tl.int64)
        glyph_height = tl.load(phase_box + 5).to(tl.int64)
        coverage_start = tl.load(coverage_offsets + phase_glyph).to(tl.int64)
        coverage_stop = tl.load(coverage_offsets + phase_glyph + 1).to(
            tl.int64
        )
        for channel in range(CHANNELS_TL):
            channel_offset = channel - 1
            scene_row_low = tl.ceil(
                glyph_offset_y
                + glyph_scale
                * (glyph_top.to(tl.float32) + channel_offset * shift_y)
            ).to(tl.int64)
            scene_row_high = tl.ceil(
                glyph_offset_y
                + glyph_scale
                * (
                    glyph_top.to(tl.float32)
                    + glyph_height.to(tl.float32)
                    + channel_offset * shift_y
                )
            ).to(tl.int64) - 1
            scene_column_low = tl.ceil(
                glyph_offset_x
                + glyph_scale
                * (glyph_left.to(tl.float32) + channel_offset * shift_x)
            ).to(tl.int64)
            scene_column_high = tl.ceil(
                glyph_offset_x
                + glyph_scale
                * (
                    glyph_left.to(tl.float32)
                    + glyph_width.to(tl.float32)
                    + channel_offset * shift_x
                )
            ).to(tl.int64) - 1
            row_start = tl.maximum(
                0,
                tl.ceil(
                    scene_row_low.to(tl.float32)
                    * query_height.to(tl.float32)
                    / scene_height.to(tl.float32)
                    - 0.5
                ).to(tl.int64) - 2,
            )
            row_stop = tl.minimum(
                query_height - 1,
                tl.ceil(
                    (scene_row_high + 1).to(tl.float32)
                    * query_height.to(tl.float32)
                    / scene_height.to(tl.float32)
                    - 0.5
                ).to(tl.int64) + 1,
            )
            column_start = tl.maximum(
                0,
                tl.ceil(
                    scene_column_low.to(tl.float32)
                    * query_width.to(tl.float32)
                    / scene_width.to(tl.float32)
                    - 0.5
                ).to(tl.int64) - 2,
            )
            column_stop = tl.minimum(
                query_width - 1,
                tl.ceil(
                    (scene_column_high + 1).to(tl.float32)
                    * query_width.to(tl.float32)
                    / scene_width.to(tl.float32)
                    - 0.5
                ).to(tl.int64) + 1,
            )
            columns = tl.maximum(column_stop - column_start + 1, 0)
            rows = tl.maximum(row_stop - row_start + 1, 0)
            pixel_count = rows * columns
            pixel = lane.to(tl.int64)
            pixel_live = (glyph_width > 0) & (glyph_height > 0) & (
                pixel < pixel_count
            )
            while tl.sum(pixel_live.to(tl.int32), axis=0) > 0:
                row = row_start + pixel // columns
                column = column_start + pixel - (pixel // columns) * columns
                sample_scene_row = tl.floor(
                    (row.to(tl.float32) + 0.5)
                    * scene_height.to(tl.float32)
                    / query_height.to(tl.float32)
                )
                sample_scene_column = tl.floor(
                    (column.to(tl.float32) + 0.5)
                    * scene_width.to(tl.float32)
                    / query_width.to(tl.float32)
                )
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
                low = coverage_start + tl.zeros(pixel.shape, tl.int64)
                high = coverage_stop + tl.zeros(pixel.shape, tl.int64)
                searching = pixel_live & (low < high)
                while tl.sum(searching.to(tl.int32), axis=0) > 0:
                    middle = (low + high) // 2
                    candidate = (
                        tl.load(
                            coverage_y + middle,
                            mask=searching,
                            other=0,
                        ).to(tl.int64)
                        << 32
                    ) | tl.load(
                        coverage_x + middle,
                        mask=searching,
                        other=0,
                    ).to(tl.int64)
                    lower = searching & (candidate < target)
                    low = tl.where(lower, middle + 1, low)
                    high = tl.where(searching & ~lower, middle, high)
                    searching = pixel_live & (low < high)
                found = pixel_live & (low < coverage_stop)
                found_key = (
                    tl.load(
                        coverage_y + low,
                        mask=found,
                        other=-1,
                    ).to(tl.int64)
                    << 32
                ) | tl.load(
                    coverage_x + low,
                    mask=found,
                    other=-1,
                ).to(tl.int64)
                found &= found_key == target
                source_alpha = tl.load(
                    coverage_alpha + low,
                    mask=found,
                    other=0,
                ).to(tl.float32) * contrast
                contribution = tl.minimum(
                    255,
                    tl.floor(source_alpha + 0.5).to(tl.int64),
                )
                inserting = found & (contribution > 0)
                failed = _insert_text_sample(
                    hash_documents,
                    hash_rows,
                    hash_columns,
                    hash_optical_density,
                    active_slots,
                    active_slot_count,
                    epoch,
                    document + tl.zeros(row.shape, tl.int64),
                    row,
                    column,
                    contribution << (channel * 8),
                    inserting,
                    hash_capacity,
                    active_slot_capacity,
                )
                tl.atomic_or(
                    status,
                    8,
                    mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
                )
                tl.atomic_max(
                    required_capacity,
                    hash_capacity * 4,
                    mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
                )
                pixel += BLOCK
                pixel_live = (glyph_width > 0) & (glyph_height > 0) & (
                    pixel < pixel_count
                )
        glyph += glyph_stride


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
def _prepare_rms_kernel(
    row_offsets,
    row_scales,
    document_square_sums,
    status,
    documents,
    row_capacity,
    scale,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row_start = tl.load(row_offsets + scale)
    row_count = tl.load(row_offsets + scale + 1) - row_start
    healthy = tl.load(status) == 0
    first_scale = tl.load(
        row_scales + row_start,
        mask=healthy & (row_count > 0) & (row_start < row_capacity),
        other=-1,
    )
    live = (
        (document < documents)
        & (first_scale == 0)
        & healthy
    )
    tl.store(document_square_sums + document, 0.0, mask=live)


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
        if INCLUDE_TEXT:
            text_descriptor = (
                descriptors + TEXT_KIND_TL * DESCRIPTOR_WIDTH_TL
            )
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
                integer_parameter + 1, mask=active, other=0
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
def _select_mixed_renderer_value(
    renderer_kind,
    dragon_value,
    solid_value,
    checker_value,
    text_dragon_value,
):
    value = tl.where(
        renderer_kind == DRAGON_KIND_TL,
        dragon_value,
        solid_value,
    )
    value = tl.where(
        renderer_kind == TEXT_CHECKERBOARD_RENDERER_TL,
        checker_value,
        value,
    )
    return tl.where(
        renderer_kind == TEXT_DRAGON_RENDERER_TL,
        text_dragon_value,
        value,
    )


@triton.jit
def _evaluate_mixed_field_node(
    renderer_kind,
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
    INCLUDE_TEXT: tl.constexpr,
):
    """Evaluate every renderer kind in one mixed-document launch."""

    dragon = _evaluate_field_node(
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
        active & (renderer_kind == DRAGON_KIND_TL),
        KIND=DRAGON_KIND_TL,
        INCLUDE_TEXT=False,
        max_bits=max_bits,
    )
    solid = _evaluate_field_node(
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
        active & (renderer_kind == TEXT_SOLID_RENDERER_TL),
        KIND=TEXT_SOLID_RENDERER_TL,
        INCLUDE_TEXT=INCLUDE_TEXT,
        max_bits=max_bits,
    )
    checker = _evaluate_field_node(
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
        active & (renderer_kind == TEXT_CHECKERBOARD_RENDERER_TL),
        KIND=TEXT_CHECKERBOARD_RENDERER_TL,
        INCLUDE_TEXT=INCLUDE_TEXT,
        max_bits=max_bits,
    )
    text_dragon = _evaluate_field_node(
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
        active & (renderer_kind == TEXT_DRAGON_RENDERER_TL),
        KIND=TEXT_DRAGON_RENDERER_TL,
        INCLUDE_TEXT=INCLUDE_TEXT,
        max_bits=max_bits,
    )
    return (
        _select_mixed_renderer_value(
            renderer_kind, dragon[0], solid[0], checker[0], text_dragon[0]
        ),
        _select_mixed_renderer_value(
            renderer_kind, dragon[1], solid[1], checker[1], text_dragon[1]
        ),
        _select_mixed_renderer_value(
            renderer_kind, dragon[2], solid[2], checker[2], text_dragon[2]
        ),
        _select_mixed_renderer_value(
            renderer_kind, dragon[3], solid[3], checker[3], text_dragon[3]
        ),
        _select_mixed_renderer_value(
            renderer_kind, dragon[4], solid[4], checker[4], text_dragon[4]
        ),
        _select_mixed_renderer_value(
            renderer_kind, dragon[5], solid[5], checker[5], text_dragon[5]
        ),
        _select_mixed_renderer_value(
            renderer_kind, dragon[6], solid[6], checker[6], text_dragon[6]
        ),
        _select_mixed_renderer_value(
            renderer_kind, dragon[7], solid[7], checker[7], text_dragon[7]
        ),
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
def _evaluate_text_background_node(
    renderer_kind,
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
    """Evaluate only the three configured text-background algebras."""

    solid = _evaluate_field_node(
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
        active & (renderer_kind == TEXT_SOLID_RENDERER_TL),
        KIND=TEXT_SOLID_RENDERER_TL,
        INCLUDE_TEXT=True,
        max_bits=max_bits,
    )
    checker = _evaluate_field_node(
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
        active & (renderer_kind == TEXT_CHECKERBOARD_RENDERER_TL),
        KIND=TEXT_CHECKERBOARD_RENDERER_TL,
        INCLUDE_TEXT=True,
        max_bits=max_bits,
    )
    dragon = _evaluate_field_node(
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
        active & (renderer_kind == TEXT_DRAGON_RENDERER_TL),
        KIND=TEXT_DRAGON_RENDERER_TL,
        INCLUDE_TEXT=True,
        max_bits=max_bits,
    )
    return (
        _select_mixed_renderer_value(renderer_kind, solid[0], solid[0], checker[0], dragon[0]),
        _select_mixed_renderer_value(renderer_kind, solid[1], solid[1], checker[1], dragon[1]),
        _select_mixed_renderer_value(renderer_kind, solid[2], solid[2], checker[2], dragon[2]),
        _select_mixed_renderer_value(renderer_kind, solid[3], solid[3], checker[3], dragon[3]),
        _select_mixed_renderer_value(renderer_kind, solid[4], solid[4], checker[4], dragon[4]),
        _select_mixed_renderer_value(renderer_kind, solid[5], solid[5], checker[5], dragon[5]),
        _select_mixed_renderer_value(renderer_kind, solid[6], solid[6], checker[6], dragon[6]),
        _select_mixed_renderer_value(renderer_kind, solid[7], solid[7], checker[7], dragon[7]),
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
def _evaluate_roots_dfs_block(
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
    index,
    CELLS: tl.constexpr,
    row_capacity,
    root_capacity,
    max_bits,
    STACK_SIZE: tl.constexpr,
    scale_index,
    BLOCK: tl.constexpr,
    ACTIVE_KIND: tl.constexpr,
):
    row_start = tl.load(row_offsets + scale_index)
    row_count = tl.load(row_offsets + scale_index + 1) - row_start
    row_local = index // (CELLS * 4)
    cell = (index // 4) % CELLS
    slot = index % 4
    row_index = row_start + row_local
    healthy = tl.load(status) == 0
    row_live = (
        (row_local < row_count)
        & (row_index < row_capacity)
        & healthy
    )
    scale = tl.load(row_scales + row_index, mask=row_live, other=0)
    slot_live = (scale != 0) | (slot == 0)
    active = (
        row_live
        & slot_live
        & (row_index < row_capacity)
        & healthy
    )
    document = tl.load(row_documents + row_index, mask=active, other=0)
    kind = tl.load(document_kind_ids + document, mask=active, other=0)
    artifact_id = tl.load(
        document_artifact_ids + document, mask=active, other=0
    )
    supported = (kind == DRAGON_KIND_TL) | (kind == TEXT_KIND_TL)
    if ACTIVE_KIND == DRAGON_KIND_TL:
        unsupported = tl.sum(
            (active & ~supported).to(tl.int32), axis=0
        ) != 0
        tl.atomic_or(status, 2, mask=unsupported)
    if ACTIVE_KIND == DRAGON_KIND_TL:
        active &= kind == DRAGON_KIND_TL
    else:
        active &= (
            (kind == TEXT_KIND_TL)
            & ((artifact_id & 3) == (ACTIVE_KIND - TEXT_SOLID_RENDERER_TL))
        )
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
        rank, shape_height, shape_width, max_bits
    )
    half = span // 2
    root_size = tl.where(scale == 0, span, half)
    root_top = cell_row * span + tl.where((slot & 2) != 0, half, 0)
    root_left = cell_column * span + tl.where((slot & 1) != 0, half, 0)
    root_position = row_index * CELLS * 4 + cell * 4 + slot
    fits = root_position < root_capacity
    root_overflow = tl.sum((active & ~fits).to(tl.int32), axis=0) != 0
    tl.atomic_or(status, 1, mask=root_overflow)
    active_count = tl.sum(active.to(tl.int32), axis=0)
    required_position = tl.max(
        tl.where(active, root_position + 1, 0), axis=0
    )
    tl.atomic_max(required, required_position, mask=active_count != 0)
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
            KIND=ACTIVE_KIND,
            INCLUDE_TEXT=ACTIVE_KIND != DRAGON_KIND_TL,
            max_bits=max_bits,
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
            work_sums + root_position * CHANNELS_TL,
            node_sum0,
            mask=root_complete,
        )
        tl.store(
            work_sums + root_position * CHANNELS_TL + 1,
            node_sum1,
            mask=root_complete,
        )
        tl.store(
            work_sums + root_position * CHANNELS_TL + 2,
            node_sum2,
            mask=root_complete,
        )
        tl.store(
            work_square_sums + root_position * CHANNELS_TL,
            node_square0,
            mask=root_complete,
        )
        tl.store(
            work_square_sums + root_position * CHANNELS_TL + 1,
            node_square1,
            mask=root_complete,
        )
        tl.store(
            work_square_sums + root_position * CHANNELS_TL + 2,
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
        block_overflow = tl.sum(overflow.to(tl.int32), axis=0) != 0
        tl.atomic_or(status, 4, mask=block_overflow)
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
    row_capacity,
    root_capacity,
    max_bits,
    STACK_SIZE: tl.constexpr,
    scale_index,
    BLOCK: tl.constexpr,
    ACTIVE_KIND: tl.constexpr,
    row_programs,
):
    lane = tl.arange(0, BLOCK)
    index = tl.program_id(0) * BLOCK + lane
    row_count = (
        tl.load(row_offsets + scale_index + 1)
        - tl.load(row_offsets + scale_index)
    )
    terminal = row_count * CELLS * 4
    while tl.sum((index < terminal).to(tl.int32), axis=0) > 0:
        _evaluate_roots_dfs_block(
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
            index,
            CELLS=CELLS,
            row_capacity=row_capacity,
            root_capacity=root_capacity,
            max_bits=max_bits,
            STACK_SIZE=STACK_SIZE,
            scale_index=scale_index,
            BLOCK=BLOCK,
            ACTIVE_KIND=ACTIVE_KIND,
        )
        index += row_programs * BLOCK


@triton.jit
def _emit_rows_block(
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
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    work_classes,
    work_sums,
    work_square_sums,
    root_indices,
    status,
    row_local,
    CELLS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    row_capacity,
    scale_index,
    BLOCK: tl.constexpr,
    ACTIVE_KIND: tl.constexpr,
):
    row_start = tl.load(row_offsets + scale_index)
    row_count = tl.load(row_offsets + scale_index + 1) - row_start
    row_index = row_start + row_local
    live = (
        (row_local < row_count)
        & (row_index < row_capacity)
        & (tl.load(status) == 0)
    )
    document = tl.load(row_documents + row_index, mask=live, other=0)
    kind = tl.load(document_kind_ids + document, mask=live, other=0)
    artifact_id = tl.load(
        document_artifact_ids + document, mask=live, other=0
    )
    if ACTIVE_KIND == DRAGON_KIND_TL:
        live &= kind == DRAGON_KIND_TL
    else:
        live &= (
            (kind == TEXT_KIND_TL)
            & ((artifact_id & 3) == (ACTIVE_KIND - TEXT_SOLID_RENDERER_TL))
        )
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
        for channel in range(CHANNELS_TL):
            approximation = tl.load(
                work_sums + first * CHANNELS_TL + channel,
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
                work_square_sums + first * CHANNELS_TL + channel,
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
                work_sums + first * CHANNELS_TL + channel,
                mask=detail_live,
                other=0.0,
            )
            ur = tl.load(
                work_sums + ur_root * CHANNELS_TL + channel,
                mask=detail_live,
                other=0.0,
            )
            ll = tl.load(
                work_sums + ll_root * CHANNELS_TL + channel,
                mask=detail_live,
                other=0.0,
            )
            lr = tl.load(
                work_sums + lr_root * CHANNELS_TL + channel,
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
                    orientation * CHANNELS_TL * CELLS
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
        if ACTIVE_KIND == DRAGON_KIND_TL:
            colors_min = tl.full(
                row_local.shape, float("inf"), tl.float32
            )
            colors_max = tl.full(
                row_local.shape, -float("inf"), tl.float32
            )
            background_delta = tl.zeros(row_local.shape, tl.float32)
            for channel in range(CHANNELS_TL):
                for color in range(4):
                    color_value = tl.load(
                        parameter + 12 + color * 3 + channel,
                        mask=cell_live,
                        other=0.0,
                    )
                    colors_min = tl.minimum(colors_min, color_value)
                    colors_max = tl.maximum(colors_max, color_value)
                background_delta = tl.maximum(
                    background_delta,
                    tl.abs(
                        tl.load(
                            parameter + 21 + channel,
                            mask=cell_live,
                            other=0.0,
                        )
                        - tl.load(
                            parameter + 18 + channel,
                            mask=cell_live,
                            other=0.0,
                        )
                    ),
                )
            horizontal = tl.sqrt(
                width.to(tl.float32) / height.to(tl.float32)
            )
            vertical = 1.0 / horizontal
            phase_span = (
                2.0
                * horizontal
                * tl.abs(tl.load(parameter + 25, mask=cell_live, other=0.0))
                * span.to(tl.float32)
                / tl.maximum(width.to(tl.float32) - 1.0, 1.0)
                + 2.0
                * vertical
                * tl.abs(tl.load(parameter + 26, mask=cell_live, other=0.0))
                * span.to(tl.float32)
                / tl.maximum(height.to(tl.float32) - 1.0, 1.0)
            )
            background_bound = (
                0.5 * background_delta * phase_span * span.to(tl.float32)
            )
            full_bound = (colors_max - colors_min) * span.to(tl.float32)
            cell_bound = tl.where(
                same_constant,
                0.0,
                tl.where(all_background, background_bound, full_bound),
            )
        else:
            cell_bound = tl.where(
                all_background, 0.0, span.to(tl.float32)
            )
        variation = tl.maximum(
            variation,
            tl.where(cell_live, cell_bound, 0.0),
        )
    per_cell = tl.where(scale == 0, CHANNELS_TL, 3 * CHANNELS_TL)
    tl.store(row_valid_counts + row_index, valid_cells * per_cell, mask=live)
    rms = tl.load(document_rms + document, mask=live, other=0.0)
    epsilon = rms * tl.load(relative_epsilon + document, mask=live, other=0.0)
    tl.store(row_significant + row_index, (scale == 0) | (maximum > epsilon), mask=live)
    tl.store(row_variation + row_index, variation, mask=live)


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
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    work_classes,
    work_sums,
    work_square_sums,
    root_indices,
    status,
    CELLS: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    row_capacity,
    scale_index,
    BLOCK: tl.constexpr,
    ACTIVE_KIND: tl.constexpr,
    row_programs,
):
    lane = tl.arange(0, BLOCK)
    row_local = tl.program_id(0) * BLOCK + lane
    row_count = (
        tl.load(row_offsets + scale_index + 1)
        - tl.load(row_offsets + scale_index)
    )
    while tl.sum((row_local < row_count).to(tl.int32), axis=0) > 0:
        _emit_rows_block(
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
            document_artifact_ids,
            document_float_values,
            document_float_offsets,
            work_classes,
            work_sums,
            work_square_sums,
            root_indices,
            status,
            row_local,
            CELLS=CELLS,
            ROW_WIDTH=ROW_WIDTH,
            row_capacity=row_capacity,
            scale_index=scale_index,
            BLOCK=BLOCK,
            ACTIVE_KIND=ACTIVE_KIND,
        )
        row_local += row_programs * BLOCK


@triton.jit
def _finalize_rms_kernel(
    row_offsets,
    row_scales,
    document_square_sums,
    image_sizes,
    document_rms,
    status,
    documents,
    row_capacity,
    scale,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row_start = tl.load(row_offsets + scale)
    row_count = tl.load(row_offsets + scale + 1) - row_start
    healthy = tl.load(status) == 0
    first_scale = tl.load(
        row_scales + row_start,
        mask=healthy & (row_count > 0) & (row_start < row_capacity),
        other=-1,
    )
    live = (
        (document < documents)
        & (first_scale == 0)
        & healthy
    )
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    square_sum = tl.load(document_square_sums + document, mask=live, other=0.0)
    tl.store(
        document_rms + document,
        tl.sqrt(
            square_sum / (height * width * CHANNELS_TL).to(tl.float32)
        ),
        mask=live,
    )


@triton.jit
def _resolved_region_variation_bound(
    parameter,
    resolved_class,
    size,
    height,
    width,
    active,
    ACTIVE_KIND: tl.constexpr,
):
    bound = tl.zeros(size.shape, tl.float32)
    if (
        ACTIVE_KIND == DRAGON_KIND_TL
        or ACTIVE_KIND == TEXT_DRAGON_RENDERER_TL
    ):
        color_delta = tl.zeros(size.shape, tl.float32)
        for channel in range(CHANNELS_TL):
            color_delta = tl.maximum(
                color_delta,
                tl.abs(
                    tl.load(parameter + 21 + channel, mask=active, other=0.0)
                    - tl.load(
                        parameter + 18 + channel, mask=active, other=0.0
                    )
                ),
            )
        horizontal = tl.sqrt(width.to(tl.float32) / height.to(tl.float32))
        vertical = 1.0 / horizontal
        phase_span = (
            2.0
            * horizontal
            * tl.abs(tl.load(parameter + 25, mask=active, other=0.0))
            * size.to(tl.float32)
            / tl.maximum(width.to(tl.float32) - 1.0, 1.0)
            + 2.0
            * vertical
            * tl.abs(tl.load(parameter + 26, mask=active, other=0.0))
            * size.to(tl.float32)
            / tl.maximum(height.to(tl.float32) - 1.0, 1.0)
        )
        bound = tl.where(
            (resolved_class >= 1) & (resolved_class <= 3),
            0.5 * color_delta * phase_span * size.to(tl.float32),
            0.0,
        )
    return bound


@triton.jit(
    do_not_specialize=[
        "region_capacity",
        "maximum_root_cells",
        "documents",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["region_capacity"],
)
def _produce_sparse_regions_kernel(
    document_kind_ids,
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    document_integer_values,
    document_integer_offsets,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    image_sizes,
    levels,
    relative_epsilon,
    document_rms,
    document_energy,
    region_document_ids,
    region_rows,
    region_columns,
    region_sizes,
    region_sums,
    region_count,
    required_capacity,
    status,
    region_capacity,
    maximum_root_cells,
    documents,
    maximum_morton_bit_count,
    STACK_SIZE: tl.constexpr,
    ACTIVE_KIND: tl.constexpr,
    ENERGY_PASS: tl.constexpr,
    INCLUDE_TEXT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    root_index = (tl.program_id(0) * BLOCK + lane).to(tl.int64)
    root_lane_stride = (tl.num_programs(0) * BLOCK).to(tl.int64)
    root_count = documents.to(tl.int64) * maximum_root_cells.to(tl.int64)
    root_rank_stride = maximum_root_cells.to(tl.int64)
    document = tl.zeros(lane.shape, tl.int64)
    kind = tl.zeros(lane.shape, tl.int64)
    artifact_id = tl.zeros(lane.shape, tl.int64)
    height = tl.full(lane.shape, 1, tl.int64)
    width = tl.full(lane.shape, 1, tl.int64)
    level = tl.zeros(lane.shape, tl.int64)
    float_offset = tl.zeros(lane.shape, tl.int64)
    integer_offset = tl.zeros(lane.shape, tl.int64)
    stack_slots = tl.arange(0, STACK_SIZE)[None, :]
    top_stack = tl.zeros((BLOCK, STACK_SIZE), tl.int64)
    left_stack = tl.zeros((BLOCK, STACK_SIZE), tl.int64)
    size_stack = tl.full((BLOCK, STACK_SIZE), 1, tl.int64)
    child_stack = tl.zeros((BLOCK, STACK_SIZE), tl.int32)
    stack_pointer = tl.zeros((BLOCK,), tl.int32)
    active = tl.zeros(lane.shape, tl.int1)
    remaining = root_index < root_count
    while tl.sum((active | remaining).to(tl.int32), axis=0) > 0:
        acquire = ~active & remaining
        next_document = root_index // root_rank_stride
        next_root_rank = root_index - next_document * root_rank_stride
        next_document_live = acquire & (next_document < documents)
        next_kind = tl.load(
            document_kind_ids + next_document,
            mask=next_document_live,
            other=0,
        )
        next_artifact_id = tl.load(
            document_artifact_ids + next_document,
            mask=next_document_live,
            other=0,
        )
        if ACTIVE_KIND == MIXED_RENDERER_TL:
            next_document_live &= (
                (next_kind == DRAGON_KIND_TL)
                | (next_kind == TEXT_KIND_TL)
            )
        elif ACTIVE_KIND == DRAGON_KIND_TL:
            next_document_live &= next_kind == DRAGON_KIND_TL
        else:
            next_document_live &= (
                (next_kind == TEXT_KIND_TL)
                & (
                    (next_artifact_id & 3)
                    == (ACTIVE_KIND - TEXT_SOLID_RENDERER_TL)
                )
            )
        next_height = tl.load(
            image_sizes + next_document * 2,
            mask=next_document_live,
            other=1,
        )
        next_width = tl.load(
            image_sizes + next_document * 2 + 1,
            mask=next_document_live,
            other=1,
        )
        next_level = tl.load(
            levels + next_document,
            mask=next_document_live,
            other=0,
        )
        next_root_size = 1 << next_level
        next_shape_height = (
            next_height + next_root_size - 1
        ) // next_root_size
        next_shape_width = (
            next_width + next_root_size - 1
        ) // next_root_size
        root_live = next_document_live & (
            next_root_rank < next_shape_height * next_shape_width
        )
        next_root_row, next_root_column = _morton_coordinates(
            next_root_rank,
            next_shape_height,
            next_shape_width,
            maximum_morton_bit_count,
        )
        next_root_top = next_root_row * next_root_size
        next_root_left = next_root_column * next_root_size
        next_float_offset = tl.load(
            document_float_offsets + next_document,
            mask=root_live,
            other=0,
        )
        next_integer_offset = tl.load(
            document_integer_offsets + next_document,
            mask=root_live,
            other=0,
        )
        document = tl.where(acquire, next_document, document)
        kind = tl.where(acquire, next_kind, kind)
        artifact_id = tl.where(acquire, next_artifact_id, artifact_id)
        height = tl.where(acquire, next_height, height)
        width = tl.where(acquire, next_width, width)
        level = tl.where(acquire, next_level, level)
        float_offset = tl.where(acquire, next_float_offset, float_offset)
        integer_offset = tl.where(
            acquire, next_integer_offset, integer_offset
        )
        stack_pointer = tl.where(acquire, 0, stack_pointer)
        top_stack = _stack_write(
            top_stack,
            stack_pointer,
            stack_slots,
            next_root_top,
            root_live,
        )
        left_stack = _stack_write(
            left_stack,
            stack_pointer,
            stack_slots,
            next_root_left,
            root_live,
        )
        size_stack = _stack_write(
            size_stack,
            stack_pointer,
            stack_slots,
            next_root_size,
            root_live,
        )
        child_stack = _stack_write(
            child_stack,
            stack_pointer,
            stack_slots,
            tl.zeros(lane.shape, tl.int32),
            root_live,
        )
        active |= root_live
        skipped = acquire & ~root_live
        root_index = tl.where(
            skipped, root_index + root_lane_stride, root_index
        )
        parameter = document_float_values + float_offset
        integer_parameter = document_integer_values + integer_offset
        top = _stack_read(top_stack, stack_pointer, stack_slots)
        left = _stack_read(left_stack, stack_pointer, stack_slots)
        size = _stack_read(size_stack, stack_pointer, stack_slots)
        child = _stack_read(child_stack, stack_pointer, stack_slots)
        entering = active & (child == 0)
        renderer_kind = tl.full(top.shape, ACTIVE_KIND, tl.int32)
        if ACTIVE_KIND == MIXED_RENDERER_TL:
            renderer_kind = tl.where(
                kind == DRAGON_KIND_TL,
                DRAGON_KIND_TL,
                TEXT_SOLID_RENDERER_TL + (artifact_id & 3),
            )
            (
                resolved,
                resolved_class,
                sum0,
                sum1,
                sum2,
                square0,
                square1,
                square2,
            ) = _evaluate_mixed_field_node(
                renderer_kind,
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
                maximum_morton_bit_count,
                INCLUDE_TEXT=INCLUDE_TEXT,
            )
            variation = _resolved_region_variation_bound(
                parameter,
                resolved_class,
                size,
                height,
                width,
                entering,
                ACTIVE_KIND=DRAGON_KIND_TL,
            )
            variation = tl.where(
                (renderer_kind == DRAGON_KIND_TL)
                | (renderer_kind == TEXT_DRAGON_RENDERER_TL),
                variation,
                0.0,
            )
        else:
            (
                resolved,
                resolved_class,
                sum0,
                sum1,
                sum2,
                square0,
                square1,
                square2,
            ) = _evaluate_field_node(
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
                KIND=ACTIVE_KIND,
                INCLUDE_TEXT=INCLUDE_TEXT,
                max_bits=maximum_morton_bit_count,
            )
            variation = _resolved_region_variation_bound(
                parameter,
                resolved_class,
                size,
                height,
                width,
                entering,
                ACTIVE_KIND=ACTIVE_KIND,
            )
        residual_renderer = (
            (renderer_kind == DRAGON_KIND_TL)
            | (renderer_kind == TEXT_DRAGON_RENDERER_TL)
        )
        (
            background_area,
            background_sine_sum,
            background_sine_square,
        ) = _background_phase_moments(
            parameter, top, left, size, height, width
        )
        background_sum0, background_square0 = _background_channel_sums(
            parameter,
            background_area,
            background_sine_sum,
            background_sine_square,
            0,
        )
        background_sum1, background_square1 = _background_channel_sums(
            parameter,
            background_area,
            background_sine_sum,
            background_sine_square,
            1,
        )
        background_sum2, background_square2 = _background_channel_sums(
            parameter,
            background_area,
            background_sine_sum,
            background_sine_square,
            2,
        )
        sum0 = tl.where(residual_renderer, sum0 - background_sum0, sum0)
        sum1 = tl.where(residual_renderer, sum1 - background_sum1, sum1)
        sum2 = tl.where(residual_renderer, sum2 - background_sum2, sum2)
        square0 = tl.where(
            residual_renderer, square0 - background_square0, square0
        )
        square1 = tl.where(
            residual_renderer, square1 - background_square1, square1
        )
        square2 = tl.where(
            residual_renderer, square2 - background_square2, square2
        )
        variation = tl.where(
            residual_renderer & (resolved_class == 1), 0.0, variation
        )
        threshold = (
            tl.load(document_rms + document, mask=entering, other=0.0)
            * tl.load(relative_epsilon + document, mask=entering, other=0.0)
        )
        if ENERGY_PASS:
            terminal = entering & resolved
        else:
            terminal = entering & resolved & (
                (size == 1) | (variation <= threshold)
            )
        if ENERGY_PASS:
            tl.atomic_add(
                document_energy + document,
                square0 + square1 + square2,
                mask=terminal,
            )
        else:
            emit = terminal & (resolved_class != 5) & (
                (sum0 != 0.0) | (sum1 != 0.0) | (sum2 != 0.0)
            )
            prefix = tl.cumsum(emit.to(tl.int32), axis=0) - emit.to(tl.int32)
            emit_count = tl.sum(emit.to(tl.int32), axis=0)
            emit_base = tl.atomic_add(
                region_count, emit_count, mask=emit_count != 0
            )
            output = emit_base + prefix
            stored = emit & (output < region_capacity)
            tl.store(region_document_ids + output, document, mask=stored)
            tl.store(region_rows + output, top, mask=stored)
            tl.store(region_columns + output, left, mask=stored)
            tl.store(region_sizes + output, size, mask=stored)
            tl.store(region_sums + output * 3, sum0, mask=stored)
            tl.store(region_sums + output * 3 + 1, sum1, mask=stored)
            tl.store(region_sums + output * 3 + 2, sum2, mask=stored)
            tl.atomic_max(
                required_capacity,
                emit_base + emit_count,
                mask=emit_count != 0,
            )
            tl.atomic_or(
                status,
                1,
                mask=tl.sum((emit & ~stored).to(tl.int32), axis=0) != 0,
            )
        at_root = stack_pointer == 0
        terminal_root = terminal & at_root
        active &= ~terminal_root
        stack_pointer = tl.where(
            terminal & ~at_root, stack_pointer - 1, stack_pointer
        )
        child = _stack_read(child_stack, stack_pointer, stack_slots)
        completed_branch = active & ~terminal & (child == 4)
        completed_root = completed_branch & (stack_pointer == 0)
        active &= ~completed_root
        stack_pointer = tl.where(
            completed_branch & ~completed_root,
            stack_pointer - 1,
            stack_pointer,
        )
        child = _stack_read(child_stack, stack_pointer, stack_slots)
        split = active & ~terminal & ~completed_branch & (child < 4)
        overflow = split & (stack_pointer + 1 >= STACK_SIZE)
        tl.atomic_or(
            status,
            4,
            mask=tl.sum(overflow.to(tl.int32), axis=0) != 0,
        )
        split &= ~overflow
        active &= ~overflow
        child_stack = _stack_write(
            child_stack,
            stack_pointer,
            stack_slots,
            child + 1,
            split,
        )
        finished = terminal_root | completed_root | overflow
        root_index = tl.where(
            finished, root_index + root_lane_stride, root_index
        )
        remaining = root_index < root_count
        child_size = size // 2
        child_top = top + ((child & 2) != 0).to(tl.int64) * child_size
        child_left = left + ((child & 1) != 0).to(tl.int64) * child_size
        stack_pointer = tl.where(split, stack_pointer + 1, stack_pointer)
        top_stack = _stack_write(
            top_stack, stack_pointer, stack_slots, child_top, split
        )
        left_stack = _stack_write(
            left_stack, stack_pointer, stack_slots, child_left, split
        )
        size_stack = _stack_write(
            size_stack, stack_pointer, stack_slots, child_size, split
        )
        child_stack = _stack_write(
            child_stack,
            stack_pointer,
            stack_slots,
            tl.zeros(child.shape, tl.int32),
            split,
        )


@triton.jit
def _is_dragon_background_renderer(kind, artifact_id):
    return (kind == DRAGON_KIND_TL) | (
        (kind == TEXT_KIND_TL)
        & ((artifact_id & 3) == (TEXT_DRAGON_RENDERER_TL - TEXT_SOLID_RENDERER_TL))
    )


@triton.jit(
    do_not_specialize=[
        "output_capacity",
        "maximum_root_cells",
        "documents",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["output_capacity"],
)
def _initialize_dragon_background_kernel(
    document_kind_ids,
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    image_sizes,
    levels,
    document_energy,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_values,
    output_count,
    required_capacity,
    status,
    output_capacity,
    maximum_root_cells,
    documents,
    maximum_morton_bit_count,
    CELLS_PER_BRICK: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    logical = (
        tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ).to(tl.int64)
    terminal = documents * maximum_root_cells
    active = logical < terminal
    document = logical // maximum_root_cells
    rank = logical - document * maximum_root_cells
    kind = tl.load(document_kind_ids + document, mask=active, other=0)
    artifact_id = tl.load(
        document_artifact_ids + document, mask=active, other=0
    )
    live = active & _is_dragon_background_renderer(kind, artifact_id)
    level = tl.load(levels + document, mask=live, other=0)
    span = 1 << level
    height = tl.load(image_sizes + document * 2, mask=live, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
    shape_height = (height + span - 1) // span
    shape_width = (width + span - 1) // span
    live &= rank < shape_height * shape_width
    cell_row, cell_column = _morton_coordinates(
        rank, shape_height, shape_width, maximum_morton_bit_count
    )
    top = cell_row * span
    left = cell_column * span
    offset = tl.load(document_float_offsets + document, mask=live, other=0)
    parameter = document_float_values + offset
    area, sine_sum, sine_square = _background_phase_moments(
        parameter, top, left, span, height, width
    )
    brick = rank // CELLS_PER_BRICK
    cell = rank - brick * CELLS_PER_BRICK
    output, stored, created = find_or_insert_sparse_coefficient_key(
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        document,
        tl.zeros(document.shape, tl.int64),
        brick,
        live,
        output_capacity,
    )
    inverse_span = 1.0 / span.to(tl.float32)
    for channel in range(CHANNELS_TL):
        value_sum, square_sum = _background_channel_sums(
            parameter, area, sine_sum, sine_square, channel
        )
        value = value_sum * inverse_span
        tl.atomic_add(
            output_values
            + output * ROW_WIDTH
            + channel * CELLS_PER_BRICK
            + cell,
            value,
            mask=stored,
        )
        tl.atomic_add(document_energy + document, square_sum, mask=live)
    created_count = tl.sum(created.to(tl.int32), axis=0)
    logical_base = tl.atomic_add(
        output_count, created_count, mask=created_count != 0
    )
    tl.atomic_max(
        required_capacity,
        logical_base + created_count,
        mask=created_count != 0,
    )
    failed = live & ~stored
    tl.atomic_max(
        required_capacity,
        output_capacity * 2,
        mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
    )
    tl.atomic_or(
        status,
        16,
        mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
    )


@triton.jit
def _count_dragon_background_detail_cells_kernel(
    document_kind_ids,
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    image_sizes,
    levels,
    relative_epsilon,
    document_rms,
    counts,
    documents,
    scale_capacity,
    BLOCK: tl.constexpr,
):
    group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    groups = documents * scale_capacity
    live = group < groups
    scale = group // documents
    document = group - scale * documents
    kind = tl.load(document_kind_ids + document, mask=live, other=0)
    artifact_id = tl.load(
        document_artifact_ids + document, mask=live, other=0
    )
    level = tl.load(levels + document, mask=live, other=-1)
    detail = (
        live
        & (scale > 0)
        & (scale < scale_capacity)
        & (scale <= level)
        & _is_dragon_background_renderer(kind, artifact_id)
    )
    span = 1 << tl.maximum(level - scale + 1, 0)
    half = span >> 1
    height = tl.load(image_sizes + document * 2, mask=detail, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=detail, other=1)
    offset = tl.load(document_float_offsets + document, mask=detail, other=0)
    parameter = document_float_values + offset
    color_delta = tl.zeros(group.shape, tl.float32)
    for channel in range(CHANNELS_TL):
        color_delta = tl.maximum(
            color_delta,
            tl.abs(
                tl.load(parameter + 21 + channel, mask=detail, other=0.0)
                - tl.load(parameter + 18 + channel, mask=detail, other=0.0)
            ),
        )
    horizontal = tl.sqrt(width.to(tl.float32) / height.to(tl.float32))
    vertical = 1.0 / horizontal
    phase_span = (
        2.0
        * horizontal
        * tl.abs(tl.load(parameter + 25, mask=detail, other=0.0))
        * half.to(tl.float32)
        / tl.maximum(width.to(tl.float32) - 1.0, 1.0)
        + 2.0
        * vertical
        * tl.abs(tl.load(parameter + 26, mask=detail, other=0.0))
        * half.to(tl.float32)
        / tl.maximum(height.to(tl.float32) - 1.0, 1.0)
    )
    bound = 0.5 * color_delta * phase_span * half.to(tl.float32)
    threshold = (
        tl.load(document_rms + document, mask=detail, other=0.0)
        * tl.load(relative_epsilon + document, mask=detail, other=0.0)
    )
    admitted = detail & (bound > threshold)
    shape_height = (height + span - 1) // span
    shape_width = (width + span - 1) // span
    tl.store(
        counts + group,
        tl.where(admitted, shape_height * shape_width, 0),
        mask=live,
    )


@triton.jit(
    do_not_specialize=[
        "output_capacity",
        "groups",
        "documents",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["output_capacity"],
)
def _emit_dragon_background_detail_kernel(
    document_float_values,
    document_float_offsets,
    image_sizes,
    levels,
    group_prefix,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_values,
    output_count,
    required_capacity,
    status,
    output_capacity,
    groups,
    documents,
    maximum_morton_bit_count,
    CELLS_PER_BRICK: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    logical = (
        tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ).to(tl.int64)
    stride = tl.num_programs(0) * BLOCK
    total = tl.load(group_prefix + groups - 1)
    active = logical < total
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        low = tl.zeros(logical.shape, tl.int64)
        high = tl.full(logical.shape, groups, tl.int64)
        while tl.sum((low < high).to(tl.int32), axis=0) > 0:
            middle = (low + high) // 2
            stop = tl.load(group_prefix + middle, mask=active, other=total)
            before = logical < stop
            low = tl.where(before, low, middle + 1)
            high = tl.where(before, middle, high)
        group = low
        scale = group // documents
        document = group - scale * documents
        start = tl.load(
            group_prefix + group - 1,
            mask=active & (group > 0),
            other=0,
        )
        rank = logical - start
        level = tl.load(levels + document, mask=active, other=0)
        span = 1 << tl.maximum(level - scale + 1, 0)
        half = span >> 1
        height = tl.load(image_sizes + document * 2, mask=active, other=1)
        width = tl.load(image_sizes + document * 2 + 1, mask=active, other=1)
        shape_height = (height + span - 1) // span
        shape_width = (width + span - 1) // span
        live = active & (group < groups) & (rank < shape_height * shape_width)
        cell_row, cell_column = _morton_coordinates(
            rank, shape_height, shape_width, maximum_morton_bit_count
        )
        top = cell_row * span
        left = cell_column * span
        offset = tl.load(document_float_offsets + document, mask=live, other=0)
        parameter = document_float_values + offset
        ul_area, ul_sine, ul_square = _background_phase_moments(
            parameter, top, left, half, height, width
        )
        ur_area, ur_sine, ur_square = _background_phase_moments(
            parameter, top, left + half, half, height, width
        )
        ll_area, ll_sine, ll_square = _background_phase_moments(
            parameter, top + half, left, half, height, width
        )
        lr_area, lr_sine, lr_square = _background_phase_moments(
            parameter, top + half, left + half, half, height, width
        )
        brick = rank // CELLS_PER_BRICK
        cell = rank - brick * CELLS_PER_BRICK
        output, stored, created = find_or_insert_sparse_coefficient_key(
            output_document_ids,
            output_scale_ids,
            output_ordinals,
            document,
            scale,
            brick,
            live,
            output_capacity,
        )
        inverse_span = 1.0 / span.to(tl.float32)
        for channel in range(CHANNELS_TL):
            ul, _ = _background_channel_sums(
                parameter, ul_area, ul_sine, ul_square, channel
            )
            ur, _ = _background_channel_sums(
                parameter, ur_area, ur_sine, ur_square, channel
            )
            ll, _ = _background_channel_sums(
                parameter, ll_area, ll_sine, ll_square, channel
            )
            lr, _ = _background_channel_sums(
                parameter, lr_area, lr_sine, lr_square, channel
            )
            values0 = (ul - ur + ll - lr) * inverse_span
            values1 = (ul + ur - ll - lr) * inverse_span
            values2 = (ul - ur - ll + lr) * inverse_span
            for orientation in range(3):
                value = tl.where(
                    orientation == 0,
                    values0,
                    tl.where(orientation == 1, values1, values2),
                )
                column = (
                    orientation * CHANNELS_TL * CELLS_PER_BRICK
                    + channel * CELLS_PER_BRICK
                    + cell
                )
                tl.atomic_add(
                    output_values + output * ROW_WIDTH + column,
                    value,
                    mask=stored & (value != 0.0),
                )
        created_count = tl.sum(created.to(tl.int32), axis=0)
        logical_base = tl.atomic_add(
            output_count, created_count, mask=created_count != 0
        )
        tl.atomic_max(
            required_capacity,
            logical_base + created_count,
            mask=created_count != 0,
        )
        failed = live & ~stored
        tl.atomic_max(
            required_capacity,
            output_capacity * 2,
            mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
        )
        tl.atomic_or(
            status,
            16,
            mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
        )
        logical += stride
        active = logical < total


@triton.jit(
    do_not_specialize=[
        "active_slot_capacity",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["active_slot_capacity"],
)
def _scatter_text_overlay_hash_kernel(
    image_sizes,
    point_document_ids,
    point_rows,
    point_columns,
    active_slots,
    active_slot_count,
    active_slot_capacity,
    point_values,
    levels,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_values,
    output_count,
    required_capacity,
    status,
    scale_capacity,
    output_capacity,
    documents,
    maximum_morton_bit_count,
    CELLS_PER_BRICK: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    logical = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    stride = tl.num_programs(0) * BLOCK
    scale = tl.program_id(1)
    logical_count = tl.minimum(
        tl.load(active_slot_count), active_slot_capacity
    )
    active = logical < logical_count
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        point = tl.load(active_slots + logical, mask=active, other=0)
        document_tag = tl.load(
            point_document_ids + point, mask=active, other=0
        )
        document = document_tag & 0xFFFFFFFF
        live = active & (document >= 0) & (document < documents)
        row = tl.load(point_rows + point, mask=live, other=0)
        column = tl.load(point_columns + point, mask=live, other=0)
        height = tl.load(image_sizes + document * 2, mask=live, other=1)
        width = tl.load(
            image_sizes + document * 2 + 1, mask=live, other=1
        )
        delta0 = tl.load(point_values + point * 3, mask=live, other=0.0)
        delta1 = tl.load(point_values + point * 3 + 1, mask=live, other=0.0)
        delta2 = tl.load(point_values + point * 3 + 2, mask=live, other=0.0)
        level = tl.load(levels + document, mask=live, other=-1)
        coefficient_live = live & (scale < scale_capacity) & (scale <= level)
        exponent = tl.where(scale <= 1, level, level - scale + 1)
        span = 1 << tl.maximum(exponent, 0)
        shape_height = (height + span - 1) // span
        shape_width = (width + span - 1) // span
        cell_row = row // span
        cell_column = column // span
        cell_rank = compact_rectangular_morton_rank(
            cell_row,
            cell_column,
            shape_height,
            shape_width,
            maximum_morton_bit_count,
        )
        brick = cell_rank // CELLS_PER_BRICK
        cell = cell_rank - brick * CELLS_PER_BRICK
        output, stored, created = find_or_insert_sparse_coefficient_key(
            output_document_ids,
            output_scale_ids,
            output_ordinals,
            document,
            scale,
            brick,
            coefficient_live,
            output_capacity,
        )
        inverse_span = 1.0 / span.to(tl.float32)
        half = span >> 1
        column_sign = tl.where((column % span) < half, 1.0, -1.0)
        row_sign = tl.where((row % span) < half, 1.0, -1.0)
        for channel in range(CHANNELS_TL):
            delta = tl.where(
                channel == 0,
                delta0,
                tl.where(channel == 1, delta1, delta2),
            ) * inverse_span
            approximation_column = channel * CELLS_PER_BRICK + cell
            tl.atomic_add(
                output_values + output * ROW_WIDTH + approximation_column,
                delta,
                mask=stored & (scale == 0) & (delta != 0.0),
            )
            for orientation in range(3):
                detail_column = (
                    orientation * CHANNELS_TL * CELLS_PER_BRICK
                    + channel * CELLS_PER_BRICK
                    + cell
                )
                sign = tl.where(
                    orientation == 0,
                    column_sign,
                    tl.where(
                        orientation == 1,
                        row_sign,
                        row_sign * column_sign,
                    ),
                )
                detail = delta * sign
                tl.atomic_add(
                    output_values + output * ROW_WIDTH + detail_column,
                    detail,
                    mask=stored & (scale != 0) & (detail != 0.0),
                )
        created_count = tl.sum(created.to(tl.int32), axis=0)
        logical_base = tl.atomic_add(
            output_count, created_count, mask=created_count != 0
        )
        tl.atomic_max(
            required_capacity,
            logical_base + created_count,
            mask=created_count != 0,
        )
        failed = coefficient_live & ~stored
        tl.atomic_max(
            required_capacity,
            output_capacity * 2,
            mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
        )
        tl.atomic_or(
            status,
            16,
            mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
        )
        logical += stride
        active = logical < logical_count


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


def _launch_sparse_region_pass(
    document_kind_ids,
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    document_integer_values,
    document_integer_offsets,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    image_sizes,
    levels,
    relative_epsilon,
    document_rms,
    document_energy,
    region_document_ids,
    region_rows,
    region_columns,
    region_sizes,
    region_sums,
    region_count,
    required_capacity,
    status,
    *,
    maximum_root_cells: int,
    maximum_morton_bit_count: int,
    energy_pass: bool,
    include_text: bool,
) -> None:
    """Launch independent renderer algebras over one packed relation."""

    documents = image_sizes.shape[0]
    # A (document, root-cell) traversal has no dependency on another root.
    # Keep a bounded resident grid and let every lane immediately advance to
    # its next strided root when its current DFS completes.  This preserves a
    # static launch geometry while preventing short roots from idling behind
    # the longest root assigned to their warp.
    block = 32
    programs = min(
        512,
        triton.cdiv(documents * maximum_root_cells, block),
    )
    operands = (
        document_kind_ids,
        document_artifact_ids,
        document_float_values,
        document_float_offsets,
        document_integer_values,
        document_integer_offsets,
        artifact_float_values,
        artifact_integer_values,
        descriptors,
        image_sizes,
        levels,
        relative_epsilon,
        document_rms,
        document_energy,
        region_document_ids,
        region_rows,
        region_columns,
        region_sizes,
        region_sums,
        region_count,
        required_capacity,
        status,
        region_document_ids.shape[0],
        maximum_root_cells,
        documents,
        maximum_morton_bit_count,
    )
    options = {
        "STACK_SIZE": FIELD_STACK_SIZE,
        "ENERGY_PASS": energy_pass,
        "INCLUDE_TEXT": include_text,
        "BLOCK": block,
        "num_warps": 1,
    }
    _produce_sparse_regions_kernel[(programs,)](
        *operands, ACTIVE_KIND=DRAGON_KIND, **options
    )
    _produce_sparse_regions_kernel[(programs,)](
        *operands, ACTIVE_KIND=TEXT_SOLID_RENDERER, **options
    )
    _produce_sparse_regions_kernel[(programs,)](
        *operands, ACTIVE_KIND=TEXT_CHECKERBOARD_RENDERER, **options
    )
    _produce_sparse_regions_kernel[(programs,)](
        *operands, ACTIVE_KIND=TEXT_DRAGON_RENDERER, **options
    )


def prepare_sparse_analytic_overlay(
    document_kind_ids: torch.Tensor,
    document_artifact_ids: torch.Tensor,
    document_float_values: torch.Tensor,
    document_float_offsets: torch.Tensor,
    document_integer_values: torch.Tensor,
    document_integer_offsets: torch.Tensor,
    artifact_float_values: torch.Tensor,
    artifact_integer_values: torch.Tensor,
    descriptors: torch.Tensor,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    relative_epsilon: torch.Tensor,
    document_energy: torch.Tensor,
    document_rms: torch.Tensor,
    region_document_ids: torch.Tensor,
    region_rows: torch.Tensor,
    region_columns: torch.Tensor,
    region_sizes: torch.Tensor,
    region_sums: torch.Tensor,
    region_count: torch.Tensor,
    text_hash_epoch: torch.Tensor,
    text_glyph_counts: torch.Tensor,
    text_glyph_offsets: torch.Tensor,
    output_document_ids: torch.Tensor,
    output_scale_ids: torch.Tensor,
    output_ordinals: torch.Tensor,
    output_values: torch.Tensor,
    output_count: torch.Tensor,
    group_counts: torch.Tensor,
    group_prefix: torch.Tensor,
    required_work_capacity: torch.Tensor,
    required_row_capacity: torch.Tensor,
    status: torch.Tensor,
    *,
    scale_capacity: int,
    cells_per_brick: int,
    maximum_root_cells: int,
    maximum_morton_bit_count: int,
    contains_text: bool,
) -> None:
    """Prepare exact background energy and a device-resident text delta hash."""

    documents = image_sizes.shape[0]
    document_energy.zero_()
    _initialize_dragon_background_kernel[
        (triton.cdiv(documents * maximum_root_cells, 128),)
    ](
        document_kind_ids,
        document_artifact_ids,
        document_float_values,
        document_float_offsets,
        image_sizes,
        levels,
        document_energy,
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        output_values,
        output_count,
        required_row_capacity,
        status,
        output_document_ids.shape[0],
        maximum_root_cells,
        documents,
        maximum_morton_bit_count,
        CELLS_PER_BRICK=cells_per_brick,
        ROW_WIDTH=output_values.shape[1],
        BLOCK=128,
    )
    _launch_sparse_region_pass(
        document_kind_ids,
        document_artifact_ids,
        document_float_values,
        document_float_offsets,
        document_integer_values,
        document_integer_offsets,
        artifact_float_values,
        artifact_integer_values,
        descriptors,
        image_sizes,
        levels,
        relative_epsilon,
        document_rms,
        document_energy,
        region_document_ids,
        region_rows,
        region_columns,
        region_sizes,
        region_sums,
        region_count,
        required_work_capacity,
        status,
        maximum_root_cells=maximum_root_cells,
        maximum_morton_bit_count=maximum_morton_bit_count,
        energy_pass=True,
        include_text=False,
    )
    if contains_text:
        hash_capacity = 1 << (
            (region_document_ids.shape[0] // 2).bit_length() - 1
        )
        active_slots = region_sizes[hash_capacity : 2 * hash_capacity]
        region_count.zero_()
        text_hash_epoch.add_(1)
        text_glyph_offsets[0].zero_()
        _count_text_glyphs_kernel[(triton.cdiv(documents, 128),)](
            document_kind_ids,
            document_integer_values,
            document_integer_offsets,
            text_glyph_counts,
            documents,
            BLOCK=128,
        )
        torch.cumsum(
            text_glyph_counts[:documents],
            dim=0,
            out=text_glyph_offsets[1 : documents + 1],
        )
        _expand_text_sample_hash_kernel[
            (min(2048, text_glyph_counts.shape[0] * 128),)
        ](
            document_kind_ids,
            document_integer_values,
            document_integer_offsets,
            artifact_integer_values,
            descriptors,
            image_sizes,
            region_document_ids,
            region_rows,
            region_columns,
            region_sizes[:hash_capacity],
            active_slots,
            region_count,
            text_hash_epoch,
            text_glyph_offsets,
            required_work_capacity,
            status,
            documents,
            hash_capacity,
            active_slots.shape[0],
            BLOCK=128,
            num_warps=4,
        )
        point_programs = min(128, triton.cdiv(hash_capacity, 128))
        _evaluate_text_overlay_values_kernel[(point_programs,)](
            document_artifact_ids,
            document_float_values,
            document_float_offsets,
            document_integer_values,
            document_integer_offsets,
            artifact_float_values,
            artifact_integer_values,
            descriptors,
            image_sizes,
            document_energy,
            region_document_ids,
            region_rows,
            region_columns,
            region_sizes[:hash_capacity],
            active_slots,
            region_count,
            active_slots.shape[0],
            region_sums,
            documents,
            maximum_morton_bit_count,
            BLOCK=128,
        )
        _scatter_text_overlay_hash_kernel[
            (point_programs, scale_capacity)
        ](
            image_sizes,
            region_document_ids,
            region_rows,
            region_columns,
            active_slots,
            region_count,
            active_slots.shape[0],
            region_sums,
            levels,
            output_document_ids,
            output_scale_ids,
            output_ordinals,
            output_values,
            output_count,
            required_row_capacity,
            status,
            scale_capacity,
            output_document_ids.shape[0],
            documents,
            maximum_morton_bit_count,
            CELLS_PER_BRICK=cells_per_brick,
            ROW_WIDTH=output_values.shape[1],
            BLOCK=128,
        )
    _finalize_sparse_region_rms_kernel[(triton.cdiv(documents, 128),)](
        image_sizes,
        document_energy,
        document_rms,
        documents,
        BLOCK=128,
    )
    groups = documents * scale_capacity
    _count_dragon_background_detail_cells_kernel[
        (triton.cdiv(groups, 128),)
    ](
        document_kind_ids,
        document_artifact_ids,
        document_float_values,
        document_float_offsets,
        image_sizes,
        levels,
        relative_epsilon,
        document_rms,
        group_counts,
        documents,
        scale_capacity,
        BLOCK=128,
    )
    torch.cumsum(
        group_counts[:groups], dim=0, out=group_prefix[:groups]
    )
    detail_programs = min(
        2048,
        triton.cdiv(output_document_ids.shape[0] * cells_per_brick, 128),
    )
    _emit_dragon_background_detail_kernel[(detail_programs,)](
        document_float_values,
        document_float_offsets,
        image_sizes,
        levels,
        group_prefix,
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        output_values,
        output_count,
        required_row_capacity,
        status,
        output_document_ids.shape[0],
        groups,
        documents,
        maximum_morton_bit_count,
        CELLS_PER_BRICK=cells_per_brick,
        ROW_WIDTH=output_values.shape[1],
        BLOCK=128,
    )


def emit_sparse_analytic_background_regions(
    document_kind_ids: torch.Tensor,
    document_artifact_ids: torch.Tensor,
    document_float_values: torch.Tensor,
    document_float_offsets: torch.Tensor,
    document_integer_values: torch.Tensor,
    document_integer_offsets: torch.Tensor,
    artifact_float_values: torch.Tensor,
    artifact_integer_values: torch.Tensor,
    descriptors: torch.Tensor,
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    relative_epsilon: torch.Tensor,
    document_rms: torch.Tensor,
    document_energy: torch.Tensor,
    region_document_ids: torch.Tensor,
    region_rows: torch.Tensor,
    region_columns: torch.Tensor,
    region_sizes: torch.Tensor,
    region_sums: torch.Tensor,
    region_count: torch.Tensor,
    required_capacity: torch.Tensor,
    status: torch.Tensor,
    *,
    maximum_root_cells: int,
    maximum_morton_bit_count: int,
) -> None:
    """Emit only analytic backgrounds after sparse text deltas are scattered."""

    region_count.zero_()
    _launch_sparse_region_pass(
        document_kind_ids,
        document_artifact_ids,
        document_float_values,
        document_float_offsets,
        document_integer_values,
        document_integer_offsets,
        artifact_float_values,
        artifact_integer_values,
        descriptors,
        image_sizes,
        levels,
        relative_epsilon,
        document_rms,
        document_energy,
        region_document_ids,
        region_rows,
        region_columns,
        region_sizes,
        region_sums,
        region_count,
        required_capacity,
        status,
        maximum_root_cells=maximum_root_cells,
        maximum_morton_bit_count=maximum_morton_bit_count,
        energy_pass=False,
        include_text=False,
    )


def _execute_cuda(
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
    scale_index,
    row_documents,
    row_scales,
    row_ordinals,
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
    required_work_capacity,
    status,
    work_classes,
    work_sums,
    work_square_sums,
    root_indices,
):
    block = 128
    row_capacity = row_documents.shape[0]
    work_capacity = work_sums.shape[0]
    cells = root_indices.shape[0] // (row_capacity * 4)
    row_width = row_values.shape[1]
    document_count = image_sizes.shape[0]
    _prepare_rms_kernel[(triton.cdiv(document_count, block),)](
        row_offsets,
        row_scales,
        document_square_sums,
        status,
        documents=document_count,
        row_capacity=row_capacity,
        scale=scale_index,
        BLOCK=block,
    )
    initialization_capacity = row_capacity * cells * 4
    dfs_block = 8
    dfs_programs = min(
        128, triton.cdiv(initialization_capacity, dfs_block)
    )
    emit_programs = min(128, triton.cdiv(row_capacity, block))
    for active_kind in (
        DRAGON_KIND,
        TEXT_SOLID_RENDERER,
        TEXT_CHECKERBOARD_RENDERER,
        TEXT_DRAGON_RENDERER,
    ):
        _evaluate_roots_dfs_kernel[(dfs_programs,)](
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
            row_capacity=row_capacity,
            root_capacity=work_capacity,
            max_bits=maximum_morton_bit_count,
            STACK_SIZE=FIELD_STACK_SIZE,
            scale_index=scale_index,
            BLOCK=dfs_block,
            ACTIVE_KIND=active_kind,
            row_programs=dfs_programs,
        )
    for active_kind in (
        DRAGON_KIND,
        TEXT_SOLID_RENDERER,
        TEXT_CHECKERBOARD_RENDERER,
        TEXT_DRAGON_RENDERER,
    ):
        _emit_rows_kernel[(emit_programs,)](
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
            document_artifact_ids,
            document_float_values,
            document_float_offsets,
            work_classes,
            work_sums,
            work_square_sums,
            root_indices,
            status,
            CELLS=cells,
            ROW_WIDTH=row_width,
            row_capacity=row_capacity,
            scale_index=scale_index,
            BLOCK=block,
            ACTIVE_KIND=active_kind,
            row_programs=emit_programs,
        )
    _finalize_rms_kernel[(triton.cdiv(document_count, block),)](
        row_offsets,
        row_scales,
        document_square_sums,
        image_sizes,
        document_rms,
        status,
        documents=document_count,
        row_capacity=row_capacity,
        scale=scale_index,
        BLOCK=block,
    )


__all__ = [
    "emit_sparse_analytic_background_regions",
    "prepare_sparse_analytic_overlay",
]
