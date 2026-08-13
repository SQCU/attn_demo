"""Compact glyph-program renderer shared by CPU and CUDA data engines.

The renderer writes positioned glyph records, never expanded pixels. Image
edge length therefore does not affect storage; text length is the only
variable-size operand.
"""

import torch
import triton
import triton.language as tl

from src.data.sparse_dataset_renderer import SparseRendererBinding


HEADER_WIDTH = 8
GLYPH_WIDTH = 3
DESCRIPTOR_WIDTH = 24
HEADER_WIDTH_TL = tl.constexpr(HEADER_WIDTH)
GLYPH_WIDTH_TL = tl.constexpr(GLYPH_WIDTH)


@triton.jit
def _mix64(value):
    additive = tl.full(value.shape, -7046029254386353131, tl.int64).to(tl.uint64)
    multiplier_a = tl.full(value.shape, -4658895280553007687, tl.int64).to(tl.uint64)
    multiplier_b = tl.full(value.shape, -7723592293110705685, tl.int64).to(tl.uint64)
    value += additive
    value = ((value ^ (value >> 30)) * multiplier_a)
    value = ((value ^ (value >> 27)) * multiplier_b)
    return value ^ (value >> 31)


@triton.jit
def _draw(identity, seed, stream):
    stride = tl.full(identity.shape, -3335678366873096957, tl.int64).to(tl.uint64)
    return _mix64(identity ^ seed ^ (stream.to(tl.uint64) * stride))


@triton.jit
def _insert_sparse_node(
    table,
    top,
    left,
    packed_alpha,
    active,
    capacity: tl.constexpr,
):
    key = (top.to(tl.uint64) << 30) | left.to(tl.uint64)
    key += 1
    stored_key = key.to(tl.int64, bitcast=True)
    slot = (_mix64(key) & (capacity - 1)).to(tl.int64)
    probe = tl.zeros(top.shape, tl.int64)
    matched = tl.zeros(top.shape, tl.int1)
    searching = active
    entry = table + slot * 2
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        entry = table + slot * 2
        cas_pointer = tl.where(searching, entry, table)
        compare_key = tl.where(
            searching,
            tl.zeros(top.shape, tl.int64),
            tl.full(top.shape, -1, tl.int64),
        )
        prior_key = tl.atomic_cas(cas_pointer, compare_key, stored_key)
        same = searching & ((prior_key == 0) | (prior_key == stored_key))
        matched |= same
        collision = searching & ~same
        probe += collision.to(tl.int64)
        slot = tl.where(collision, (slot + 1) & (capacity - 1), slot)
        searching = active & ~matched & (probe < capacity)
    updating = matched & (packed_alpha != 0)
    old = tl.load(entry + 1, mask=updating, other=0).to(tl.int64)
    while tl.sum(updating.to(tl.int32), axis=0) > 0:
        new = old
        for channel in range(3):
            incoming = (packed_alpha >> (channel * 8)) & 255
            prior = (old >> (channel * 8)) & 255
            combined = 255 - ((255 - prior) * (255 - incoming) + 127) // 255
            new = (new & ~(255 << (channel * 8))) | (combined << (channel * 8))
        cas_pointer = tl.where(updating, entry + 1, table + 1)
        compare_alpha = tl.where(updating, old, tl.full(old.shape, -1, tl.int64))
        observed = tl.atomic_cas(cas_pointer, compare_alpha, new)
        succeeded = observed == old
        old = observed
        updating &= ~succeeded
    return active & ~matched


@triton.jit
def _clear_hash_kernel(values, entries: tl.constexpr, stride: tl.constexpr, hash_offset: tl.constexpr, hash_capacity: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    live = index < entries
    document = index // hash_capacity
    slot = index - document * hash_capacity
    entry = values + document * stride + hash_offset + slot * 2
    tl.store(entry, 0, mask=live)
    tl.store(entry + 1, 0, mask=live)


@triton.jit(
    do_not_specialize=["output_capacity"],
    do_not_specialize_on_alignment=["output_capacity"],
)
def _extract_sparse_leaves_kernel(
    kind_ids,
    document_integers,
    output_document_ids,
    output_rows,
    output_columns,
    output_count,
    status,
    output_capacity,
    documents: tl.constexpr,
    stride: tl.constexpr,
    hash_offset: tl.constexpr,
    hash_capacity: tl.constexpr,
    text_kind: tl.constexpr,
    block: tl.constexpr,
):
    document = tl.program_id(0)
    leaf = tl.program_id(1) * block + tl.arange(0, block)
    base = document * stride
    table = document_integers + base + hash_offset
    slot = leaf
    stored_key = tl.load(table + slot * 2, mask=leaf < hash_capacity, other=0)
    live = (
        (document < documents)
        & (tl.load(kind_ids + document) == text_kind)
        & (leaf < hash_capacity)
        & (stored_key != 0)
    )
    tl.atomic_or(
        status,
        128,
        mask=tl.sum(
            (
                (leaf == 0)
                & (document < documents)
                & (tl.load(kind_ids + document) == text_kind)
                & (tl.load(document_integers + base + 7) != 0)
            ).to(tl.int32),
            axis=0,
        )
        != 0,
    )
    raw_key = stored_key - 1
    row = raw_key >> 30
    column = raw_key & ((1 << 30) - 1)
    prefix = tl.cumsum(live.to(tl.int32), axis=0) - live.to(tl.int32)
    block_count = tl.sum(live.to(tl.int32), axis=0)
    block_base = tl.atomic_add(output_count, block_count, mask=block_count != 0)
    output = block_base + prefix
    store = live & (output < output_capacity)
    tl.store(output_document_ids + output, document, mask=store)
    tl.store(output_rows + output, row, mask=store)
    tl.store(output_columns + output, column, mask=store)
    tl.atomic_or(
        status,
        8,
        mask=tl.sum((live & ~store).to(tl.int32), axis=0) != 0,
    )


@triton.jit
def _expand_glyph_hash_kernel(
    kind_ids,
    image_sizes,
    renderer_floats,
    renderer_integers,
    document_integers,
    documents: tl.constexpr,
    stride: tl.constexpr,
    hash_offset: tl.constexpr,
    hash_capacity: tl.constexpr,
    glyph_tiles: tl.constexpr,
    text_kind: tl.constexpr,
    block: tl.constexpr,
):
    program = tl.program_id(0)
    document = program // glyph_tiles
    tile = program - document * glyph_tiles
    glyph_index = tile * block + tl.arange(0, block)
    base = document * stride
    count = tl.load(document_integers + base + 2).to(tl.int64)
    active = (document < documents) & (tl.load(kind_ids + document) == text_kind) & (glyph_index < count)
    record = document_integers + base + HEADER_WIDTH_TL + glyph_index * GLYPH_WIDTH_TL
    phase_glyph = tl.load(record, mask=active, other=0).to(tl.int64)
    glyph_left = tl.load(record + 1, mask=active, other=0).to(tl.int64)
    glyph_top = tl.load(record + 2, mask=active, other=0).to(tl.int64)
    artifact = renderer_integers
    coverage_offsets = artifact + tl.load(artifact + 9)
    coverage_y = artifact + tl.load(artifact + 10)
    coverage_x = artifact + tl.load(artifact + 11)
    coverage_alpha = artifact + tl.load(artifact + 12)
    contrast = tl.load(renderer_floats)
    shift_x = tl.load(document_integers + base + 3).to(tl.float32) * (1.0 / 65536.0)
    shift_y = tl.load(document_integers + base + 4).to(tl.float32) * (1.0 / 65536.0)
    height = tl.load(image_sizes + document * 2).to(tl.int64)
    width = tl.load(image_sizes + document * 2 + 1).to(tl.int64)
    coverage = tl.load(coverage_offsets + phase_glyph, mask=active, other=0).to(tl.int64)
    coverage_stop = tl.load(coverage_offsets + phase_glyph + 1, mask=active, other=0).to(tl.int64)
    covering = active & (coverage < coverage_stop)
    table = document_integers + base + hash_offset
    while tl.sum(covering.to(tl.int32), axis=0) > 0:
        base_row = glyph_top + tl.load(coverage_y + coverage, mask=covering, other=0).to(tl.int64)
        base_column = glyph_left + tl.load(coverage_x + coverage, mask=covering, other=0).to(tl.int64)
        source_alpha = tl.load(coverage_alpha + coverage, mask=covering, other=0).to(tl.float32) * contrast
        for channel in range(3):
            channel_offset = channel - 1
            shifted_row = base_row.to(tl.float32) + channel_offset * shift_y
            shifted_column = base_column.to(tl.float32) + channel_offset * shift_x
            row0 = tl.floor(shifted_row).to(tl.int64)
            column0 = tl.floor(shifted_column).to(tl.int64)
            row_fraction = shifted_row - row0.to(tl.float32)
            column_fraction = shifted_column - column0.to(tl.float32)
            for dr in range(2):
                for dc in range(2):
                    row = row0 + dr
                    column = column0 + dc
                    row_weight = tl.where(dr == 1, row_fraction, 1.0 - row_fraction)
                    column_weight = tl.where(dc == 1, column_fraction, 1.0 - column_fraction)
                    alpha = tl.minimum(255, tl.floor(source_alpha * row_weight * column_weight + 0.5).to(tl.int64))
                    inserting = covering & (alpha > 0) & (row >= 0) & (row < height) & (column >= 0) & (column < width)
                    failed = _insert_sparse_node(
                        table,
                        row,
                        column,
                        alpha << (channel * 8),
                        inserting,
                        hash_capacity,
                    )
                    tl.atomic_or(
                        document_integers + base + 7,
                        1,
                        mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
                    )
        coverage += covering.to(tl.int64)
        covering = active & (coverage < coverage_stop)


@triton.jit
def _measure_line(source, start, stop, style, advances, pairs, boxes, active):
    cursor = start
    x_q6 = tl.zeros(start.shape, tl.int64)
    left = tl.full(start.shape, 1 << 30, tl.int64)
    right = tl.full(start.shape, -(1 << 30), tl.int64)
    running = active & (cursor < stop)
    while tl.sum(running.to(tl.int32), axis=0) > 0:
        code = tl.load(source + cursor, mask=running, other=32).to(tl.int64) - 32
        code = tl.where((code >= 0) & (code < 95), code, 0)
        glyph = style * 95 + code
        x = (x_q6 + 32) // 64
        left = tl.where(running, tl.minimum(left, x + tl.load(boxes + glyph * 4, mask=running, other=0)), left)
        right = tl.where(running, tl.maximum(right, x + tl.load(boxes + glyph * 4 + 2, mask=running, other=0)), right)
        following = cursor + 1
        has_next = running & (following < stop)
        next_code = tl.load(source + following, mask=has_next, other=32).to(tl.int64) - 32
        next_code = tl.where((next_code >= 0) & (next_code < 95), next_code, 0)
        advance = tl.where(
            has_next,
            tl.load(pairs + glyph * 95 + next_code, mask=running, other=0),
            tl.load(advances + glyph, mask=running, other=0),
        )
        x_q6 += tl.where(running, advance.to(tl.int64), 0)
        cursor = following
        running = active & (cursor < stop)
    return tl.where(active & (stop > start), right - left, 0)


@triton.jit
def _text_kernel(
    sample_ids,
    kind_ids,
    image_sizes,
    source_bytes,
    source_offsets,
    renderer_floats,
    renderer_integers,
    output_integers,
    output_offsets,
    output_artifact_ids,
    documents: tl.constexpr,
    output_capacity: tl.constexpr,
    sampling_seed: tl.constexpr,
    text_kind: tl.constexpr,
    hash_offset: tl.constexpr,
    hash_capacity: tl.constexpr,
    block: tl.constexpr,
):
    document = tl.program_id(0) * block + tl.arange(0, block)
    live = document < documents
    active = live & (tl.load(kind_ids + document, mask=live, other=0) == text_kind)
    identity = tl.load(sample_ids + document, mask=active, other=0).to(tl.uint64)
    stride = output_capacity // documents
    base = document * stride
    tl.store(output_offsets + document, base, mask=live)
    if tl.program_id(0) == 0:
        tl.store(output_offsets + documents, documents * stride)

    size_count = tl.load(renderer_integers).to(tl.int64)
    face_count = tl.load(renderer_integers + 1).to(tl.int64)
    font_sizes = renderer_integers + tl.load(renderer_integers + 4)
    advances = renderer_integers + tl.load(renderer_integers + 5)
    pairs = renderer_integers + tl.load(renderer_integers + 6)
    boxes = renderer_integers + tl.load(renderer_integers + 7)
    phase_boxes = renderer_integers + tl.load(renderer_integers + 8)
    block_counts = renderer_integers + tl.load(renderer_integers + 13)
    backgrounds = renderer_integers + tl.load(renderer_integers + 14)
    foregrounds = renderer_integers + tl.load(renderer_integers + 15)
    block_count_count = tl.load(renderer_integers + 16).to(tl.int64)
    background_count = tl.load(renderer_integers + 17).to(tl.int64)
    foreground_count = tl.load(renderer_integers + 18).to(tl.int64)
    delay_count = tl.load(renderer_integers + 19).to(tl.int64)

    face = (_draw(identity, sampling_seed, tl.full(identity.shape, 3, tl.int64)) % face_count.to(tl.uint64)).to(tl.int64)
    size_index = (_draw(identity, sampling_seed, tl.full(identity.shape, 4, tl.int64)) % size_count.to(tl.uint64)).to(tl.int64)
    style = face * size_count + size_index
    background = tl.load(backgrounds + (_draw(identity, sampling_seed, tl.full(identity.shape, 5, tl.int64)) % background_count.to(tl.uint64)).to(tl.int64), mask=active, other=0)
    foreground_index = (_draw(identity, sampling_seed, tl.full(identity.shape, 6, tl.int64)) % foreground_count.to(tl.uint64)).to(tl.int64)
    red = tl.load(foregrounds + foreground_index * 3, mask=active, other=0).to(tl.int64)
    green = tl.load(foregrounds + foreground_index * 3 + 1, mask=active, other=0).to(tl.int64)
    blue = tl.load(foregrounds + foreground_index * 3 + 2, mask=active, other=0).to(tl.int64)
    foreground = red | (green << 8) | (blue << 16)
    requested_blocks = tl.load(block_counts + (_draw(identity, sampling_seed, tl.full(identity.shape, 10, tl.int64)) % block_count_count.to(tl.uint64)).to(tl.int64), mask=active, other=1).to(tl.int64)
    has_chromatic = delay_count > 0
    delay_index = (_draw(identity, sampling_seed, tl.full(identity.shape, 11, tl.int64)) % tl.maximum(delay_count, 1).to(tl.uint64)).to(tl.int64)
    delay = tl.load(renderer_floats + 4 + delay_index, mask=active & has_chromatic, other=0.0)
    angle = (_draw(identity, sampling_seed, tl.full(identity.shape, 12, tl.int64)) >> 40).to(tl.float32) * (6.283185307179586 / 16777216.0)
    shift_x = tl.where(has_chromatic, delay * tl.cos(angle), 0.0)
    shift_y = tl.where(has_chromatic, delay * tl.sin(angle), 0.0)

    height = tl.load(image_sizes + document * 2, mask=active, other=1).to(tl.int64)
    width = tl.load(image_sizes + document * 2 + 1, mask=active, other=1).to(tl.int64)
    font_size = tl.load(font_sizes + size_index, mask=active, other=1).to(tl.int64)
    margin = tl.maximum(tl.load(renderer_floats + 3).to(tl.int64), (tl.minimum(height, width).to(tl.float32) * tl.load(renderer_floats + 2) + 0.5).to(tl.int64))
    line_height = tl.maximum(font_size + 2, (font_size.to(tl.float32) * tl.load(renderer_floats + 1) + 0.5).to(tl.int64))
    single_block = requested_blocks == 1
    full_column_width = width - 2 * margin
    block_width = tl.where(single_block, full_column_width, tl.maximum(font_size * 8, full_column_width // requested_blocks))
    record_start = tl.load(source_offsets + document, mask=active, other=0).to(tl.int64)
    record_stop = tl.load(source_offsets + document + 1, mask=active, other=0).to(tl.int64)

    cursor = record_start
    line_start = record_start
    line_stop = record_start
    line_width = tl.zeros(document.shape, tl.int64)
    line_count = tl.zeros(document.shape, tl.int64)
    running = active & (cursor < record_stop)
    while tl.sum(running.to(tl.int32), axis=0) > 0:
        skipping = running & (cursor < record_stop) & (tl.load(source_bytes + cursor, mask=running, other=32) == 32)
        while tl.sum(skipping.to(tl.int32), axis=0) > 0:
            cursor += skipping.to(tl.int64)
            skipping = running & (cursor < record_stop) & (tl.load(source_bytes + cursor, mask=running & (cursor < record_stop), other=32) == 32)
        word_start = cursor
        scanning = running & (cursor < record_stop) & (tl.load(source_bytes + cursor, mask=running & (cursor < record_stop), other=32) != 32)
        while tl.sum(scanning.to(tl.int32), axis=0) > 0:
            cursor += scanning.to(tl.int64)
            scanning = running & (cursor < record_stop) & (tl.load(source_bytes + cursor, mask=running & (cursor < record_stop), other=32) != 32)
        word_stop = cursor
        has_line = line_stop > line_start
        candidate_start = tl.where(has_line, line_start, word_start)
        candidate_width = _measure_line(source_bytes, candidate_start, word_stop, style, advances, pairs, boxes, running & (word_stop > word_start))
        wraps = running & has_line & (candidate_width > block_width)
        line_slot = base + stride - (line_count + 1) * 3
        tl.store(output_integers + line_slot, line_start, mask=wraps)
        tl.store(output_integers + line_slot + 1, line_stop, mask=wraps)
        tl.store(output_integers + line_slot + 2, line_width, mask=wraps)
        line_count += wraps.to(tl.int64)
        line_start = tl.where(wraps | ~has_line, word_start, line_start)
        line_stop = tl.where(running & (word_stop > word_start), word_stop, line_stop)
        word_width = _measure_line(source_bytes, word_start, word_stop, style, advances, pairs, boxes, wraps)
        line_width = tl.where(wraps, word_width, tl.where(running, candidate_width, line_width))
        running = active & (cursor < record_stop) & ((line_count + 1) * line_height <= height - 2 * margin)
    final_line = active & (line_stop > line_start) & ((line_count + 1) * line_height <= height - 2 * margin)
    final_slot = base + stride - (line_count + 1) * 3
    tl.store(output_integers + final_slot, line_start, mask=final_line)
    tl.store(output_integers + final_slot + 1, line_stop, mask=final_line)
    tl.store(output_integers + final_slot + 2, line_width, mask=final_line)
    line_count += final_line.to(tl.int64)

    glyph_count = tl.zeros(document.shape, tl.int64)
    lines_per_block = tl.maximum(1, line_count // requested_blocks)
    block_index = tl.zeros(document.shape, tl.int64)
    line_cursor = tl.zeros(document.shape, tl.int64)
    placing_blocks = active & (block_index < requested_blocks) & (line_cursor < line_count)
    while tl.sum(placing_blocks.to(tl.int32), axis=0) > 0:
        line_limit = tl.minimum(line_count, line_cursor + lines_per_block)
        scan_line = line_cursor
        text_width = tl.zeros(document.shape, tl.int64)
        scanning_lines = placing_blocks & (scan_line < line_limit)
        while tl.sum(scanning_lines.to(tl.int32), axis=0) > 0:
            descriptor = base + stride - (scan_line + 1) * 3
            text_width = tl.where(scanning_lines, tl.maximum(text_width, tl.load(output_integers + descriptor + 2, mask=scanning_lines, other=0)), text_width)
            scan_line += scanning_lines.to(tl.int64)
            scanning_lines = placing_blocks & (scan_line < line_limit)
        text_height = (line_limit - line_cursor) * line_height
        maximum_x = tl.maximum(margin, width - margin - text_width)
        maximum_y = tl.maximum(margin, height - margin - text_height)
        random_x = margin + (_draw(identity, sampling_seed, 20 + block_index * 2) % (maximum_x - margin + 1).to(tl.uint64)).to(tl.int64)
        random_y = margin + (_draw(identity, sampling_seed, 21 + block_index * 2) % (maximum_y - margin + 1).to(tl.uint64)).to(tl.int64)
        block_x = tl.where(single_block, margin, random_x)
        block_y = tl.where(single_block, margin, random_y)
        line_index = line_cursor
        placing_lines = placing_blocks & (line_index < line_limit)
        while tl.sum(placing_lines.to(tl.int32), axis=0) > 0:
            descriptor = base + stride - (line_index + 1) * 3
            character = tl.load(output_integers + descriptor, mask=placing_lines, other=0).to(tl.int64)
            character_stop = tl.load(output_integers + descriptor + 1, mask=placing_lines, other=0).to(tl.int64)
            x_q6 = block_x * 64
            y_origin = block_y + (line_index - line_cursor) * line_height
            placing_characters = placing_lines & (character < character_stop)
            while tl.sum(placing_characters.to(tl.int32), axis=0) > 0:
                code = tl.load(source_bytes + character, mask=placing_characters, other=32).to(tl.int64) - 32
                code = tl.where((code >= 0) & (code < 95), code, 0)
                glyph = style * 95 + code
                phase_glyph = glyph * 64 + (x_q6 & 63)
                phase_box = phase_boxes + phase_glyph * 6
                emit = placing_characters & (tl.load(phase_box + 4, mask=placing_characters, other=0) > 0) & (tl.load(phase_box + 5, mask=placing_characters, other=0) > 0)
                record = base + HEADER_WIDTH_TL + glyph_count * GLYPH_WIDTH_TL
                emit &= (base + HEADER_WIDTH_TL + (glyph_count + 1) * GLYPH_WIDTH_TL) <= (base + hash_offset)
                tl.store(output_integers + record, phase_glyph, mask=emit)
                tl.store(output_integers + record + 1, x_q6 // 64 + tl.load(phase_box, mask=emit, other=0), mask=emit)
                tl.store(output_integers + record + 2, y_origin + tl.load(phase_box + 1, mask=emit, other=0), mask=emit)
                glyph_count += emit.to(tl.int64)
                following = character + 1
                has_next = placing_characters & (following < character_stop)
                next_code = tl.load(source_bytes + following, mask=has_next, other=32).to(tl.int64) - 32
                next_code = tl.where((next_code >= 0) & (next_code < 95), next_code, 0)
                advance = tl.where(has_next, tl.load(pairs + glyph * 95 + next_code, mask=placing_characters, other=0), tl.load(advances + glyph, mask=placing_characters, other=0))
                x_q6 += tl.where(placing_characters, advance.to(tl.int64), 0)
                character = following
                placing_characters = placing_lines & (character < character_stop)
            line_index += placing_lines.to(tl.int64)
            placing_lines = placing_blocks & (line_index < line_limit)
        line_cursor = line_limit
        block_index += placing_blocks.to(tl.int64)
        placing_blocks = active & (block_index < requested_blocks) & (line_cursor < line_count)

    tl.store(output_integers + base, background, mask=active)
    tl.store(output_integers + base + 1, foreground, mask=active)
    tl.store(output_integers + base + 2, glyph_count, mask=active)
    tl.store(output_integers + base + 3, (shift_x * 65536.0).to(tl.int64), mask=active)
    tl.store(output_integers + base + 4, (shift_y * 65536.0).to(tl.int64), mask=active)
    tl.store(output_integers + base + 5, hash_capacity, mask=active)
    tl.store(output_integers + base + 6, hash_offset, mask=active)
    tl.store(output_integers + base + 7, 0, mask=active)
    tl.store(output_artifact_ids + document, style * 4 + background, mask=active)


def _cuda(sample_ids, document_kind_ids, image_sizes, source_bytes, source_offsets, source_family_ids, document_integer_values, document_integer_offsets, renderer_float_values, renderer_integer_values, sampling_seed, dragon_kind, text_kind, output_parameters, output_artifact_ids):
    block = 128
    documents = sample_ids.shape[0]
    stride = document_integer_values.shape[0] // documents
    hash_offset = stride // 8
    available_entries = (stride - hash_offset) // 2
    hash_capacity = 1 << (available_entries.bit_length() - 1)
    glyph_capacity = (hash_offset - HEADER_WIDTH) // GLYPH_WIDTH
    glyph_tiles = triton.cdiv(glyph_capacity, 64)
    clear_block = 256
    _clear_hash_kernel[(triton.cdiv(documents * hash_capacity, clear_block),)](
        document_integer_values,
        entries=documents * hash_capacity,
        stride=stride,
        hash_offset=hash_offset,
        hash_capacity=hash_capacity,
        block=clear_block,
    )
    _text_kernel[(triton.cdiv(sample_ids.shape[0], block),)](
        sample_ids, document_kind_ids, image_sizes, source_bytes, source_offsets,
        renderer_float_values, renderer_integer_values, document_integer_values,
        document_integer_offsets, output_artifact_ids,
        documents=sample_ids.shape[0], output_capacity=document_integer_values.shape[0],
        sampling_seed=sampling_seed, text_kind=text_kind,
        hash_offset=hash_offset, hash_capacity=hash_capacity, block=block,
    )
    _expand_glyph_hash_kernel[(documents * glyph_tiles,)](
        document_kind_ids,
        image_sizes,
        renderer_float_values,
        renderer_integer_values,
        document_integer_values,
        documents=documents,
        stride=stride,
        hash_offset=hash_offset,
        hash_capacity=hash_capacity,
        glyph_tiles=glyph_tiles,
        text_kind=text_kind,
        block=64,
        num_warps=2,
    )


def extract_sparse_text_leaves(
    document_kind_ids: torch.Tensor,
    document_integer_values: torch.Tensor,
    output_document_ids: torch.Tensor,
    output_rows: torch.Tensor,
    output_columns: torch.Tensor,
    output_count: torch.Tensor,
    status: torch.Tensor,
    *,
    text_kind: int,
) -> None:
    """Publish compact occupied text leaves from the renderer-owned hash."""

    documents = document_kind_ids.shape[0]
    stride = document_integer_values.shape[0] // documents
    hash_offset = stride // 8
    available_entries = (stride - hash_offset) // 2
    hash_capacity = 1 << (available_entries.bit_length() - 1)
    output_count.zero_()
    _extract_sparse_leaves_kernel[
        (documents, triton.cdiv(hash_capacity, 128))
    ](
        document_kind_ids,
        document_integer_values,
        output_document_ids,
        output_rows,
        output_columns,
        output_count,
        status,
        output_document_ids.shape[0],
        documents=documents,
        stride=stride,
        hash_offset=hash_offset,
        hash_capacity=hash_capacity,
        text_kind=text_kind,
        block=128,
    )


_CUDA = torch.library.Library("attn_demo_sparse_renderer", "IMPL", "CUDA")
_CUDA.impl("text", _cuda)


def pack_integer_artifact(glyphs, text_block_counts, background_styles, foreground_rgb):
    arrays = (glyphs.font_sizes, glyphs.glyph_advances_q6, glyphs.pair_advances_q6, glyphs.glyph_layout_boxes, glyphs.glyph_phase_boxes, glyphs.glyph_phase_coverage_offsets, glyphs.coverage_y, glyphs.coverage_x, glyphs.coverage_alpha, text_block_counts, background_styles, foreground_rgb)
    offsets = []
    cursor = DESCRIPTOR_WIDTH
    flattened = []
    for values in arrays:
        values = values.reshape(-1).to(torch.int64)
        offsets.append(cursor)
        cursor += values.numel()
        flattened.append(values)
    descriptor = torch.zeros(DESCRIPTOR_WIDTH, dtype=torch.int64)
    descriptor[:4] = torch.tensor((glyphs.size_count, glyphs.face_count, glyphs.codepoint_count, glyphs.phase_count))
    descriptor[4:16] = torch.tensor(offsets)
    descriptor[16:19] = torch.tensor((text_block_counts.numel(), background_styles.numel(), foreground_rgb.shape[0]))
    return torch.cat((descriptor, *flattened))


def binding(device, source) -> SparseRendererBinding:
    artifact = pack_integer_artifact(source.glyphs, source.text_block_counts, source.background_styles, source.foreground_rgb).to(device, non_blocking=True)
    artifact[19] = source.chromatic_delay_pixels.numel()
    artifact[20] = round(source.chromatic_contrast * 65536.0)
    floats = torch.tensor((source.chromatic_contrast, source.line_spacing_ratio, source.margin_fraction, float(source.minimum_margin), *source.chromatic_delay_pixels.tolist()), dtype=torch.float32, device=device)
    return SparseRendererBinding(operation=torch.ops.attn_demo_sparse_renderer.text, float_values=floats, integer_values=artifact, sampling_seed=source.sampling_seed)


__all__ = ["binding", "extract_sparse_text_leaves", "pack_integer_artifact"]
