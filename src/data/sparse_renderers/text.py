"""Complete-story authoring for sparse coefficient-native text scenes.

The renderer consumes a domain aspect, a text-div policy, and one complete
record. It chooses the scene's own dyadic depth so the record fits the sampled
div, then writes positioned glyph primitives and a scene-space BVH. Requested
coefficient depth is not an operand: later coefficient production observes a
prefix of this immutable scene.
"""

import torch
import triton
import triton.language as tl

from src.data.sparse_document_renderer import SparseDocumentRendererBinding
from src.data.text_sparse_scene import pack_layout_distribution


HEADER_WIDTH = 15
GLYPH_WIDTH = 3
BVH_WIDTH = 4
DESCRIPTOR_WIDTH = 32
POLICY_INTEGER_WIDTH = 7
POLICY_FLOAT_WIDTH = 7
HEADER_WIDTH_TL = tl.constexpr(HEADER_WIDTH)
GLYPH_WIDTH_TL = tl.constexpr(GLYPH_WIDTH)
BVH_WIDTH_TL = tl.constexpr(BVH_WIDTH)
POLICY_INTEGER_WIDTH_TL = tl.constexpr(POLICY_INTEGER_WIDTH)
POLICY_FLOAT_WIDTH_TL = tl.constexpr(POLICY_FLOAT_WIDTH)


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
def _uniform(identity, seed, stream):
    return (_draw(identity, seed, stream) >> 40).to(tl.float32) * (
        1.0 / 16777216.0
    )


@triton.jit
def _word_width(source, start, stop, style, advances, pairs, active):
    cursor = start
    width_q6 = tl.zeros(start.shape, tl.int64)
    running = active & (cursor < stop)
    while tl.sum(running.to(tl.int32), axis=0) > 0:
        code = tl.load(source + cursor, mask=running, other=32).to(tl.int64) - 32
        code = tl.maximum(0, tl.minimum(code, 94))
        glyph = style * 95 + code
        following = cursor + 1
        has_next = running & (following < stop)
        next_code = tl.load(source + following, mask=has_next, other=32).to(tl.int64) - 32
        next_code = tl.maximum(0, tl.minimum(next_code, 94))
        advance = tl.where(
            has_next,
            tl.load(pairs + glyph * 95 + next_code, mask=running, other=0),
            tl.load(advances + glyph, mask=running, other=0),
        )
        width_q6 += tl.where(running, advance.to(tl.int64), 0)
        cursor = following
        running = active & (cursor < stop)
    return (width_q6 + 32) // 64


@triton.jit
def _font_size_index(font_sizes, size_count, candidate_size, active):
    index = tl.zeros(candidate_size.shape, tl.int64)
    searching = active & (index + 1 < size_count)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        present = tl.load(font_sizes + index, mask=searching, other=0).to(
            tl.int64
        )
        advance = searching & (present != candidate_size)
        index += advance.to(tl.int64)
        searching = advance & (index + 1 < size_count)
    return index


@triton.jit
def _complete_story_fits(
    source,
    record_start,
    record_stop,
    style,
    advances,
    pairs,
    space_width,
    target_width,
    line_height,
    target_height,
    active,
):
    cursor = record_start
    line_start = record_start
    line_stop = record_start
    line_width = tl.zeros(record_start.shape, tl.int64)
    line_count = tl.zeros(record_start.shape, tl.int64)
    running = active & (cursor < record_stop)
    while tl.sum(running.to(tl.int32), axis=0) > 0:
        skipping = running & (cursor < record_stop) & (
            tl.load(source + cursor, mask=running, other=32) == 32
        )
        while tl.sum(skipping.to(tl.int32), axis=0) > 0:
            cursor += skipping.to(tl.int64)
            skipping = running & (cursor < record_stop) & (
                tl.load(
                    source + cursor,
                    mask=running & (cursor < record_stop),
                    other=32,
                ) == 32
            )
        word_start = cursor
        finding_word_end = running & (cursor < record_stop) & (
            tl.load(
                source + cursor,
                mask=running & (cursor < record_stop),
                other=32,
            ) != 32
        )
        while tl.sum(finding_word_end.to(tl.int32), axis=0) > 0:
            cursor += finding_word_end.to(tl.int64)
            finding_word_end = running & (cursor < record_stop) & (
                tl.load(
                    source + cursor,
                    mask=running & (cursor < record_stop),
                    other=32,
                ) != 32
            )
        word_stop = cursor
        word_width = _word_width(
            source,
            word_start,
            word_stop,
            style,
            advances,
            pairs,
            running & (word_stop > word_start),
        )
        has_line = line_stop > line_start
        candidate_width = (
            line_width + tl.where(has_line, space_width, 0) + word_width
        )
        wraps = running & has_line & (candidate_width > target_width)
        line_count += wraps.to(tl.int64)
        line_start = tl.where(wraps | ~has_line, word_start, line_start)
        line_stop = tl.where(
            running & (word_stop > word_start), word_stop, line_stop
        )
        line_width = tl.where(wraps, word_width, candidate_width)
        running = active & (cursor < record_stop)
    line_count += (active & (line_stop > line_start)).to(tl.int64)
    return active & (line_count * line_height <= target_height)


@triton.jit
def _author_complete_story_kernel(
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
    phase_boxes = renderer_integers + tl.load(renderer_integers + 8)
    backgrounds = renderer_integers + tl.load(renderer_integers + 14)
    foregrounds = renderer_integers + tl.load(renderer_integers + 15)
    background_count = tl.load(renderer_integers + 17).to(tl.int64)
    foreground_count = tl.load(renderer_integers + 18).to(tl.int64)
    delay_count = tl.load(renderer_integers + 19).to(tl.int64)
    weighted_backgrounds = tl.load(renderer_integers + 21).to(tl.int64)
    size_order = renderer_integers + tl.load(renderer_integers + 22)
    policy_count = tl.load(renderer_integers + 23).to(tl.int64)
    policy_integers = renderer_integers + tl.load(renderer_integers + 24)
    policy_floats = renderer_floats + tl.load(renderer_integers + 25)
    background_thresholds = renderer_floats + tl.load(renderer_integers + 26)
    candidate_scales = renderer_integers + tl.load(renderer_integers + 27)
    candidate_scale_offsets = renderer_integers + tl.load(renderer_integers + 28)

    policy_uniform = _uniform(
        identity, sampling_seed, tl.full(identity.shape, 13, tl.int64)
    )
    policy = tl.zeros(document.shape, tl.int64)
    selecting_policy = active & (policy + 1 < policy_count)
    while tl.sum(selecting_policy.to(tl.int32), axis=0) > 0:
        threshold = tl.load(
            policy_floats + policy * POLICY_FLOAT_WIDTH_TL,
            mask=selecting_policy,
            other=1.0,
        )
        advance = selecting_policy & (policy_uniform >= threshold)
        policy += advance.to(tl.int64)
        selecting_policy = advance & (policy + 1 < policy_count)
    policy_integer = policy_integers + policy * POLICY_INTEGER_WIDTH_TL
    policy_float = policy_floats + policy * POLICY_FLOAT_WIDTH_TL
    origin_policy = tl.load(policy_integer, mask=active, other=0)
    content_policy = tl.load(policy_integer + 2, mask=active, other=0)
    scale_policy = tl.load(policy_integer + 3, mask=active, other=0)
    coordinate_basis = tl.load(policy_integer + 4, mask=active, other=0)
    div_policy = tl.load(policy_integer + 5, mask=active, other=0)
    padding_policy = tl.load(policy_integer + 6, mask=active, other=0)
    padding_fraction = tl.load(policy_float + 1, mask=active, other=0.0)
    padding_units = tl.load(policy_float + 2, mask=active, other=0.0)
    line_spacing = tl.load(policy_float + 3, mask=active, other=1.0)
    area_low = tl.load(policy_float + 4, mask=active, other=1.0)
    area_high = tl.load(policy_float + 5, mask=active, other=1.0)
    minimum_line_em = tl.load(policy_float + 6, mask=active, other=0.0)

    face = (
        _draw(identity, sampling_seed, tl.full(identity.shape, 3, tl.int64))
        % face_count.to(tl.uint64)
    ).to(tl.int64)
    background_draw = _draw(
        identity, sampling_seed, tl.full(identity.shape, 5, tl.int64)
    )
    uniform_background = (
        background_draw % background_count.to(tl.uint64)
    ).to(tl.int64)
    background_uniform = (background_draw >> 40).to(tl.float32) * (
        1.0 / 16777216.0
    )
    background_slot = tl.zeros(document.shape, tl.int64)
    selecting_background = active & (weighted_backgrounds != 0) & (
        background_slot + 1 < background_count
    )
    while tl.sum(selecting_background.to(tl.int32), axis=0) > 0:
        threshold = tl.load(
            background_thresholds + background_slot,
            mask=selecting_background,
            other=1.0,
        )
        advance = selecting_background & (background_uniform >= threshold)
        background_slot += advance.to(tl.int64)
        selecting_background = advance & (background_slot + 1 < background_count)
    background_index = tl.where(
        weighted_backgrounds != 0, background_slot, uniform_background
    )
    background = tl.load(backgrounds + background_index, mask=active, other=0)
    foreground_index = (
        _draw(identity, sampling_seed, tl.full(identity.shape, 6, tl.int64))
        % foreground_count.to(tl.uint64)
    ).to(tl.int64)
    red = tl.load(foregrounds + foreground_index * 3, mask=active, other=0)
    green = tl.load(foregrounds + foreground_index * 3 + 1, mask=active, other=0)
    blue = tl.load(foregrounds + foreground_index * 3 + 2, mask=active, other=0)
    foreground = red | (green << 8) | (blue << 16)

    shift_x = tl.zeros(document.shape, tl.float32)
    shift_y = tl.zeros(document.shape, tl.float32)
    if delay_count > 0:
        chromatic_probability = tl.load(renderer_floats + 1)
        apply_chromatic = active & (
            _uniform(identity, sampling_seed, tl.full(identity.shape, 15, tl.int64))
            < chromatic_probability
        )
        delay_index = (
            _draw(identity, sampling_seed, tl.full(identity.shape, 11, tl.int64))
            % delay_count.to(tl.uint64)
        ).to(tl.int64)
        delay = tl.load(renderer_floats + 2 + delay_index, mask=apply_chromatic, other=0.0)
        angle = _uniform(
            identity, sampling_seed, tl.full(identity.shape, 12, tl.int64)
        ) * 6.283185307179586
        shift_x = tl.where(apply_chromatic, delay * tl.cos(angle), 0.0)
        shift_y = tl.where(apply_chromatic, delay * tl.sin(angle), 0.0)

    record_start = tl.load(source_offsets + document, mask=active, other=0).to(tl.int64)
    record_stop = tl.load(source_offsets + document + 1, mask=active, other=0).to(tl.int64)
    query_height = tl.load(image_sizes + document * 2, mask=active, other=1)
    query_width = tl.load(image_sizes + document * 2 + 1, mask=active, other=1)
    domain_height = tl.full(document.shape, 65536, tl.int64)
    domain_width = tl.floor(
        domain_height.to(tl.float32)
        * query_width.to(tl.float32)
        / tl.maximum(query_height, 1).to(tl.float32)
        + 0.5
    ).to(tl.int64)
    height = tl.where(coordinate_basis == 1, query_height, domain_height)
    width = tl.where(coordinate_basis == 1, query_width, domain_width)
    margin_fraction = tl.floor(
        tl.minimum(height, width).to(tl.float32) * padding_fraction + 0.5
    ).to(tl.int64)
    margin = tl.where(
        padding_policy == 1,
        tl.maximum(
            margin_fraction,
            tl.floor(padding_units + 0.5).to(tl.int64),
        ),
        margin_fraction,
    )
    available_width = tl.maximum(width - 2 * margin, 1)
    available_height = tl.maximum(height - 2 * margin, 1)
    area_uniform = _uniform(
        identity, sampling_seed, tl.full(identity.shape, 14, tl.int64)
    )
    area_fraction = area_low + area_uniform * (area_high - area_low)
    area_side = tl.where(div_policy == 1, tl.sqrt(area_fraction), 1.0)
    div_width = tl.maximum(
        1,
        tl.floor(available_width.to(tl.float32) * area_side + 0.5).to(tl.int64),
    )
    div_height = tl.maximum(
        1,
        tl.floor(available_height.to(tl.float32) * area_side + 0.5).to(tl.int64),
    )
    scale_start = tl.load(
        candidate_scale_offsets + policy, mask=active, other=0
    ).to(tl.int64)
    scale_stop = tl.load(
        candidate_scale_offsets + policy + 1, mask=active, other=0
    ).to(tl.int64)
    candidate_count = tl.maximum(scale_stop - scale_start, 1)
    uniform_scale = (
        _draw(identity, sampling_seed, tl.full(identity.shape, 4, tl.int64))
        % candidate_count.to(tl.uint64)
    ).to(tl.int64)
    candidate_slot = tl.where(scale_policy == 1, uniform_scale, 0)
    candidate_size = tl.load(
        candidate_scales + scale_start + candidate_slot,
        mask=active & (scale_stop > scale_start),
        other=0,
    ).to(tl.int64)
    production_size = tl.load(size_order).to(tl.int64) + tl.zeros(
        document.shape, tl.int64
    )
    size_index = _font_size_index(
        font_sizes,
        size_count,
        candidate_size,
        active & (candidate_size > 0),
    )
    size_index = tl.where(scale_policy == 0, production_size, size_index)
    candidate_rank = tl.zeros(document.shape, tl.int64)
    selected = tl.zeros(document.shape, tl.int1)
    selecting = active & (scale_policy == 2) & (candidate_rank < candidate_count)
    while tl.sum(selecting.to(tl.int32), axis=0) > 0:
        trial_size = tl.load(
            candidate_scales + scale_start + candidate_rank,
            mask=selecting,
            other=1,
        ).to(tl.int64)
        trial_index = _font_size_index(
            font_sizes, size_count, trial_size, selecting
        )
        trial_style = face * size_count + trial_index
        trial_height = tl.maximum(
            trial_size + 2,
            tl.floor(trial_size.to(tl.float32) * line_spacing + 0.5).to(
                tl.int64
            ),
        )
        trial_space = (
            tl.load(
                advances + trial_style * 95,
                mask=selecting,
                other=64,
            ).to(tl.int64)
            + 32
        ) // 64
        fits = _complete_story_fits(
            source_bytes,
            record_start,
            record_stop,
            trial_style,
            advances,
            pairs,
            trial_space,
            div_width,
            trial_height,
            div_height,
            selecting,
        )
        last = candidate_rank + 1 >= candidate_count
        choose = selecting & (fits | last)
        size_index = tl.where(choose, trial_index, size_index)
        selected |= choose
        candidate_rank += selecting.to(tl.int64)
        selecting = (
            active
            & (scale_policy == 2)
            & ~selected
            & (candidate_rank < candidate_count)
        )
    style = face * size_count + size_index
    font_size = tl.load(font_sizes + size_index, mask=active, other=1).to(
        tl.int64
    )
    line_height = tl.maximum(
        font_size + 2,
        tl.floor(font_size.to(tl.float32) * line_spacing + 0.5).to(tl.int64),
    )
    space_glyph = style * 95
    space_width = (
        tl.load(advances + space_glyph, mask=active, other=64).to(tl.int64)
        + 32
    ) // 64
    cursor = record_start
    total_width = tl.zeros(document.shape, tl.int64)
    scanning = active & (cursor < record_stop)
    while tl.sum(scanning.to(tl.int32), axis=0) > 0:
        following = cursor + 1
        code = tl.load(source_bytes + cursor, mask=scanning, other=32).to(tl.int64) - 32
        code = tl.maximum(0, tl.minimum(code, 94))
        glyph = style * 95 + code
        has_next = scanning & (following < record_stop)
        next_code = tl.load(source_bytes + following, mask=has_next, other=32).to(tl.int64) - 32
        next_code = tl.maximum(0, tl.minimum(next_code, 94))
        advance = tl.where(
            has_next,
            tl.load(pairs + glyph * 95 + next_code, mask=scanning, other=0),
            tl.load(advances + glyph, mask=scanning, other=0),
        )
        total_width += tl.where(scanning, (advance.to(tl.int64) + 32) // 64, 0)
        cursor = following
        scanning = active & (cursor < record_stop)

    div_aspect = query_width.to(tl.float32) / query_height.to(tl.float32)
    balanced_width = tl.sqrt(
        tl.maximum(total_width, 1).to(tl.float32)
        * line_height.to(tl.float32)
        * div_aspect
    ).to(tl.int64)
    balanced_width = tl.maximum(
        balanced_width,
        tl.floor(minimum_line_em * font_size.to(tl.float32) + 0.5).to(tl.int64),
    )
    target_width = tl.where(
        coordinate_basis == 1, div_width, balanced_width
    )

    cursor = record_start
    line_start = record_start
    line_stop = record_start
    line_width = tl.zeros(document.shape, tl.int64)
    maximum_line_width = tl.zeros(document.shape, tl.int64)
    line_count = tl.zeros(document.shape, tl.int64)
    consumed_terminal = record_start
    running = active & (cursor < record_stop)
    while tl.sum(running.to(tl.int32), axis=0) > 0:
        skipping = running & (cursor < record_stop) & (
            tl.load(source_bytes + cursor, mask=running, other=32) == 32
        )
        while tl.sum(skipping.to(tl.int32), axis=0) > 0:
            cursor += skipping.to(tl.int64)
            skipping = running & (cursor < record_stop) & (
                tl.load(
                    source_bytes + cursor,
                    mask=running & (cursor < record_stop),
                    other=32,
                ) == 32
            )
        word_start = cursor
        finding_word_end = running & (cursor < record_stop) & (
            tl.load(
                source_bytes + cursor,
                mask=running & (cursor < record_stop),
                other=32,
            ) != 32
        )
        while tl.sum(finding_word_end.to(tl.int32), axis=0) > 0:
            cursor += finding_word_end.to(tl.int64)
            finding_word_end = running & (cursor < record_stop) & (
                tl.load(
                    source_bytes + cursor,
                    mask=running & (cursor < record_stop),
                    other=32,
                ) != 32
            )
        word_stop = cursor
        word_width = _word_width(
            source_bytes, word_start, word_stop, style, advances, pairs,
            running & (word_stop > word_start),
        )
        has_line = line_stop > line_start
        candidate_width = line_width + tl.where(has_line, space_width, 0) + word_width
        wraps = running & has_line & (candidate_width > target_width)
        descriptor = base + stride - (line_count + 1) * 3
        tl.store(output_integers + descriptor, line_start, mask=wraps)
        tl.store(output_integers + descriptor + 1, line_stop, mask=wraps)
        tl.store(output_integers + descriptor + 2, line_width, mask=wraps)
        maximum_line_width = tl.where(
            wraps, tl.maximum(maximum_line_width, line_width), maximum_line_width
        )
        consumed_terminal = tl.where(wraps, line_stop, consumed_terminal)
        line_count += wraps.to(tl.int64)
        line_start = tl.where(wraps | ~has_line, word_start, line_start)
        line_stop = tl.where(running & (word_stop > word_start), word_stop, line_stop)
        line_width = tl.where(wraps, word_width, candidate_width)
        running = (
            active
            & (cursor < record_stop)
            & (
                (content_policy == 0)
                | ((line_count + 1) * line_height <= div_height)
            )
        )
    final_line = (
        active
        & (line_stop > line_start)
        & (
            (content_policy == 0)
            | ((line_count + 1) * line_height <= div_height)
        )
    )
    descriptor = base + stride - (line_count + 1) * 3
    tl.store(output_integers + descriptor, line_start, mask=final_line)
    tl.store(output_integers + descriptor + 1, line_stop, mask=final_line)
    tl.store(output_integers + descriptor + 2, line_width, mask=final_line)
    maximum_line_width = tl.where(
        final_line, tl.maximum(maximum_line_width, line_width), maximum_line_width
    )
    consumed_terminal = tl.where(final_line, line_stop, consumed_terminal)
    line_count += final_line.to(tl.int64)

    text_height = tl.maximum(line_count, 1) * line_height
    width_scale = div_width.to(tl.float32) / tl.maximum(
        maximum_line_width, 1
    ).to(tl.float32)
    height_scale = div_height.to(tl.float32) / tl.maximum(
        text_height, 1
    ).to(tl.float32)
    glyph_scale = tl.where(
        coordinate_basis == 1,
        1.0,
        tl.minimum(width_scale, height_scale),
    )
    rendered_width = tl.ceil(
        maximum_line_width.to(tl.float32) * glyph_scale
    ).to(tl.int64)
    rendered_height = tl.ceil(
        text_height.to(tl.float32) * glyph_scale
    ).to(tl.int64)
    div_x_limit = tl.maximum(margin, width - margin - div_width)
    div_y_limit = tl.maximum(margin, height - margin - div_height)
    random_div_x = margin + (
        _draw(identity, sampling_seed, tl.full(identity.shape, 16, tl.int64))
        % (div_x_limit - margin + 1).to(tl.uint64)
    ).to(tl.int64)
    random_div_y = margin + (
        _draw(identity, sampling_seed, tl.full(identity.shape, 17, tl.int64))
        % (div_y_limit - margin + 1).to(tl.uint64)
    ).to(tl.int64)
    div_x = tl.where(div_policy == 1, random_div_x, margin)
    div_y = tl.where(div_policy == 1, random_div_y, margin)
    random_text_x = div_x + (
        _draw(identity, sampling_seed, tl.full(identity.shape, 20, tl.int64))
        % tl.maximum(div_width - rendered_width + 1, 1).to(tl.uint64)
    ).to(tl.int64)
    random_text_y = div_y + (
        _draw(identity, sampling_seed, tl.full(identity.shape, 21, tl.int64))
        % tl.maximum(div_height - rendered_height + 1, 1).to(tl.uint64)
    ).to(tl.int64)
    text_x = tl.where(origin_policy == 1, random_text_x, div_x)
    text_y = tl.where(origin_policy == 1, random_text_y, div_y)

    glyph_count = tl.zeros(document.shape, tl.int64)
    line = tl.zeros(document.shape, tl.int64)
    placing_lines = active & (line < line_count)
    while tl.sum(placing_lines.to(tl.int32), axis=0) > 0:
        line_descriptor = base + stride - (line + 1) * 3
        character = tl.load(output_integers + line_descriptor, mask=placing_lines, other=0)
        character_stop = tl.load(
            output_integers + line_descriptor + 1, mask=placing_lines, other=0
        )
        x_q6 = tl.zeros(document.shape, tl.int64)
        y_origin = line * line_height
        placing_characters = placing_lines & (character < character_stop)
        while tl.sum(placing_characters.to(tl.int32), axis=0) > 0:
            code = tl.load(
                source_bytes + character, mask=placing_characters, other=32
            ).to(tl.int64) - 32
            code = tl.maximum(0, tl.minimum(code, 94))
            glyph = style * 95 + code
            phase_glyph = glyph * 64 + (x_q6 & 63)
            phase_box = phase_boxes + phase_glyph * 6
            emit = placing_characters & (
                tl.load(phase_box + 4, mask=placing_characters, other=0) > 0
            ) & (
                tl.load(phase_box + 5, mask=placing_characters, other=0) > 0
            )
            record = base + HEADER_WIDTH_TL + glyph_count * GLYPH_WIDTH_TL
            tl.store(output_integers + record, phase_glyph, mask=emit)
            tl.store(
                output_integers + record + 1,
                x_q6 // 64 + tl.load(phase_box, mask=emit, other=0),
                mask=emit,
            )
            tl.store(
                output_integers + record + 2,
                y_origin + tl.load(phase_box + 1, mask=emit, other=0),
                mask=emit,
            )
            glyph_count += emit.to(tl.int64)
            following = character + 1
            has_next = placing_characters & (following < character_stop)
            next_code = tl.load(source_bytes + following, mask=has_next, other=32).to(tl.int64) - 32
            next_code = tl.maximum(0, tl.minimum(next_code, 94))
            advance = tl.where(
                has_next,
                tl.load(pairs + glyph * 95 + next_code, mask=placing_characters, other=0),
                tl.load(advances + glyph, mask=placing_characters, other=0),
            )
            x_q6 += tl.where(placing_characters, advance.to(tl.int64), 0)
            character = following
            placing_characters = placing_lines & (character < character_stop)
        line += placing_lines.to(tl.int64)
        placing_lines = active & (line < line_count)

    leaf_capacity = tl.full(document.shape, 1, tl.int64)
    growing_tree = active & (leaf_capacity < glyph_count)
    while tl.sum(growing_tree.to(tl.int32), axis=0) > 0:
        leaf_capacity = tl.where(
            growing_tree, leaf_capacity * 2, leaf_capacity
        )
        growing_tree = active & (leaf_capacity < glyph_count)
    tree_offset = HEADER_WIDTH_TL + glyph_count * GLYPH_WIDTH_TL
    required_end = tree_offset + 2 * leaf_capacity * BVH_WIDTH_TL
    available_end = stride - line_count * 3
    overflow = active & (required_end > available_end)

    tl.store(output_integers + base, background, mask=active)
    tl.store(output_integers + base + 1, foreground, mask=active)
    tl.store(output_integers + base + 2, glyph_count, mask=active)
    tl.store(output_integers + base + 3, (shift_x * 65536.0).to(tl.int64), mask=active)
    tl.store(output_integers + base + 4, (shift_y * 65536.0).to(tl.int64), mask=active)
    tl.store(output_integers + base + 5, leaf_capacity, mask=active)
    tl.store(output_integers + base + 6, tree_offset, mask=active)
    tl.store(output_integers + base + 7, height, mask=active)
    tl.store(output_integers + base + 8, width, mask=active)
    tl.store(
        output_integers + base + 9,
        tl.where(content_policy == 0, record_stop, consumed_terminal),
        mask=active,
    )
    tl.store(output_integers + base + 10, record_stop, mask=active)
    tl.store(output_integers + base + 11, overflow.to(tl.int64), mask=active)
    tl.store(
        output_integers + base + 12,
        tl.floor(glyph_scale * 65536.0 + 0.5).to(tl.int64),
        mask=active,
    )
    tl.store(output_integers + base + 13, text_x * 65536, mask=active)
    tl.store(output_integers + base + 14, text_y * 65536, mask=active)
    tl.store(output_artifact_ids + document, style * 4 + background, mask=active)


@triton.jit
def _build_text_bvh_parents_kernel(
    kind_ids,
    renderer_integers,
    output_integers,
    output_offsets,
    documents: tl.constexpr,
    text_kind: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Reduce all independent nodes of each BVH level in parallel."""

    document = tl.program_id(0)
    document_live = document < documents
    active = document_live & (
        tl.load(kind_ids + document, mask=document_live, other=0) == text_kind
    )
    base = tl.load(output_offsets + document, mask=active, other=0)
    overflow = tl.load(
        output_integers + base + 11, mask=active, other=1
    )
    leaf_capacity = tl.load(
        output_integers + base + 5, mask=active, other=1
    )
    tree_offset = tl.load(
        output_integers + base + 6, mask=active, other=0
    )
    glyph_count = tl.load(
        output_integers + base + 2, mask=active, other=0
    )
    shift_x = tl.load(
        output_integers + base + 3, mask=active, other=0
    ).to(tl.float32) * (1.0 / 65536.0)
    shift_y = tl.load(
        output_integers + base + 4, mask=active, other=0
    ).to(tl.float32) * (1.0 / 65536.0)
    phase_boxes = renderer_integers + tl.load(renderer_integers + 8)
    active &= overflow == 0
    lane = tl.arange(0, BLOCK)
    expansion = tl.ceil(
        tl.maximum(tl.abs(shift_x), tl.abs(shift_y)) + 1.0
    ).to(tl.int64)
    leaf = lane
    filling_leaves = active & (leaf < leaf_capacity)
    while tl.sum(filling_leaves.to(tl.int32), axis=0) > 0:
        valid_glyph = filling_leaves & (leaf < glyph_count)
        glyph_record = base + HEADER_WIDTH_TL + leaf * GLYPH_WIDTH_TL
        phase_glyph = tl.load(
            output_integers + glyph_record, mask=valid_glyph, other=0
        )
        glyph_left = tl.load(
            output_integers + glyph_record + 1,
            mask=valid_glyph,
            other=0,
        )
        glyph_top = tl.load(
            output_integers + glyph_record + 2,
            mask=valid_glyph,
            other=0,
        )
        phase_box = phase_boxes + phase_glyph * 6
        glyph_width = tl.load(phase_box + 4, mask=valid_glyph, other=0)
        glyph_height = tl.load(phase_box + 5, mask=valid_glyph, other=0)
        node = base + tree_offset + (
            leaf_capacity + leaf
        ) * BVH_WIDTH_TL
        tl.store(
            output_integers + node,
            tl.where(valid_glyph, glyph_top - expansion, 1 << 30),
            mask=filling_leaves,
        )
        tl.store(
            output_integers + node + 1,
            tl.where(valid_glyph, glyph_left - expansion, 1 << 30),
            mask=filling_leaves,
        )
        tl.store(
            output_integers + node + 2,
            tl.where(
                valid_glyph,
                glyph_top + glyph_height + expansion,
                -(1 << 30),
            ),
            mask=filling_leaves,
        )
        tl.store(
            output_integers + node + 3,
            tl.where(
                valid_glyph,
                glyph_left + glyph_width + expansion,
                -(1 << 30),
            ),
            mask=filling_leaves,
        )
        leaf += BLOCK
        filling_leaves = active & (leaf < leaf_capacity)
    tl.debug_barrier()
    level_width = leaf_capacity // 2
    while level_width > 0:
        rank = lane
        reducing = active & (rank < level_width)
        while tl.sum(reducing.to(tl.int32), axis=0) > 0:
            parent = level_width + rank
            node = base + tree_offset + parent * BVH_WIDTH_TL
            left_child = base + tree_offset + parent * 2 * BVH_WIDTH_TL
            right_child = left_child + BVH_WIDTH_TL
            tl.store(
                output_integers + node,
                tl.minimum(
                    tl.load(
                        output_integers + left_child,
                        mask=reducing,
                        other=1 << 30,
                    ),
                    tl.load(
                        output_integers + right_child,
                        mask=reducing,
                        other=1 << 30,
                    ),
                ),
                mask=reducing,
            )
            tl.store(
                output_integers + node + 1,
                tl.minimum(
                    tl.load(
                        output_integers + left_child + 1,
                        mask=reducing,
                        other=1 << 30,
                    ),
                    tl.load(
                        output_integers + right_child + 1,
                        mask=reducing,
                        other=1 << 30,
                    ),
                ),
                mask=reducing,
            )
            tl.store(
                output_integers + node + 2,
                tl.maximum(
                    tl.load(
                        output_integers + left_child + 2,
                        mask=reducing,
                        other=-(1 << 30),
                    ),
                    tl.load(
                        output_integers + right_child + 2,
                        mask=reducing,
                        other=-(1 << 30),
                    ),
                ),
                mask=reducing,
            )
            tl.store(
                output_integers + node + 3,
                tl.maximum(
                    tl.load(
                        output_integers + left_child + 3,
                        mask=reducing,
                        other=-(1 << 30),
                    ),
                    tl.load(
                        output_integers + right_child + 3,
                        mask=reducing,
                        other=-(1 << 30),
                    ),
                ),
                mask=reducing,
            )
            rank += BLOCK
            reducing = active & (rank < level_width)
        # Parents at the next level consume values written by every warp in
        # this CTA.  No inter-document or inter-CTA dependency exists.
        tl.debug_barrier()
        level_width //= 2


def _cuda(
    sample_ids,
    document_kind_ids,
    image_sizes,
    source_bytes,
    source_offsets,
    source_family_ids,
    document_integer_values,
    document_integer_offsets,
    renderer_float_values,
    renderer_integer_values,
    sampling_seed,
    dragon_kind,
    text_kind,
    output_parameters,
    output_artifact_ids,
):
    # One story is one independent authoring transaction.  Packing an entire
    # batch into the vector lanes of one Triton program serialized every
    # variable-length word, line, glyph, and BVH loop behind a single CTA.
    # Give each document its own CTA so the accelerator schedules complete
    # stories in parallel; the kernel body and its output addresses are
    # otherwise identical.
    block = 1
    _author_complete_story_kernel[(triton.cdiv(sample_ids.shape[0], block),)](
        sample_ids,
        document_kind_ids,
        image_sizes,
        source_bytes,
        source_offsets,
        renderer_float_values,
        renderer_integer_values,
        document_integer_values,
        document_integer_offsets,
        output_artifact_ids,
        documents=sample_ids.shape[0],
        output_capacity=document_integer_values.shape[0],
        sampling_seed=sampling_seed,
        text_kind=text_kind,
        block=block,
        num_warps=1,
    )
    _build_text_bvh_parents_kernel[(sample_ids.shape[0],)](
        document_kind_ids,
        renderer_integer_values,
        document_integer_values,
        document_integer_offsets,
        documents=sample_ids.shape[0],
        text_kind=text_kind,
        BLOCK=256,
        num_warps=8,
    )


_CUDA = torch.library.Library("attn_demo_sparse_renderer", "IMPL", "CUDA")
_CUDA.impl("text", _cuda)


def pack_integer_artifact(
    glyphs,
    background_styles,
    foreground_rgb,
    policy_integer_values,
    candidate_scale_values,
    candidate_scale_offsets,
):
    font_size_values = glyphs.font_sizes.reshape(-1).tolist()
    descending_size_order = torch.tensor(
        sorted(
            range(len(font_size_values)),
            key=lambda index: (-font_size_values[index], index),
        ),
        dtype=torch.int64,
    )
    phase_boxes = glyphs.glyph_phase_boxes.reshape(-1, 6).to(torch.int64)
    phase_widths = phase_boxes[:, 4].clamp_min(0)
    phase_heights = phase_boxes[:, 5].clamp_min(0)
    dense_counts = phase_widths * phase_heights
    dense_offsets = torch.cat((
        torch.zeros(1, dtype=torch.int64),
        dense_counts.cumsum(0),
    ))
    dense_alpha = torch.zeros(
        int(dense_offsets[-1]), dtype=torch.int64
    )
    sparse_counts = glyphs.glyph_phase_coverage_offsets.diff().to(
        torch.int64
    )
    sparse_phases = torch.repeat_interleave(
        torch.arange(phase_boxes.shape[0], dtype=torch.int64),
        sparse_counts,
    )
    dense_positions = (
        dense_offsets.index_select(0, sparse_phases)
        + glyphs.coverage_y.to(torch.int64)
        * phase_widths.index_select(0, sparse_phases)
        + glyphs.coverage_x.to(torch.int64)
    )
    dense_alpha.index_copy_(
        0, dense_positions, glyphs.coverage_alpha.to(torch.int64)
    )
    arrays = (
        glyphs.font_sizes,
        glyphs.glyph_advances_q6,
        glyphs.pair_advances_q6,
        glyphs.glyph_layout_boxes,
        glyphs.glyph_phase_boxes,
        glyphs.glyph_phase_coverage_offsets,
        glyphs.coverage_y,
        glyphs.coverage_x,
        glyphs.coverage_alpha,
        torch.empty(0, dtype=torch.int64),
        background_styles,
        foreground_rgb,
        descending_size_order,
        policy_integer_values,
        candidate_scale_values,
        candidate_scale_offsets,
        dense_offsets,
        dense_alpha,
    )
    offsets = []
    cursor = DESCRIPTOR_WIDTH
    flattened = []
    for values in arrays:
        values = values.reshape(-1).to(torch.int64)
        offsets.append(cursor)
        cursor += values.numel()
        flattened.append(values)
    descriptor = torch.zeros(DESCRIPTOR_WIDTH, dtype=torch.int64)
    descriptor[:4] = torch.tensor(
        (glyphs.size_count, glyphs.face_count, glyphs.codepoint_count, glyphs.phase_count)
    )
    descriptor[4:16] = torch.tensor(offsets[:12])
    descriptor[16:19] = torch.tensor((0, background_styles.numel(), foreground_rgb.shape[0]))
    descriptor[22] = offsets[12]
    descriptor[23] = policy_integer_values.shape[0]
    descriptor[24] = offsets[13]
    descriptor[27] = offsets[14]
    descriptor[28] = offsets[15]
    descriptor[29] = offsets[16]
    descriptor[30] = offsets[17]
    return torch.cat((descriptor, *flattened))


def binding(device, source) -> SparseDocumentRendererBinding:
    policies = pack_layout_distribution(
        source.layout_distribution,
        device="cpu",
        integer_dtype=torch.int64,
        scalar_dtype=torch.float32,
    )
    artifact = pack_integer_artifact(
        source.glyphs,
        source.background_styles,
        source.foreground_rgb,
        policies.integer_values,
        policies.candidate_scale_values,
        policies.candidate_scale_offsets,
    ).to(device, non_blocking=True)
    artifact[19] = source.chromatic_delay_pixels.numel()
    artifact[20] = round(source.chromatic_contrast * 65536.0)
    artifact[21] = 1 if source.background_style_weighted else 0
    common_float_count = 2 + source.chromatic_delay_pixels.numel()
    policy_float_offset = common_float_count
    background_threshold_offset = (
        policy_float_offset + policies.float_values.numel()
    )
    artifact[25] = policy_float_offset
    artifact[26] = background_threshold_offset
    floats = torch.cat((
        torch.tensor(
            (source.chromatic_contrast, source.chromatic_probability),
            dtype=torch.float32,
        ),
        source.chromatic_delay_pixels.to(torch.float32),
        policies.float_values.reshape(-1),
        source.background_style_thresholds.to(torch.float32),
    )).to(device, non_blocking=True)
    return SparseDocumentRendererBinding(
        operation=torch.ops.attn_demo_sparse_renderer.text,
        float_values=floats,
        integer_values=artifact,
        sampling_seed=source.sampling_seed,
    )


__all__ = ["binding", "pack_integer_artifact"]
