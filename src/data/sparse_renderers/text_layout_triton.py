"""Complete-story text layout into caller-owned sparse glyph records."""

import triton
import triton.language as tl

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
def author_complete_story_out(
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

__all__ = ["author_complete_story_out"]
