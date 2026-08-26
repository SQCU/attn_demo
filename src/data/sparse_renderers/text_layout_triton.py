"""Document policy and ordered word packing for segmented text layout."""

import triton
import triton.language as tl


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
        next_code = tl.load(source + following, mask=has_next, other=32).to(
            tl.int64
        ) - 32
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
    """Exact configured discrete-first-fit leaf; ordinary layout bypasses it."""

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
                )
                == 32
            )
        word_start = cursor
        finding_word_end = running & (cursor < record_stop) & (
            tl.load(
                source + cursor,
                mask=running & (cursor < record_stop),
                other=32,
            )
            != 32
        )
        while tl.sum(finding_word_end.to(tl.int32), axis=0) > 0:
            cursor += finding_word_end.to(tl.int64)
            finding_word_end = running & (cursor < record_stop) & (
                tl.load(
                    source + cursor,
                    mask=running & (cursor < record_stop),
                    other=32,
                )
                != 32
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
        line_stop = tl.where(running & (word_stop > word_start), word_stop, line_stop)
        line_width = tl.where(wraps, word_width, candidate_width)
        running = active & (cursor < record_stop)
    line_count += (active & (line_stop > line_start)).to(tl.int64)
    return active & (line_count * line_height <= target_height)


@triton.jit(
    do_not_specialize=[
        "documents",
        "output_capacity",
        "sampling_seed",
        "text_kind",
        "size_count",
        "face_count",
        "background_count",
        "foreground_count",
        "chromatic_delay_count",
        "policy_count",
        "policy_integer_width",
        "policy_float_width",
    ]
)
def prepare_text_documents_out(
    sample_ids,
    kind_ids,
    image_sizes,
    source_bytes,
    source_offsets,
    font_sizes,
    glyph_advances_q6,
    pair_advances_q6,
    background_styles,
    foreground_rgb,
    descending_size_order,
    policy_integers,
    policy_floats,
    background_thresholds,
    candidate_scales,
    candidate_scale_offsets,
    chromatic_delays,
    chromatic_probability,
    weighted_backgrounds,
    active_documents,
    styles,
    line_heights,
    space_widths,
    target_widths,
    coordinate_bases,
    content_policies,
    div_widths,
    div_heights,
    margins,
    origin_policies,
    div_policies,
    document_backgrounds,
    document_foregrounds,
    shift_x_q16,
    shift_y_q16,
    heights,
    widths,
    record_starts,
    record_stops,
    output_offsets,
    output_artifact_ids,
    documents,
    output_capacity,
    sampling_seed,
    text_kind,
    size_count,
    face_count,
    background_count,
    foreground_count,
    chromatic_delay_count,
    policy_count,
    policy_integer_width,
    policy_float_width,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    active = live & (tl.load(kind_ids + document, mask=live, other=0) == text_kind)
    identity = tl.load(sample_ids + document, mask=active, other=0).to(tl.uint64)
    stride = output_capacity // documents
    tl.store(output_offsets + document, document * stride, mask=live)
    tl.store(
        output_offsets + document + 1,
        (document + 1) * stride,
        mask=live,
    )

    policy_uniform = _uniform(
        identity, sampling_seed, tl.full(identity.shape, 13, tl.int64)
    )
    policy = tl.zeros(document.shape, tl.int64)
    selecting_policy = active & (policy + 1 < policy_count)
    while tl.sum(selecting_policy.to(tl.int32), axis=0) > 0:
        threshold = tl.load(
            policy_floats + policy * policy_float_width,
            mask=selecting_policy,
            other=1.0,
        )
        advance = selecting_policy & (policy_uniform >= threshold)
        policy += advance.to(tl.int64)
        selecting_policy = advance & (policy + 1 < policy_count)
    policy_integer = policy_integers + policy * policy_integer_width
    policy_float = policy_floats + policy * policy_float_width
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
    weighted = tl.load(weighted_backgrounds).to(tl.int64)
    selecting_background = active & (weighted != 0) & (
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
        weighted != 0, background_slot, uniform_background
    )
    background = tl.load(background_styles + background_index, mask=active, other=0)
    foreground_index = (
        _draw(identity, sampling_seed, tl.full(identity.shape, 6, tl.int64))
        % foreground_count.to(tl.uint64)
    ).to(tl.int64)
    red = tl.load(foreground_rgb + foreground_index * 3, mask=active, other=0)
    green = tl.load(foreground_rgb + foreground_index * 3 + 1, mask=active, other=0)
    blue = tl.load(foreground_rgb + foreground_index * 3 + 2, mask=active, other=0)
    foreground = red | (green << 8) | (blue << 16)

    shift_x = tl.zeros(document.shape, tl.float32)
    shift_y = tl.zeros(document.shape, tl.float32)
    probability = tl.load(
        chromatic_probability,
        mask=chromatic_delay_count > 0,
        other=0.0,
    )
    apply_chromatic = active & (chromatic_delay_count > 0) & (
        _uniform(identity, sampling_seed, tl.full(identity.shape, 15, tl.int64))
        < probability
    )
    delay_index = (
        _draw(identity, sampling_seed, tl.full(identity.shape, 11, tl.int64))
        % tl.maximum(chromatic_delay_count, 1).to(tl.uint64)
    ).to(tl.int64)
    delay = tl.load(
        chromatic_delays + delay_index,
        mask=apply_chromatic,
        other=0.0,
    )
    angle = _uniform(
        identity, sampling_seed, tl.full(identity.shape, 12, tl.int64)
    ) * 6.283185307179586
    shift_x = tl.where(apply_chromatic, delay * tl.cos(angle), 0.0)
    shift_y = tl.where(apply_chromatic, delay * tl.sin(angle), 0.0)

    record_start = tl.load(source_offsets + document, mask=active, other=0).to(
        tl.int64
    )
    record_stop = tl.load(source_offsets + document + 1, mask=active, other=0).to(
        tl.int64
    )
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
        tl.maximum(margin_fraction, tl.floor(padding_units + 0.5).to(tl.int64)),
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
    scale_start = tl.load(candidate_scale_offsets + policy, mask=active, other=0)
    scale_stop = tl.load(candidate_scale_offsets + policy + 1, mask=active, other=0)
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
    production_size = tl.load(descending_size_order).to(tl.int64) + tl.zeros(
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
        trial_index = _font_size_index(font_sizes, size_count, trial_size, selecting)
        trial_style = face * size_count + trial_index
        trial_height = tl.maximum(
            trial_size + 2,
            tl.floor(trial_size.to(tl.float32) * line_spacing + 0.5).to(tl.int64),
        )
        trial_space = (
            tl.load(glyph_advances_q6 + trial_style * 95, mask=selecting, other=64) + 32
        ) // 64
        fits = _complete_story_fits(
            source_bytes,
            record_start,
            record_stop,
            trial_style,
            glyph_advances_q6,
            pair_advances_q6,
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
    font_size = tl.load(font_sizes + size_index, mask=active, other=1).to(tl.int64)
    line_height = tl.maximum(
        font_size + 2,
        tl.floor(font_size.to(tl.float32) * line_spacing + 0.5).to(tl.int64),
    )
    space_width = (
        tl.load(glyph_advances_q6 + style * 95, mask=active, other=64).to(tl.int64) + 32
    ) // 64
    tl.store(active_documents + document, active.to(tl.int64), mask=live)
    tl.store(styles + document, style, mask=live)
    tl.store(line_heights + document, line_height, mask=live)
    tl.store(space_widths + document, space_width, mask=live)
    tl.store(
        target_widths + document,
        tl.where(coordinate_basis == 1, div_width, minimum_line_em * font_size),
        mask=live,
    )
    tl.store(coordinate_bases + document, coordinate_basis, mask=live)
    tl.store(content_policies + document, content_policy, mask=live)
    tl.store(div_widths + document, div_width, mask=live)
    tl.store(div_heights + document, div_height, mask=live)
    tl.store(margins + document, margin, mask=live)
    tl.store(origin_policies + document, origin_policy, mask=live)
    tl.store(div_policies + document, div_policy, mask=live)
    tl.store(document_backgrounds + document, background, mask=live)
    tl.store(document_foregrounds + document, foreground, mask=live)
    tl.store(shift_x_q16 + document, (shift_x * 65536.0).to(tl.int64), mask=live)
    tl.store(shift_y_q16 + document, (shift_y * 65536.0).to(tl.int64), mask=live)
    tl.store(heights + document, height, mask=live)
    tl.store(widths + document, width, mask=live)
    tl.store(record_starts + document, record_start, mask=live)
    tl.store(record_stops + document, record_stop, mask=live)
    tl.store(output_artifact_ids + document, style * 4 + background, mask=active)


@triton.jit(do_not_specialize=["documents"])
def finalize_text_target_widths_out(
    character_pixel_prefix,
    active_documents,
    record_starts,
    record_stops,
    div_widths,
    div_heights,
    line_heights,
    coordinate_bases,
    target_widths,
    documents,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    active = live & (
        tl.load(active_documents + document, mask=live, other=0) != 0
    )
    start = tl.load(record_starts + document, mask=active, other=0)
    stop = tl.load(record_stops + document, mask=active, other=0)
    through = tl.load(
        character_pixel_prefix + stop - 1,
        mask=active & (stop > start),
        other=0,
    )
    before = tl.load(
        character_pixel_prefix + start - 1,
        mask=active & (start > 0),
        other=0,
    )
    total_width = tl.maximum(through - before, 1)
    div_width = tl.load(div_widths + document, mask=active, other=1)
    div_height = tl.load(div_heights + document, mask=active, other=1)
    line_height = tl.load(line_heights + document, mask=active, other=1)
    balanced = tl.sqrt(
        total_width.to(tl.float32)
        * line_height.to(tl.float32)
        * div_width.to(tl.float32)
        / tl.maximum(div_height, 1).to(tl.float32)
    ).to(tl.int64)
    coordinate_basis = tl.load(coordinate_bases + document, mask=active, other=0)
    minimum_width = tl.load(target_widths + document, mask=active, other=0)
    target = tl.where(
        coordinate_basis == 1,
        div_width,
        tl.maximum(balanced, minimum_width),
    )
    tl.store(target_widths + document, target, mask=active)


@triton.jit(do_not_specialize=["documents", "word_capacity"])
def pack_text_lines_out(
    active_documents,
    document_word_starts,
    document_word_stops,
    target_widths,
    space_widths,
    line_heights,
    div_heights,
    content_policies,
    record_starts,
    maximum_line_widths,
    line_counts,
    consumed_terminals,
    word_starts,
    word_stops,
    word_widths,
    word_lines,
    line_starts,
    documents,
    word_capacity,
):
    document = tl.program_id(0) + tl.arange(0, 1)
    live = document < documents
    active = live & (tl.load(active_documents + document, mask=live, other=0) != 0)
    first_word = tl.load(document_word_starts + document, mask=active, other=0)
    word = first_word
    word_stop = tl.load(document_word_stops + document, mask=active, other=0)
    target_width = tl.load(target_widths + document, mask=active, other=1)
    space_width = tl.load(space_widths + document, mask=active, other=0)
    line_height = tl.load(line_heights + document, mask=active, other=1)
    div_height = tl.load(div_heights + document, mask=active, other=1)
    content_policy = tl.load(content_policies + document, mask=active, other=0)
    line = tl.zeros((1,), tl.int64)
    line_width = tl.zeros((1,), tl.int64)
    maximum_line_width = tl.zeros((1,), tl.int64)
    consumed = tl.load(record_starts + document, mask=active, other=0)
    admitted_word_stop = word
    running = active & (word < word_stop) & (word < word_capacity)
    while tl.sum(running.to(tl.int32), axis=0) > 0:
        width = tl.load(word_widths + word, mask=running, other=0)
        has_line = line_width > 0
        candidate = line_width + tl.where(has_line, space_width, 0) + width
        wraps = running & has_line & (candidate > target_width)
        next_line = line + wraps.to(tl.int64)
        fits = (content_policy == 0) | ((next_line + 1) * line_height <= div_height)
        admit = running & fits
        line_start = tl.load(word_starts + word, mask=admit, other=consumed)
        tl.store(
            line_starts + first_word + next_line,
            line_start,
            mask=admit & (~has_line | wraps),
        )
        tl.store(word_lines + word, next_line, mask=admit)
        maximum_line_width = tl.where(
            admit & wraps,
            tl.maximum(maximum_line_width, line_width),
            maximum_line_width,
        )
        line_width = tl.where(admit & wraps, width, tl.where(admit, candidate, line_width))
        line = tl.where(admit, next_line, line)
        consumed = tl.where(
            admit,
            tl.load(word_stops + word, mask=admit, other=consumed),
            consumed,
        )
        admitted_word_stop += admit.to(tl.int64)
        word += running.to(tl.int64)
        running = admit & (word < word_stop) & (word < word_capacity)
    has_final_line = active & (admitted_word_stop > first_word)
    maximum_line_width = tl.where(
        has_final_line,
        tl.maximum(maximum_line_width, line_width),
        maximum_line_width,
    )
    line_count = tl.where(has_final_line, line + 1, 0)
    tl.store(maximum_line_widths + document, maximum_line_width, mask=live)
    tl.store(line_counts + document, line_count, mask=live)
    tl.store(consumed_terminals + document, consumed, mask=live)
    tl.store(document_word_stops + document, admitted_word_stop, mask=live)


@triton.jit(
    do_not_specialize=["documents", "output_capacity", "sampling_seed"]
)
def finalize_text_documents_out(
    sample_ids,
    active_documents,
    line_counts,
    line_heights,
    maximum_line_widths,
    div_widths,
    div_heights,
    coordinate_bases,
    margins,
    widths,
    heights,
    div_policies,
    origin_policies,
    document_backgrounds,
    document_foregrounds,
    shift_x_q16,
    shift_y_q16,
    content_policies,
    record_stops,
    consumed_terminals,
    glyph_scales_q16,
    text_x_q16,
    text_y_q16,
    output_integers,
    documents,
    output_capacity,
    sampling_seed,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    active = live & (tl.load(active_documents + document, mask=live, other=0) != 0)
    identity = tl.load(sample_ids + document, mask=active, other=0).to(tl.uint64)
    line_count = tl.load(line_counts + document, mask=active, other=0)
    line_height = tl.load(line_heights + document, mask=active, other=1)
    maximum_line_width = tl.load(maximum_line_widths + document, mask=active, other=1)
    div_width = tl.load(div_widths + document, mask=active, other=1)
    div_height = tl.load(div_heights + document, mask=active, other=1)
    text_height = tl.maximum(line_count, 1) * line_height
    width_scale = div_width.to(tl.float32) / tl.maximum(
        maximum_line_width, 1
    ).to(tl.float32)
    height_scale = div_height.to(tl.float32) / tl.maximum(
        text_height, 1
    ).to(tl.float32)
    coordinate_basis = tl.load(coordinate_bases + document, mask=active, other=0)
    glyph_scale = tl.where(
        coordinate_basis == 1, 1.0, tl.minimum(width_scale, height_scale)
    )
    rendered_width = tl.ceil(
        maximum_line_width.to(tl.float32) * glyph_scale
    ).to(tl.int64)
    rendered_height = tl.ceil(text_height.to(tl.float32) * glyph_scale).to(
        tl.int64
    )
    margin = tl.load(margins + document, mask=active, other=0)
    width = tl.load(widths + document, mask=active, other=1)
    height = tl.load(heights + document, mask=active, other=1)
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
    div_policy = tl.load(div_policies + document, mask=active, other=0)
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
    origin_policy = tl.load(origin_policies + document, mask=active, other=0)
    text_x = tl.where(origin_policy == 1, random_text_x, div_x)
    text_y = tl.where(origin_policy == 1, random_text_y, div_y)
    glyph_scale_q16 = tl.floor(glyph_scale * 65536.0 + 0.5).to(tl.int64)
    tl.store(glyph_scales_q16 + document, glyph_scale_q16, mask=active)
    tl.store(text_x_q16 + document, text_x * 65536, mask=active)
    tl.store(text_y_q16 + document, text_y * 65536, mask=active)
    stride = output_capacity // documents
    base = document * stride
    tl.store(output_integers + base, tl.load(document_backgrounds + document, mask=active, other=0), mask=active)
    tl.store(output_integers + base + 1, tl.load(document_foregrounds + document, mask=active, other=0), mask=active)
    tl.store(output_integers + base + 3, tl.load(shift_x_q16 + document, mask=active, other=0), mask=active)
    tl.store(output_integers + base + 4, tl.load(shift_y_q16 + document, mask=active, other=0), mask=active)
    tl.store(output_integers + base + 7, height, mask=active)
    tl.store(output_integers + base + 8, width, mask=active)
    content_policy = tl.load(content_policies + document, mask=active, other=0)
    record_stop = tl.load(record_stops + document, mask=active, other=0)
    consumed = tl.load(consumed_terminals + document, mask=active, other=0)
    tl.store(
        output_integers + base + 9,
        tl.where(content_policy == 0, record_stop, consumed),
        mask=active,
    )
    tl.store(output_integers + base + 10, record_stop, mask=active)
    tl.store(output_integers + base + 12, glyph_scale_q16, mask=active)
    tl.store(output_integers + base + 13, text_x * 65536, mask=active)
    tl.store(output_integers + base + 14, text_y * 65536, mask=active)


@triton.jit(do_not_specialize=["documents", "output_capacity"])
def publish_text_glyph_counts_out(
    character_glyph_prefix,
    active_documents,
    record_starts,
    consumed_terminals,
    output_integers,
    documents,
    output_capacity,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    active = live & (tl.load(active_documents + document, mask=live, other=0) != 0)
    start = tl.load(record_starts + document, mask=active, other=0)
    stop = tl.load(consumed_terminals + document, mask=active, other=0)
    before = tl.load(
        character_glyph_prefix + start - 1,
        mask=active & (start > 0),
        other=0,
    )
    through = tl.load(
        character_glyph_prefix + stop - 1,
        mask=active & (stop > start),
        other=before,
    )
    glyph_count = through - before
    value = tl.maximum(glyph_count - 1, 0).to(tl.int64)
    value |= value >> 1
    value |= value >> 2
    value |= value >> 4
    value |= value >> 8
    value |= value >> 16
    value |= value >> 32
    leaf_capacity = value + 1
    tree_offset = 15 + glyph_count * 3
    required_end = tree_offset + 2 * leaf_capacity * 4
    stride = output_capacity // documents
    overflow = required_end > stride
    base = document * stride
    tl.store(output_integers + base + 2, glyph_count, mask=active)
    tl.store(output_integers + base + 5, leaf_capacity, mask=active)
    tl.store(output_integers + base + 6, tree_offset, mask=active)
    tl.store(output_integers + base + 11, overflow.to(tl.int64), mask=active)


__all__ = [
    "finalize_text_documents_out",
    "finalize_text_target_widths_out",
    "pack_text_lines_out",
    "prepare_text_documents_out",
    "publish_text_glyph_counts_out",
]
