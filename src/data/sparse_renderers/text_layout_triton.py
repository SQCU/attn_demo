"""Parallel byte, word, glyph, and policy relations for sparse text layout."""

import triton
import triton.language as tl

from src.data.finite_schedule import TAU
from src.data.source_sampling import mix_uint64_tl, right_closed_counter_uniforms_tl
from src.data.tinystories_source import TINYSTORIES_DRAW_STREAM_STRIDE

from ..ragged_search_triton import find_lower_bound, find_ragged_segment

_TAU_TL = tl.constexpr(TAU)


@triton.jit
def _draw(identity, seed, stream):
    stride = tl.full(identity.shape, TINYSTORIES_DRAW_STREAM_STRIDE, tl.int64).to(tl.uint64)
    return mix_uint64_tl(identity ^ seed ^ (stream.to(tl.uint64) * stride))


@triton.jit
def _active_document_bytes(
    source_offsets,
    active_documents,
    record_capacity,
    documents,
    BLOCK: tl.constexpr,
):
    byte = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = byte < record_capacity
    logical_stop = tl.load(source_offsets + documents)
    live = physical & (byte < logical_stop)
    document = find_ragged_segment(source_offsets, documents, byte, live)
    active = live & (
        tl.load(active_documents + document, mask=live, other=0) != 0
    )
    return byte, physical, document, active


@triton.jit
def _ascii_glyph_code(codepoint):
    return tl.maximum(0, tl.minimum(codepoint.to(tl.int64) - 32, 94))


@triton.jit
def _q6_to_pixels(value_q6):
    return (value_q6 + 32) // 64


@triton.jit
def _line_height(font_size, line_spacing):
    return tl.maximum(
        font_size + 2,
        tl.floor(font_size.to(tl.float32) * line_spacing + 0.5).to(tl.int64),
    )


@triton.jit
def _glyph_pair_advance_q6(
    source_bytes,
    glyph_advances_q6,
    pair_advances_q6,
    byte,
    stop,
    style,
    active,
):
    codepoint = tl.load(source_bytes + byte, mask=active, other=32).to(tl.int64)
    glyph = style * 95 + _ascii_glyph_code(codepoint)
    following = byte + 1
    has_next = active & (following < stop)
    next_code = _ascii_glyph_code(
        tl.load(source_bytes + following, mask=has_next, other=32)
    )
    advance_q6 = tl.where(
        has_next,
        tl.load(pair_advances_q6 + glyph * 95 + next_code, mask=active, other=0),
        tl.load(glyph_advances_q6 + glyph, mask=active, other=0),
    ).to(tl.int64)
    return codepoint, advance_q6


@triton.jit
def _phase_glyph_index(source_bytes, styles, byte, document, x_q6, mask):
    code = _ascii_glyph_code(tl.load(source_bytes + byte, mask=mask, other=32))
    style = tl.load(styles + document, mask=mask, other=0)
    return (style * 95 + code) * 64 + (x_q6 & 63)


@triton.jit
def _character_line_x_q6(prefix, byte, line_start, active):
    """Subtract global prefixes at the same boundary, including line starts."""

    before_byte = tl.load(prefix + byte - 1, active & (byte > 0), other=0)
    before_line = tl.load(prefix + line_start - 1, active & (line_start > 0), other=0)
    return before_byte - before_line


@triton.jit
def _word_width(source, start, stop, style, advances, pairs, active):
    cursor = start
    width_q6 = tl.zeros(start.shape, tl.int64)
    running = active & (cursor < stop)
    while tl.sum(running.to(tl.int32), axis=0) > 0:
        _codepoint, advance_q6 = _glyph_pair_advance_q6(
            source, advances, pairs, cursor, stop, style, running,
        )
        width_q6 += tl.where(running, advance_q6, 0)
        cursor += 1
        running = active & (cursor < stop)
    return _q6_to_pixels(width_q6)


@triton.jit
def _font_size_index(font_sizes, size_count, candidate_size, active):
    index = tl.zeros(candidate_size.shape, tl.int64)
    searching = active & (index + 1 < size_count)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        present = tl.load(font_sizes + index, mask=searching, other=0).to(tl.int64)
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
        "sampling_seed",
        "size_count",
        "face_count",
        "foreground_count",
        "chromatic_delay_count",
        "policy_count",
        "policy_integer_width",
        "policy_float_width",
    ]
)
def prepare_text_documents_out(
    sample_ids,
    scene_sizes,
    source_bytes,
    source_offsets,
    font_sizes,
    glyph_advances_q6,
    pair_advances_q6,
    foreground_rgb,
    descending_size_order,
    policy_integers,
    policy_floats,
    candidate_scales,
    candidate_scale_offsets,
    chromatic_delays,
    chromatic_probability,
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
    document_foregrounds,
    shift_x_q16,
    shift_y_q16,
    heights,
    widths,
    record_starts,
    record_stops,
    documents,
    sampling_seed,
    size_count,
    face_count,
    foreground_count,
    chromatic_delay_count,
    policy_count,
    policy_integer_width,
    policy_float_width,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    active = live
    identity = tl.load(sample_ids + document, mask=active, other=0).to(tl.uint64)
    policy_uniform = right_closed_counter_uniforms_tl(
        identity, sampling_seed, tl.full(identity.shape, 13, tl.int64), tl.zeros(identity.shape, tl.uint64)
    ).to(tl.float32)
    policy = find_lower_bound(
        policy_floats,
        0,
        tl.maximum(policy_count - 1, 0),
        policy_uniform,
        active,
        stride=policy_float_width,
        INCLUSIVE=True,
    )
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
    foreground_index = (
        _draw(identity, sampling_seed, tl.full(identity.shape, 6, tl.int64))
        % foreground_count.to(tl.uint64)
    ).to(tl.int64)
    red = tl.load(foreground_rgb + foreground_index * 3, mask=active, other=0)
    green = tl.load(foreground_rgb + foreground_index * 3 + 1, mask=active, other=0)
    blue = tl.load(foreground_rgb + foreground_index * 3 + 2, mask=active, other=0)
    foreground = red | (green << 8) | (blue << 16)

    probability = tl.load(
        chromatic_probability,
        mask=chromatic_delay_count > 0,
        other=0.0,
    )
    apply_chromatic = active & (chromatic_delay_count > 0) & (
        right_closed_counter_uniforms_tl(
            identity, sampling_seed, tl.full(identity.shape, 15, tl.int64), tl.zeros(identity.shape, tl.uint64)
        ).to(tl.float32)
        < probability
    )
    delay_index = (
        _draw(identity, sampling_seed, tl.full(identity.shape, 11, tl.int64))
        % tl.maximum(chromatic_delay_count, 1).to(tl.uint64)
    ).to(tl.int64)
    delay = tl.load(chromatic_delays + delay_index, mask=apply_chromatic, other=0.0)
    angle = right_closed_counter_uniforms_tl(
        identity, sampling_seed, tl.full(identity.shape, 12, tl.int64), tl.zeros(identity.shape, tl.uint64)
    ).to(tl.float32) * _TAU_TL
    shift_x = tl.where(apply_chromatic, delay * tl.cos(angle), 0.0)
    shift_y = tl.where(apply_chromatic, delay * tl.sin(angle), 0.0)

    record_start = tl.load(source_offsets + document, mask=active, other=0).to(tl.int64)
    record_stop = tl.load(source_offsets + document + 1, mask=active, other=0).to(tl.int64)
    authored_height = tl.load(scene_sizes + document * 2, mask=active, other=1)
    authored_width = tl.load(scene_sizes + document * 2 + 1, mask=active, other=1)
    domain_height = tl.full(document.shape, 65536, tl.int64)
    domain_width = tl.floor(
        domain_height.to(tl.float32)
        * authored_width.to(tl.float32)
        / tl.maximum(authored_height, 1).to(tl.float32)
        + 0.5
    ).to(tl.int64)
    height = tl.where(coordinate_basis == 1, authored_height, domain_height)
    width = tl.where(coordinate_basis == 1, authored_width, domain_width)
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
    area_uniform = right_closed_counter_uniforms_tl(
        identity, sampling_seed, tl.full(identity.shape, 14, tl.int64), tl.zeros(identity.shape, tl.uint64)
    ).to(tl.float32)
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
        trial_height = _line_height(trial_size, line_spacing)
        trial_space = _q6_to_pixels(
            tl.load(glyph_advances_q6 + trial_style * 95, mask=selecting, other=64)
        )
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
    line_height = _line_height(font_size, line_spacing)
    space_width = _q6_to_pixels(
        tl.load(glyph_advances_q6 + style * 95, mask=active, other=64).to(tl.int64)
    )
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
    tl.store(document_foregrounds + document, foreground, mask=live)
    tl.store(shift_x_q16 + document, (shift_x * 65536.0).to(tl.int64), mask=live)
    tl.store(shift_y_q16 + document, (shift_y * 65536.0).to(tl.int64), mask=live)
    tl.store(heights + document, height, mask=live)
    tl.store(widths + document, width, mask=live)
    tl.store(record_starts + document, record_start, mask=live)
    tl.store(record_stops + document, record_stop, mask=live)


@triton.jit(
    do_not_specialize=["record_capacity", "documents"],
    do_not_specialize_on_alignment=["record_capacity"],
)
def measure_text_characters_out(
    source_bytes,
    source_offsets,
    glyph_advances_q6,
    pair_advances_q6,
    active_documents,
    styles,
    record_starts,
    record_stops,
    character_advance_q6,
    character_pixel_advance,
    character_word_flags,
    record_capacity,
    documents,
    BLOCK: tl.constexpr,
):
    byte, physical, document, active = _active_document_bytes(
        source_offsets, active_documents, record_capacity, documents, BLOCK,
    )
    record_start = tl.load(record_starts + document, mask=active, other=0)
    record_stop = tl.load(record_stops + document, mask=active, other=0)
    active &= (byte >= record_start) & (byte < record_stop)
    style = tl.load(styles + document, mask=active, other=0)
    codepoint, advance_q6 = _glyph_pair_advance_q6(
        source_bytes, glyph_advances_q6, pair_advances_q6,
        byte, record_stop, style, active,
    )
    previous_is_space = (byte == record_start) | (
        tl.load(
            source_bytes + byte - 1,
            mask=active & (byte > record_start),
            other=32,
        ) == 32
    )
    word_start = active & (codepoint != 32) & previous_is_space
    tl.store(character_advance_q6 + byte, tl.where(active, advance_q6, 0), mask=physical)
    tl.store(
        character_pixel_advance + byte,
        tl.where(active, _q6_to_pixels(advance_q6), 0),
        mask=physical,
    )
    tl.store(character_word_flags + byte, word_start.to(tl.int64), mask=physical)


@triton.jit(
    do_not_specialize=["record_capacity", "word_capacity", "documents"],
    do_not_specialize_on_alignment=["record_capacity", "word_capacity"],
)
def publish_text_word_starts_out(
    source_offsets,
    active_documents,
    record_starts,
    record_stops,
    character_word_prefix,
    word_starts,
    record_capacity,
    word_capacity,
    documents,
    BLOCK: tl.constexpr,
):
    byte, _physical, document, active = _active_document_bytes(
        source_offsets, active_documents, record_capacity, documents, BLOCK,
    )
    record_start = tl.load(record_starts + document, mask=active, other=0)
    record_stop = tl.load(record_stops + document, mask=active, other=0)
    active &= (byte >= record_start) & (byte < record_stop)
    prefix = tl.load(character_word_prefix + byte, mask=active, other=0)
    previous = tl.load(
        character_word_prefix + byte - 1,
        mask=active & (byte > 0),
        other=0,
    )
    starts = active & (prefix > previous)
    word = prefix - 1
    tl.store(word_starts + word, byte, mask=starts & (word < word_capacity))


@triton.jit(
    do_not_specialize=["record_capacity", "word_capacity", "documents"],
    do_not_specialize_on_alignment=["record_capacity", "word_capacity"],
)
def publish_text_word_stops_out(
    source_bytes,
    source_offsets,
    active_documents,
    record_starts,
    record_stops,
    character_advance_prefix_q6,
    character_word_prefix,
    word_starts,
    word_stops,
    word_widths,
    record_capacity,
    word_capacity,
    documents,
    BLOCK: tl.constexpr,
):
    byte, _physical, document, active = _active_document_bytes(
        source_offsets, active_documents, record_capacity, documents, BLOCK,
    )
    record_start = tl.load(record_starts + document, mask=active, other=0)
    record_stop = tl.load(record_stops + document, mask=active, other=0)
    active &= (byte >= record_start) & (byte < record_stop)
    codepoint = tl.load(source_bytes + byte, mask=active, other=32)
    following_is_space = (byte + 1 == record_stop) | (
        tl.load(
            source_bytes + byte + 1,
            mask=active & (byte + 1 < record_stop),
            other=32,
        ) == 32
    )
    stops = active & (codepoint != 32) & following_is_space
    prefix = tl.load(character_word_prefix + byte, mask=stops, other=0)
    word = prefix - 1
    valid = stops & (word >= 0) & (word < word_capacity)
    start = tl.load(word_starts + word, mask=valid, other=0)
    before_start = tl.load(
        character_advance_prefix_q6 + start - 1,
        mask=valid & (start > 0),
        other=0,
    )
    through_stop = tl.load(character_advance_prefix_q6 + byte, mask=valid, other=0)
    tl.store(word_stops + word, byte + 1, mask=valid)
    tl.store(word_widths + word, _q6_to_pixels(through_stop - before_start), mask=valid)


@triton.jit(do_not_specialize=["documents"])
def publish_document_word_ranges_out(
    source_offsets,
    active_documents,
    character_word_prefix,
    document_word_starts,
    document_word_stops,
    documents,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    active = live & (tl.load(active_documents + document, mask=live, other=0) != 0)
    start = tl.load(source_offsets + document, mask=active, other=0)
    stop = tl.load(source_offsets + document + 1, mask=active, other=0)
    word_start = tl.load(
        character_word_prefix + start - 1,
        mask=active & (start > 0),
        other=0,
    )
    word_stop = tl.load(
        character_word_prefix + stop - 1,
        mask=active & (stop > start),
        other=word_start,
    )
    tl.store(document_word_starts + document, word_start, mask=live)
    tl.store(document_word_stops + document, word_stop, mask=live)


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
    active = live & (tl.load(active_documents + document, mask=live, other=0) != 0)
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


@triton.jit(do_not_specialize=["documents", "sampling_seed"])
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
    output_offsets,
    documents,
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
    width_scale = div_width.to(tl.float32) / tl.maximum(maximum_line_width, 1).to(tl.float32)
    height_scale = div_height.to(tl.float32) / tl.maximum(text_height, 1).to(tl.float32)
    coordinate_basis = tl.load(coordinate_bases + document, mask=active, other=0)
    glyph_scale = tl.where(
        coordinate_basis == 1, 1.0, tl.minimum(width_scale, height_scale)
    )
    rendered_width = tl.ceil(maximum_line_width.to(tl.float32) * glyph_scale).to(tl.int64)
    rendered_height = tl.ceil(text_height.to(tl.float32) * glyph_scale).to(tl.int64)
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
    base = tl.load(output_offsets + document, mask=active, other=0)
    tl.store(output_integers + base, 0, mask=active)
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


@triton.jit(
    do_not_specialize=["record_capacity", "documents"],
    do_not_specialize_on_alignment=["record_capacity"],
)
def measure_text_glyphs_out(
    source_bytes,
    source_offsets,
    glyph_phase_boxes,
    active_documents,
    styles,
    record_starts,
    consumed_terminals,
    document_word_starts,
    document_word_stops,
    character_advance_prefix_q6,
    character_word_prefix,
    character_glyph_flags,
    word_lines,
    line_starts,
    record_capacity,
    documents,
    BLOCK: tl.constexpr,
):
    byte, physical, document, active = _active_document_bytes(
        source_offsets, active_documents, record_capacity, documents, BLOCK,
    )
    record_start = tl.load(record_starts + document, mask=active, other=0)
    consumed = tl.load(consumed_terminals + document, mask=active, other=0)
    active &= (byte >= record_start) & (byte < consumed)
    word = tl.load(character_word_prefix + byte, mask=active, other=0) - 1
    word_start = tl.load(document_word_starts + document, mask=active, other=0)
    word_stop = tl.load(document_word_stops + document, mask=active, other=0)
    active &= (word >= word_start) & (word < word_stop)
    line = tl.load(word_lines + word, mask=active, other=0)
    line_start = tl.load(line_starts + word_start + line, mask=active, other=0)
    x_q6 = _character_line_x_q6(
        character_advance_prefix_q6, byte, line_start, active,
    )
    phase_glyph = _phase_glyph_index(
        source_bytes, styles, byte, document, x_q6, active,
    )
    phase_box = glyph_phase_boxes + phase_glyph * 6
    emit = active & (tl.load(phase_box + 4, mask=active, other=0) > 0) & (
        tl.load(phase_box + 5, mask=active, other=0) > 0
    )
    tl.store(character_glyph_flags + byte, emit.to(tl.int64), mask=physical)


@triton.jit(
    do_not_specialize=["record_capacity", "documents"],
    do_not_specialize_on_alignment=["record_capacity"],
)
def publish_text_glyphs_out(
    source_bytes,
    source_offsets,
    glyph_phase_boxes,
    active_documents,
    styles,
    line_heights,
    record_starts,
    consumed_terminals,
    document_word_starts,
    character_advance_prefix_q6,
    character_word_prefix,
    character_glyph_prefix,
    word_lines,
    line_starts,
    output_integers,
    output_offsets,
    record_capacity,
    documents,
    BLOCK: tl.constexpr,
):
    byte, _physical, document, active = _active_document_bytes(
        source_offsets, active_documents, record_capacity, documents, BLOCK,
    )
    record_start = tl.load(record_starts + document, mask=active, other=0)
    consumed = tl.load(consumed_terminals + document, mask=active, other=0)
    prefix = tl.load(character_glyph_prefix + byte, mask=active, other=0)
    previous = tl.load(
        character_glyph_prefix + byte - 1,
        mask=active & (byte > 0),
        other=0,
    )
    emit = active & (byte >= record_start) & (byte < consumed) & (prefix > previous)
    document_prefix = tl.load(
        character_glyph_prefix + record_start - 1,
        mask=emit & (record_start > 0),
        other=0,
    )
    glyph_index = prefix - document_prefix - 1
    word = tl.load(character_word_prefix + byte, mask=emit, other=0) - 1
    word_start = tl.load(document_word_starts + document, mask=emit, other=0)
    line = tl.load(word_lines + word, mask=emit, other=0)
    line_start = tl.load(line_starts + word_start + line, mask=emit, other=0)
    x_q6 = _character_line_x_q6(
        character_advance_prefix_q6, byte, line_start, emit,
    )
    phase_glyph = _phase_glyph_index(
        source_bytes, styles, byte, document, x_q6, emit,
    )
    phase_box = glyph_phase_boxes + phase_glyph * 6
    base = tl.load(output_offsets + document, mask=emit, other=0)
    record = base + 15 + glyph_index * 3
    tl.store(output_integers + record, phase_glyph, mask=emit)
    tl.store(
        output_integers + record + 1,
        x_q6 // 64 + tl.load(phase_box, mask=emit, other=0),
        mask=emit,
    )
    tl.store(
        output_integers + record + 2,
        line * tl.load(line_heights + document, mask=emit, other=0)
        + tl.load(phase_box + 1, mask=emit, other=0),
        mask=emit,
    )


@triton.jit(do_not_specialize=["documents"])
def publish_text_glyph_counts_out(
    character_glyph_prefix,
    active_documents,
    record_starts,
    consumed_terminals,
    output_integers,
    output_offsets,
    documents,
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
    base = tl.load(output_offsets + document, mask=active, other=0)
    stop = tl.load(output_offsets + document + 1, mask=active, other=base)
    overflow = required_end > stop - base
    tl.store(output_integers + base + 2, glyph_count, mask=active)
    tl.store(output_integers + base + 5, leaf_capacity, mask=active)
    tl.store(output_integers + base + 6, tree_offset, mask=active)
    tl.store(output_integers + base + 11, overflow.to(tl.int64), mask=active)


__all__ = [
    "finalize_text_documents_out",
    "finalize_text_target_widths_out",
    "measure_text_characters_out",
    "measure_text_glyphs_out",
    "pack_text_lines_out",
    "prepare_text_documents_out",
    "publish_document_word_ranges_out",
    "publish_text_glyph_counts_out",
    "publish_text_glyphs_out",
    "publish_text_word_starts_out",
    "publish_text_word_stops_out",
]
