"""Parallel byte, word, and glyph relations for sparse text authoring."""

import triton
import triton.language as tl


@triton.jit
def _find_segment(offsets, segment_count, index, live):
    low = tl.zeros(index.shape, tl.int64)
    high = segment_count.to(tl.int64) + tl.zeros(index.shape, tl.int64)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        stop = tl.load(offsets + middle + 1, mask=searching, other=0)
        before_stop = index < stop
        low = tl.where(searching & ~before_stop, middle + 1, low)
        high = tl.where(searching & before_stop, middle, high)
        searching = live & (low < high)
    return low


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
    byte = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = byte < record_capacity
    logical_stop = tl.load(source_offsets + documents)
    live = physical & (byte < logical_stop)
    document = _find_segment(source_offsets, documents, byte, live)
    active = live & (
        tl.load(active_documents + document, mask=live, other=0) != 0
    )
    record_start = tl.load(record_starts + document, mask=active, other=0)
    record_stop = tl.load(record_stops + document, mask=active, other=0)
    active &= (byte >= record_start) & (byte < record_stop)
    codepoint = tl.load(source_bytes + byte, mask=active, other=32).to(tl.int64)
    code = tl.maximum(0, tl.minimum(codepoint - 32, 94))
    style = tl.load(styles + document, mask=active, other=0)
    glyph = style * 95 + code
    following = byte + 1
    has_next = active & (following < record_stop)
    next_code = tl.load(
        source_bytes + following, mask=has_next, other=32
    ).to(tl.int64) - 32
    next_code = tl.maximum(0, tl.minimum(next_code, 94))
    advance_q6 = tl.where(
        has_next,
        tl.load(
            pair_advances_q6 + glyph * 95 + next_code,
            mask=active,
            other=0,
        ),
        tl.load(glyph_advances_q6 + glyph, mask=active, other=0),
    ).to(tl.int64)
    previous_is_space = (byte == record_start) | (
        tl.load(
            source_bytes + byte - 1,
            mask=active & (byte > record_start),
            other=32,
        ) == 32
    )
    word_start = active & (codepoint != 32) & previous_is_space
    tl.store(
        character_advance_q6 + byte,
        tl.where(active, advance_q6, 0),
        mask=physical,
    )
    tl.store(
        character_pixel_advance + byte,
        tl.where(active, (advance_q6 + 32) // 64, 0),
        mask=physical,
    )
    tl.store(
        character_word_flags + byte,
        word_start.to(tl.int64),
        mask=physical,
    )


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
    byte = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = byte < record_capacity
    logical_stop = tl.load(source_offsets + documents)
    live = physical & (byte < logical_stop)
    document = _find_segment(source_offsets, documents, byte, live)
    active = live & (
        tl.load(active_documents + document, mask=live, other=0) != 0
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
    byte = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = byte < record_capacity
    logical_stop = tl.load(source_offsets + documents)
    live = physical & (byte < logical_stop)
    document = _find_segment(source_offsets, documents, byte, live)
    active = live & (
        tl.load(active_documents + document, mask=live, other=0) != 0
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
    through_stop = tl.load(
        character_advance_prefix_q6 + byte, mask=valid, other=0
    )
    tl.store(word_stops + word, byte + 1, mask=valid)
    tl.store(word_widths + word, (through_stop - before_start + 32) // 64, mask=valid)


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
    active = live & (
        tl.load(active_documents + document, mask=live, other=0) != 0
    )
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
    byte = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = byte < record_capacity
    logical_stop = tl.load(source_offsets + documents)
    live = physical & (byte < logical_stop)
    document = _find_segment(source_offsets, documents, byte, live)
    active = live & (
        tl.load(active_documents + document, mask=live, other=0) != 0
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
    before_byte = tl.load(
        character_advance_prefix_q6 + byte - 1,
        mask=active & (byte > line_start),
        other=0,
    )
    before_line = tl.load(
        character_advance_prefix_q6 + line_start - 1,
        mask=active & (line_start > 0),
        other=0,
    )
    code = tl.load(source_bytes + byte, mask=active, other=32).to(tl.int64) - 32
    code = tl.maximum(0, tl.minimum(code, 94))
    style = tl.load(styles + document, mask=active, other=0)
    phase_glyph = (style * 95 + code) * 64 + ((before_byte - before_line) & 63)
    phase_box = glyph_phase_boxes + phase_glyph * 6
    emit = active & (tl.load(phase_box + 4, mask=active, other=0) > 0) & (
        tl.load(phase_box + 5, mask=active, other=0) > 0
    )
    tl.store(character_glyph_flags + byte, emit.to(tl.int64), mask=physical)


@triton.jit(
    do_not_specialize=["record_capacity", "documents", "output_capacity"],
    do_not_specialize_on_alignment=["record_capacity", "output_capacity"],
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
    record_capacity,
    documents,
    output_capacity,
    BLOCK: tl.constexpr,
):
    byte = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = byte < record_capacity
    logical_stop = tl.load(source_offsets + documents)
    live = physical & (byte < logical_stop)
    document = _find_segment(source_offsets, documents, byte, live)
    active = live & (
        tl.load(active_documents + document, mask=live, other=0) != 0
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
    before_byte = tl.load(
        character_advance_prefix_q6 + byte - 1,
        mask=emit & (byte > line_start),
        other=0,
    )
    before_line = tl.load(
        character_advance_prefix_q6 + line_start - 1,
        mask=emit & (line_start > 0),
        other=0,
    )
    x_q6 = before_byte - before_line
    code = tl.load(source_bytes + byte, mask=emit, other=32).to(tl.int64) - 32
    code = tl.maximum(0, tl.minimum(code, 94))
    style = tl.load(styles + document, mask=emit, other=0)
    phase_glyph = (style * 95 + code) * 64 + (x_q6 & 63)
    phase_box = glyph_phase_boxes + phase_glyph * 6
    stride = output_capacity // documents
    record = document * stride + 15 + glyph_index * 3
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


__all__ = [
    "measure_text_characters_out",
    "measure_text_glyphs_out",
    "publish_document_word_ranges_out",
    "publish_text_glyphs_out",
    "publish_text_word_starts_out",
    "publish_text_word_stops_out",
]
