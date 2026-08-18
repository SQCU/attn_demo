"""Counted text-scene lowering to sparse spatial RGB deltas.

Glyph samples are a relation, not an open-addressed image cache.  This module
counts and emits candidate samples in parallel, radix-reduces equal spatial
keys, and evaluates the composed text-over-background value once per surviving
point.  Haar addressing and coefficient publication remain source-neutral
operations owned by :mod:`sparse_haar_functional`.
"""

import torch
import triton
import triton.language as tl
from dc_attention.sparse_keyed_segmented_reduce import (
    sparse_keyed_segmented_reduce,
)
from triton.language.extra.cuda import libdevice

from .analytic_field_triton import (
    CHANNELS_TL,
    DESCRIPTOR_WIDTH_TL,
    TEXT_KIND_TL,
    TEXT_OPTICAL_DENSITY_MASK_TL,
    TEXT_OPTICAL_DENSITY_SCALE_TL,
    text_overlay_value,
)


@triton.jit
def _find_segment(offsets, segment_count, index, active):
    low = tl.zeros(index.shape, tl.int64)
    high = segment_count.to(tl.int64) + tl.zeros(index.shape, tl.int64)
    searching = active & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        stop = tl.load(offsets + middle + 1, mask=searching, other=0)
        before_stop = index < stop
        low = tl.where(searching & ~before_stop, middle + 1, low)
        high = tl.where(searching & before_stop, middle, high)
        searching = active & (low < high)
    return low


@triton.jit
def _find_inclusive_prefix(prefix, segment_count, index, active):
    low = tl.zeros(index.shape, tl.int64)
    high = segment_count.to(tl.int64) + tl.zeros(index.shape, tl.int64)
    searching = active & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        stop = tl.load(prefix + middle, mask=searching, other=0)
        before_stop = index < stop
        low = tl.where(searching & ~before_stop, middle + 1, low)
        high = tl.where(searching & before_stop, middle, high)
        searching = active & (low < high)
    return low


@triton.jit(
    do_not_specialize=["documents"],
)
def _count_document_glyphs_kernel(
    document_kind_ids,
    document_integer_values,
    document_integer_offsets,
    glyph_counts,
    documents,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    text = live & (
        tl.load(document_kind_ids + document, mask=live, other=0)
        == TEXT_KIND_TL
    )
    offset = tl.load(
        document_integer_offsets + document, mask=text, other=0
    )
    count = tl.load(
        document_integer_values + offset + 2, mask=text, other=0
    )
    tl.store(glyph_counts + document, tl.where(text, count, 0), mask=live)


@triton.jit
def _glyph_channel_sample_geometry(
    integer_parameter,
    phase_boxes,
    dense_offsets,
    glyph_index,
    channel,
    query_height,
    query_width,
    active,
):
    shift_x = tl.load(integer_parameter + 3, mask=active, other=0).to(
        tl.float32
    ) * (1.0 / 65536.0)
    shift_y = tl.load(integer_parameter + 4, mask=active, other=0).to(
        tl.float32
    ) * (1.0 / 65536.0)
    scene_height = tl.load(integer_parameter + 7, mask=active, other=1).to(
        tl.int64
    )
    scene_width = tl.load(integer_parameter + 8, mask=active, other=1).to(
        tl.int64
    )
    glyph_scale = tl.load(integer_parameter + 12, mask=active, other=65536).to(
        tl.float32
    ) * (1.0 / 65536.0)
    glyph_offset_x = tl.load(
        integer_parameter + 13, mask=active, other=0
    ).to(tl.float32) * (1.0 / 65536.0)
    glyph_offset_y = tl.load(
        integer_parameter + 14, mask=active, other=0
    ).to(tl.float32) * (1.0 / 65536.0)
    record = integer_parameter + 15 + glyph_index * 3
    phase_glyph = tl.load(record, mask=active, other=0).to(tl.int64)
    glyph_left = tl.load(record + 1, mask=active, other=0).to(tl.int64)
    glyph_top = tl.load(record + 2, mask=active, other=0).to(tl.int64)
    phase_box = phase_boxes + phase_glyph * 6
    glyph_width = tl.load(phase_box + 4, mask=active, other=0).to(tl.int64)
    glyph_height = tl.load(phase_box + 5, mask=active, other=0).to(tl.int64)
    dense_start = tl.load(
        dense_offsets + phase_glyph, mask=active, other=0
    ).to(tl.int64)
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
        ).to(tl.int64)
        - 2,
    )
    row_stop = tl.minimum(
        query_height - 1,
        tl.ceil(
            (scene_row_high + 1).to(tl.float32)
            * query_height.to(tl.float32)
            / scene_height.to(tl.float32)
            - 0.5
        ).to(tl.int64)
        + 1,
    )
    column_start = tl.maximum(
        0,
        tl.ceil(
            scene_column_low.to(tl.float32)
            * query_width.to(tl.float32)
            / scene_width.to(tl.float32)
            - 0.5
        ).to(tl.int64)
        - 2,
    )
    column_stop = tl.minimum(
        query_width - 1,
        tl.ceil(
            (scene_column_high + 1).to(tl.float32)
            * query_width.to(tl.float32)
            / scene_width.to(tl.float32)
            - 0.5
        ).to(tl.int64)
        + 1,
    )
    rows = tl.maximum(row_stop - row_start + 1, 0)
    columns = tl.maximum(column_stop - column_start + 1, 0)
    return (
        dense_start,
        glyph_left,
        glyph_top,
        glyph_width,
        glyph_height,
        glyph_scale,
        glyph_offset_x,
        glyph_offset_y,
        shift_x,
        shift_y,
        scene_height,
        scene_width,
        row_start,
        column_start,
        rows,
        columns,
    )


@triton.jit(
    do_not_specialize=["documents", "glyph_capacity"],
    do_not_specialize_on_alignment=["glyph_capacity"],
)
def _count_text_sample_candidates_kernel(
    document_integer_values,
    document_integer_offsets,
    artifact_integer_values,
    descriptors,
    image_sizes,
    glyph_offsets,
    candidate_counts,
    required_capacity,
    status,
    documents,
    glyph_capacity,
    BLOCK: tl.constexpr,
):
    glyph = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = glyph < glyph_capacity
    glyph_total = tl.load(glyph_offsets + documents)
    live = physical & (glyph < glyph_total)
    document = _find_segment(glyph_offsets, documents, glyph, live)
    glyph_index = glyph - tl.load(glyph_offsets + document, mask=live, other=0)
    integer_offset = tl.load(
        document_integer_offsets + document, mask=live, other=0
    )
    integer_parameter = document_integer_values + integer_offset
    query_height = tl.maximum(
        tl.load(image_sizes + document * 2, mask=live, other=1), 1
    ).to(tl.int64)
    query_width = tl.maximum(
        tl.load(image_sizes + document * 2 + 1, mask=live, other=1), 1
    ).to(tl.int64)
    descriptor = descriptors + TEXT_KIND_TL * DESCRIPTOR_WIDTH_TL
    artifact = artifact_integer_values + tl.load(descriptor)
    phase_boxes = artifact + tl.load(artifact + 8)
    dense_offsets = artifact + tl.load(artifact + 29)
    count = tl.zeros(glyph.shape, tl.int64)
    for channel in range(CHANNELS_TL):
        geometry = _glyph_channel_sample_geometry(
            integer_parameter,
            phase_boxes,
            dense_offsets,
            glyph_index,
            channel,
            query_height,
            query_width,
            live,
        )
        count += geometry[14] * geometry[15]
    tl.store(candidate_counts + glyph, tl.where(live, count, 0), mask=physical)
    leader = tl.program_id(0) == 0
    tl.atomic_max(required_capacity, glyph_total, mask=leader)
    tl.atomic_or(status, 8, mask=leader & (glyph_total > glyph_capacity))


@triton.jit(
    do_not_specialize=["documents", "candidate_capacity", "glyph_capacity"],
    do_not_specialize_on_alignment=["candidate_capacity", "glyph_capacity"],
)
def _emit_text_sample_candidates_kernel(
    document_integer_values,
    document_integer_offsets,
    artifact_integer_values,
    descriptors,
    image_sizes,
    glyph_offsets,
    candidate_prefix,
    output_documents,
    output_rows,
    output_columns,
    output_densities,
    required_capacity,
    status,
    documents,
    glyph_capacity,
    candidate_capacity,
    BLOCK: tl.constexpr,
):
    candidate = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = candidate < candidate_capacity
    total = tl.load(candidate_prefix + glyph_capacity - 1)
    live = physical & (candidate < total)
    glyph_total = tl.load(glyph_offsets + documents)
    glyph = _find_inclusive_prefix(
        candidate_prefix, glyph_total, candidate, live
    )
    glyph_start = tl.load(
        candidate_prefix + glyph - 1,
        mask=live & (glyph > 0),
        other=0,
    )
    local = candidate - glyph_start
    document = _find_segment(glyph_offsets, documents, glyph, live)
    glyph_index = glyph - tl.load(glyph_offsets + document, mask=live, other=0)
    integer_offset = tl.load(
        document_integer_offsets + document, mask=live, other=0
    )
    integer_parameter = document_integer_values + integer_offset
    query_height = tl.maximum(
        tl.load(image_sizes + document * 2, mask=live, other=1), 1
    ).to(tl.int64)
    query_width = tl.maximum(
        tl.load(image_sizes + document * 2 + 1, mask=live, other=1), 1
    ).to(tl.int64)
    descriptor = descriptors + TEXT_KIND_TL * DESCRIPTOR_WIDTH_TL
    artifact = artifact_integer_values + tl.load(descriptor)
    phase_boxes = artifact + tl.load(artifact + 8)
    dense_offsets = artifact + tl.load(artifact + 29)
    dense_alpha = artifact + tl.load(artifact + 30)
    contrast = tl.load(artifact + 20).to(tl.float32) * (1.0 / 65536.0)
    count0 = tl.zeros(candidate.shape, tl.int64)
    count1 = tl.zeros(candidate.shape, tl.int64)
    for channel in range(2):
        geometry = _glyph_channel_sample_geometry(
            integer_parameter,
            phase_boxes,
            dense_offsets,
            glyph_index,
            channel,
            query_height,
            query_width,
            live,
        )
        channel_count = geometry[14] * geometry[15]
        count0 = tl.where(channel == 0, channel_count, count0)
        count1 = tl.where(channel == 1, channel_count, count1)
    channel = tl.where(local < count0, 0, tl.where(local < count0 + count1, 1, 2))
    channel_local = local - tl.where(channel == 0, 0, tl.where(channel == 1, count0, count0 + count1))
    geometry = _glyph_channel_sample_geometry(
        integer_parameter,
        phase_boxes,
        dense_offsets,
        glyph_index,
        channel,
        query_height,
        query_width,
        live,
    )
    columns = geometry[15]
    row = geometry[12] + channel_local // tl.maximum(columns, 1)
    column = geometry[13] + channel_local % tl.maximum(columns, 1)
    sample_scene_row = tl.floor(
        (row.to(tl.float32) + 0.5)
        * geometry[10].to(tl.float32)
        / query_height.to(tl.float32)
    )
    sample_scene_column = tl.floor(
        (column.to(tl.float32) + 0.5)
        * geometry[11].to(tl.float32)
        / query_width.to(tl.float32)
    )
    channel_offset = channel - 1
    sample_row = tl.floor(
        (sample_scene_row - geometry[7]) / geometry[5]
        - channel_offset * geometry[9]
    ).to(tl.int64)
    sample_column = tl.floor(
        (sample_scene_column - geometry[6]) / geometry[5]
        - channel_offset * geometry[8]
    ).to(tl.int64)
    relative_row = sample_row - geometry[2]
    relative_column = sample_column - geometry[1]
    found = (
        live
        & (relative_row >= 0)
        & (relative_row < geometry[4])
        & (relative_column >= 0)
        & (relative_column < geometry[3])
    )
    source_alpha = tl.load(
        dense_alpha
        + geometry[0]
        + relative_row * geometry[3]
        + relative_column,
        mask=found,
        other=0,
    ).to(tl.float32) * contrast
    alpha = tl.minimum(255, tl.floor(source_alpha + 0.5).to(tl.int64))
    present = found & (alpha > 0)
    transmittance = tl.maximum(
        1.0 - alpha.to(tl.float32) * (1.0 / 255.0), 1.0 / 255.0
    )
    density = tl.where(
        alpha == 255,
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
    sentinel = tl.full(candidate.shape, 0x7FFFFFFFFFFFFFFF, tl.int64)
    tl.store(
        output_documents + candidate,
        tl.where(present, document, sentinel),
        mask=physical,
    )
    tl.store(output_rows + candidate, tl.where(present, row, sentinel), mask=physical)
    tl.store(
        output_columns + candidate,
        tl.where(present, column, sentinel),
        mask=physical,
    )
    for output_channel in range(CHANNELS_TL):
        tl.store(
            output_densities + candidate * 3 + output_channel,
            tl.where(present & (channel == output_channel), density, 0).to(tl.float32),
            mask=physical,
        )
    leader = tl.program_id(0) == 0
    tl.atomic_max(required_capacity, total, mask=leader)
    tl.atomic_or(status, 8, mask=leader & (total > candidate_capacity))


@triton.jit(
    do_not_specialize=["candidate_capacity"],
    do_not_specialize_on_alignment=["candidate_capacity"],
)
def _mark_text_sample_candidates_kernel(
    candidate_documents,
    candidate_flags,
    candidate_capacity,
    BLOCK: tl.constexpr,
):
    candidate = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = candidate < candidate_capacity
    document = tl.load(
        candidate_documents + candidate,
        mask=physical,
        other=0x7FFFFFFFFFFFFFFF,
    )
    tl.store(
        candidate_flags + candidate,
        (document != 0x7FFFFFFFFFFFFFFF).to(tl.int64),
        mask=physical,
    )


@triton.jit(
    do_not_specialize=["candidate_capacity", "point_capacity"],
    do_not_specialize_on_alignment=["candidate_capacity", "point_capacity"],
)
def _compact_text_sample_candidates_kernel(
    candidate_documents,
    candidate_rows,
    candidate_columns,
    candidate_densities,
    candidate_prefix,
    point_documents,
    point_rows,
    point_columns,
    point_densities,
    point_count,
    required_text_point_capacity,
    status,
    candidate_capacity,
    point_capacity,
    BLOCK: tl.constexpr,
):
    candidate = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = candidate < candidate_capacity
    document = tl.load(
        candidate_documents + candidate,
        mask=physical,
        other=0x7FFFFFFFFFFFFFFF,
    )
    present = physical & (document != 0x7FFFFFFFFFFFFFFF)
    output = tl.load(candidate_prefix + candidate, mask=physical, other=0) - 1
    stored = present & (output < point_capacity)
    tl.store(point_documents + output, document, mask=stored)
    tl.store(
        point_rows + output,
        tl.load(candidate_rows + candidate, mask=present, other=0),
        mask=stored,
    )
    tl.store(
        point_columns + output,
        tl.load(candidate_columns + candidate, mask=present, other=0),
        mask=stored,
    )
    for channel in range(CHANNELS_TL):
        tl.store(
            point_densities + output * CHANNELS_TL + channel,
            tl.load(
                candidate_densities + candidate * CHANNELS_TL + channel,
                mask=present,
                other=0.0,
            ),
            mask=stored,
        )
    leader = tl.program_id(0) == 0
    logical_count = tl.load(candidate_prefix + candidate_capacity - 1)
    tl.store(point_count, tl.minimum(logical_count, point_capacity), mask=leader)
    tl.atomic_max(
        required_text_point_capacity,
        logical_count,
        mask=leader,
    )
    tl.atomic_or(status, 64, mask=leader & (logical_count > point_capacity))


@triton.jit(
    do_not_specialize=["point_capacity", "documents", "maximum_morton_bit_count"],
    do_not_specialize_on_alignment=["point_capacity"],
)
def _evaluate_text_points_kernel(
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    document_integer_values,
    document_integer_offsets,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    image_sizes,
    document_producer_ids,
    document_energy,
    point_documents,
    point_rows,
    point_columns,
    point_densities,
    point_count,
    required_row_capacity,
    status,
    point_capacity,
    coefficient_scale_count,
    documents,
    maximum_morton_bit_count,
    TEXT_FUNCTIONS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    point = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = point < point_capacity
    logical_count = tl.load(point_count)
    live = physical & (point < logical_count)
    document = tl.load(point_documents + point, mask=live, other=0)
    live &= (document >= 0) & (document < documents)
    producer = tl.load(
        document_producer_ids + document, mask=live, other=-1
    )
    artifact_id = tl.load(
        document_artifact_ids + document, mask=live, other=0
    )
    row = tl.load(point_rows + point, mask=live, other=0)
    column = tl.load(point_columns + point, mask=live, other=0)
    density0 = tl.minimum(
        tl.load(point_densities + point * 3, mask=live, other=0.0),
        TEXT_OPTICAL_DENSITY_MASK_TL,
    ).to(tl.int64)
    density1 = tl.minimum(
        tl.load(point_densities + point * 3 + 1, mask=live, other=0.0),
        TEXT_OPTICAL_DENSITY_MASK_TL,
    ).to(tl.int64)
    density2 = tl.minimum(
        tl.load(point_densities + point * 3 + 2, mask=live, other=0.0),
        TEXT_OPTICAL_DENSITY_MASK_TL,
    ).to(tl.int64)
    delta0 = tl.zeros(row.shape, tl.float32)
    delta1 = tl.zeros(row.shape, tl.float32)
    delta2 = tl.zeros(row.shape, tl.float32)
    correction = tl.zeros(row.shape, tl.float32)
    selected_any = tl.zeros(row.shape, tl.int1)
    for index in tl.static_range(0, len(TEXT_FUNCTIONS)):
        producer_id = TEXT_FUNCTIONS[index][0]
        background = TEXT_FUNCTIONS[index][1]
        selected = live & (producer == producer_id)
        values = text_overlay_value(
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
            selected,
            maximum_morton_bit_count,
            BACKGROUND=background,
        )
        delta0 = tl.where(selected, values[0], delta0)
        delta1 = tl.where(selected, values[1], delta1)
        delta2 = tl.where(selected, values[2], delta2)
        correction = tl.where(selected, values[3], correction)
        selected_any = selected_any | selected
    tl.store(point_densities + point * 3, delta0, mask=selected_any)
    tl.store(point_densities + point * 3 + 1, delta1, mask=selected_any)
    tl.store(point_densities + point * 3 + 2, delta2, mask=selected_any)
    tl.atomic_add(
        document_energy + document, correction, mask=selected_any
    )
    leader = tl.program_id(0) == 0
    required = logical_count * coefficient_scale_count
    tl.atomic_max(required_row_capacity, required, mask=leader)
    tl.atomic_or(status, 16, mask=leader & (logical_count > point_capacity))


def compile_sparse_text_points(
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
    document_producer_ids: torch.Tensor,
    text_coefficient_functionals: tuple[tuple[int, object], ...],
    document_energy: torch.Tensor,
    document_glyph_counts: torch.Tensor,
    document_glyph_offsets: torch.Tensor,
    candidate_counts: torch.Tensor,
    candidate_prefix: torch.Tensor,
    candidate_documents: torch.Tensor,
    candidate_rows: torch.Tensor,
    candidate_columns: torch.Tensor,
    candidate_densities: torch.Tensor,
    point_documents: torch.Tensor,
    point_rows: torch.Tensor,
    point_columns: torch.Tensor,
    point_densities: torch.Tensor,
    point_count: torch.Tensor,
    radix_workspace: torch.Tensor,
    required_work_capacity: torch.Tensor,
    required_text_point_capacity: torch.Tensor,
    required_row_capacity: torch.Tensor,
    status: torch.Tensor,
    *,
    coefficient_scale_count: int,
    output_point_capacity: int,
    maximum_morton_bit_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Publish one counted relation of exact composed text RGB deltas."""

    documents = image_sizes.shape[0]
    candidate_capacity = candidate_documents.shape[0]
    point_capacity = point_documents.shape[0]
    sentinel = 0x7FFFFFFFFFFFFFFF
    document_glyph_offsets[0].zero_()
    _count_document_glyphs_kernel[(triton.cdiv(documents, 128),)](
        document_kind_ids,
        document_integer_values,
        document_integer_offsets,
        document_glyph_counts,
        documents,
        BLOCK=128,
    )
    torch.cumsum(
        document_glyph_counts[:documents],
        dim=0,
        out=document_glyph_offsets[1 : documents + 1],
    )
    _count_text_sample_candidates_kernel[
        (triton.cdiv(candidate_capacity, 128),)
    ](
        document_integer_values,
        document_integer_offsets,
        artifact_integer_values,
        descriptors,
        image_sizes,
        document_glyph_offsets,
        candidate_counts,
        required_work_capacity,
        status,
        documents,
        candidate_capacity,
        BLOCK=128,
    )
    torch.cumsum(candidate_counts, dim=0, out=candidate_prefix)
    _emit_text_sample_candidates_kernel[
        (triton.cdiv(candidate_capacity, 128),)
    ](
        document_integer_values,
        document_integer_offsets,
        artifact_integer_values,
        descriptors,
        image_sizes,
        document_glyph_offsets,
        candidate_prefix,
        candidate_documents,
        candidate_rows,
        candidate_columns,
        candidate_densities,
        required_work_capacity,
        status,
        documents,
        candidate_capacity,
        candidate_capacity,
        BLOCK=128,
    )
    _mark_text_sample_candidates_kernel[
        (triton.cdiv(candidate_capacity, 256),)
    ](
        candidate_documents,
        candidate_counts,
        candidate_capacity,
        BLOCK=256,
    )
    torch.cumsum(candidate_counts, dim=0, out=candidate_prefix)
    point_documents.fill_(sentinel)
    point_rows.fill_(sentinel)
    point_columns.fill_(sentinel)
    point_densities.zero_()
    point_count.zero_()
    _compact_text_sample_candidates_kernel[
        (triton.cdiv(candidate_capacity, 256),)
    ](
        candidate_documents,
        candidate_rows,
        candidate_columns,
        candidate_densities,
        candidate_prefix,
        point_documents,
        point_rows,
        point_columns,
        point_densities,
        point_count,
        required_text_point_capacity,
        status,
        candidate_capacity,
        point_capacity,
        BLOCK=256,
    )
    sparse_keyed_segmented_reduce(
        point_documents,
        point_rows,
        point_columns,
        point_densities,
        candidate_documents[:point_capacity],
        candidate_rows[:point_capacity],
        candidate_columns[:point_capacity],
        candidate_densities[:point_capacity],
        point_count,
        radix_workspace,
    )
    _evaluate_text_points_kernel[
        (triton.cdiv(output_point_capacity, 128),)
    ](
        document_artifact_ids,
        document_float_values,
        document_float_offsets,
        document_integer_values,
        document_integer_offsets,
        artifact_float_values,
        artifact_integer_values,
        descriptors,
        image_sizes,
        document_producer_ids,
        document_energy,
        candidate_documents,
        candidate_rows,
        candidate_columns,
        candidate_densities,
        point_count,
        required_row_capacity,
        status,
        output_point_capacity,
        coefficient_scale_count,
        documents,
        maximum_morton_bit_count,
        TEXT_FUNCTIONS=text_coefficient_functionals,
        BLOCK=128,
    )
    return (
        candidate_documents[:output_point_capacity],
        candidate_rows[:output_point_capacity],
        candidate_columns[:output_point_capacity],
        candidate_densities[:output_point_capacity],
        point_count,
    )


__all__ = ["compile_sparse_text_points"]
