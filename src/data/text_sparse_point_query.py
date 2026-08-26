"""Counted text-scene lowering to sparse spatial RGB deltas.

Glyph samples are a relation, not an open-addressed image cache.  This module
counts and emits candidate samples in parallel, radix-reduces equal spatial
keys, and evaluates the composed text-over-background value once per surviving
point.  Haar addressing and coefficient publication remain source-neutral
operations owned by :mod:`sparse_haar_point_scatter`.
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
from .analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarWorkspace,
)
from .image_pattern_synthesis import ImagePatternScene
from .text_sparse_scene import SparseTextPointRelation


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
    tl.atomic_or(status, 64, mask=leader & (glyph_total > glyph_capacity))


@triton.jit
def _evaluate_text_candidate(
    document_integer_values,
    document_integer_offsets,
    artifact_integer_values,
    descriptors,
    image_sizes,
    glyph_offsets,
    candidate_prefix,
    documents,
    glyph_capacity,
    candidate,
    active,
    COMPUTE_DENSITY: tl.constexpr,
):
    glyph_total = tl.load(glyph_offsets + documents)
    glyph = _find_inclusive_prefix(
        candidate_prefix, glyph_total, candidate, active
    )
    glyph_start = tl.load(
        candidate_prefix + glyph - 1,
        mask=active & (glyph > 0),
        other=0,
    )
    local = candidate - glyph_start
    document = _find_segment(glyph_offsets, documents, glyph, active)
    glyph_index = glyph - tl.load(
        glyph_offsets + document, mask=active, other=0
    )
    integer_offset = tl.load(
        document_integer_offsets + document, mask=active, other=0
    )
    integer_parameter = document_integer_values + integer_offset
    query_height = tl.maximum(
        tl.load(image_sizes + document * 2, mask=active, other=1), 1
    ).to(tl.int64)
    query_width = tl.maximum(
        tl.load(image_sizes + document * 2 + 1, mask=active, other=1), 1
    ).to(tl.int64)
    descriptor = descriptors + TEXT_KIND_TL * DESCRIPTOR_WIDTH_TL
    artifact = artifact_integer_values + tl.load(descriptor)
    phase_boxes = artifact + tl.load(artifact + 8)
    dense_offsets = artifact + tl.load(artifact + 29)
    dense_alpha = artifact + tl.load(artifact + 30)
    contrast = tl.load(artifact + 20).to(tl.float32) * (1.0 / 65536.0)
    geometry0 = _glyph_channel_sample_geometry(
        integer_parameter,
        phase_boxes,
        dense_offsets,
        glyph_index,
        0,
        query_height,
        query_width,
        active,
    )
    geometry1 = _glyph_channel_sample_geometry(
        integer_parameter,
        phase_boxes,
        dense_offsets,
        glyph_index,
        1,
        query_height,
        query_width,
        active,
    )
    count0 = geometry0[14] * geometry0[15]
    count1 = geometry1[14] * geometry1[15]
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
        active,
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
        active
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
    density = tl.zeros(candidate.shape, tl.int64)
    if COMPUTE_DENSITY:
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
    return document, row, column, density, channel, present


@triton.jit(
    do_not_specialize=["documents", "tile_capacity", "glyph_capacity", "point_capacity"],
    do_not_specialize_on_alignment=["tile_capacity", "glyph_capacity", "point_capacity"],
)
def _emit_atomic_compact_text_candidate_tiles_kernel(
    document_integer_values,
    document_integer_offsets,
    artifact_integer_values,
    descriptors,
    image_sizes,
    glyph_offsets,
    candidate_prefix,
    point_documents,
    point_rows,
    point_columns,
    point_densities,
    point_count,
    required_tile_capacity,
    required_point_capacity,
    status,
    documents,
    glyph_capacity,
    tile_capacity,
    point_capacity,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    candidate = tile * BLOCK + lane
    total = tl.load(candidate_prefix + glyph_capacity - 1)
    active = (tile < tile_capacity) & (candidate < total)
    candidate_values = _evaluate_text_candidate(
        document_integer_values,
        document_integer_offsets,
        artifact_integer_values,
        descriptors,
        image_sizes,
        glyph_offsets,
        candidate_prefix,
        documents,
        glyph_capacity,
        candidate,
        active,
        COMPUTE_DENSITY=True,
    )
    present = candidate_values[5]
    tile_live = tl.sum(present.to(tl.int32), axis=0)
    tile_begin = tl.atomic_add(
        point_count,
        tile_live,
        mask=tile < tile_capacity,
    )
    local = tl.cumsum(present.to(tl.int32), axis=0) - present.to(tl.int32)
    output = tile_begin + local
    stored = present & (output < point_capacity)
    tl.store(point_documents + output, candidate_values[0], mask=stored)
    tl.store(point_rows + output, candidate_values[1], mask=stored)
    tl.store(point_columns + output, candidate_values[2], mask=stored)
    density = candidate_values[3].to(tl.float32)
    channel = candidate_values[4]
    for output_channel in range(CHANNELS_TL):
        tl.store(
            point_densities + output * CHANNELS_TL + output_channel,
            tl.where(channel == output_channel, density, 0.0),
            mask=stored,
        )
    emitted = tile_begin + tile_live
    tl.atomic_max(
        required_point_capacity,
        emitted,
        mask=tile < tile_capacity,
    )
    tl.atomic_or(
        status,
        64,
        mask=(tile < tile_capacity) & (emitted > point_capacity),
    )
    required_tiles = (total + BLOCK - 1) // BLOCK
    leader = tile == 0
    tl.atomic_max(required_tile_capacity, required_tiles, mask=leader)
    tl.atomic_or(
        status,
        8,
        mask=leader & (required_tiles > tile_capacity),
    )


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
    point_corrections,
    point_count,
    required_row_capacity,
    status,
    point_capacity,
    coefficient_scale_count,
    documents,
    maximum_morton_bit_count,
    BACKGROUND: tl.constexpr,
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
    delta0, delta1, delta2, correction = text_overlay_value(
        document,
        producer,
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
        BACKGROUND=BACKGROUND,
    )
    tl.store(point_densities + point * 3, delta0, mask=live)
    tl.store(point_densities + point * 3 + 1, delta1, mask=live)
    tl.store(point_densities + point * 3 + 2, delta2, mask=live)
    tl.store(point_corrections + point, correction, mask=live)
    leader = tl.program_id(0) == 0
    required = logical_count * coefficient_scale_count
    tl.atomic_max(required_row_capacity, required, mask=leader)
    tl.atomic_or(status, 16, mask=leader & (logical_count > point_capacity))


@triton.jit(
    do_not_specialize=["point_capacity", "documents"],
    do_not_specialize_on_alignment=["point_capacity"],
)
def _count_text_points_by_document_kernel(
    point_documents,
    point_count,
    document_counts,
    point_capacity,
    documents,
    BLOCK: tl.constexpr,
):
    point = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = point < tl.minimum(tl.load(point_count), point_capacity)
    document = tl.load(point_documents + point, mask=live, other=0)
    live &= (document >= 0) & (document < documents)
    tl.atomic_add(document_counts + document, 1, mask=live)


@triton.jit(do_not_specialize=["documents"])
def _reduce_text_document_corrections_kernel(
    document_offsets,
    point_corrections,
    document_energy,
    documents,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    live = document < documents
    begin = tl.load(document_offsets + document, mask=live, other=0)
    end = tl.load(document_offsets + document + 1, mask=live, other=0)
    point = begin + lane
    partial = tl.zeros((BLOCK,), tl.float32)
    while tl.sum((live & (point < end)).to(tl.int32), axis=0) > 0:
        active = live & (point < end)
        partial += tl.load(point_corrections + point, mask=active, other=0.0)
        point += BLOCK
    total = tl.sum(partial, axis=0)
    tl.store(
        document_energy + document,
        tl.load(document_energy + document, mask=live, other=0.0) + total,
        mask=live,
    )


def query_sparse_text_points(
    scene: ImagePatternScene,
    geometry: PackedAnalyticFieldGeometry,
    workspace: PackedSparseHaarWorkspace,
) -> SparseTextPointRelation:
    """Query one authored text scene into exact sparse spatial RGB deltas."""

    program = scene.program
    document_kind_ids = program.document_kind_ids
    document_artifact_ids = program.document_artifact_ids
    document_float_values = program.document_float_values
    document_float_offsets = program.document_float_offsets
    document_integer_values = program.document_integer_values
    document_integer_offsets = program.document_integer_offsets
    artifact_float_values = program.artifact_float_values
    artifact_integer_values = program.artifact_integer_values
    descriptors = program.kind_artifact_descriptors
    document_producer_ids = program.document_producer_ids
    image_sizes = geometry.image_sizes
    document_energy = workspace.document_square_sums
    document_counts = workspace.text_document_counts
    document_offsets = workspace.text_document_offsets
    glyph_candidate_counts = workspace.text_reduction.candidate_counts
    glyph_candidate_prefix = workspace.text_reduction.candidate_prefix
    reduced_documents = workspace.text_reduction.document_ids
    reduced_rows = workspace.text_reduction.rows
    reduced_columns = workspace.text_reduction.columns
    reduced_densities = workspace.text_reduction.densities
    point_documents = workspace.text_point_document_ids
    point_rows = workspace.text_point_rows
    point_columns = workspace.text_point_columns
    point_densities = workspace.text_point_values
    point_corrections = workspace.text_point_corrections
    point_count = workspace.text_point_count
    radix_workspace = workspace.text_spatial_radix_workspace
    required_text_tile_capacity = workspace.required_text_tile_capacity
    required_text_point_capacity = workspace.required_text_point_capacity
    required_row_capacity = workspace.required_row_capacity
    status = workspace.status
    candidate_tile_capacity = workspace.text_reduction.tile_capacity
    coefficient_scale_count = geometry.maximum_scale_count
    output_point_capacity = workspace.row_capacity // coefficient_scale_count
    maximum_morton_bit_count = geometry.maximum_morton_bit_count

    documents = image_sizes.shape[0]
    point_capacity = point_documents.shape[0]
    tile_capacity = candidate_tile_capacity
    sentinel = 0x7FFFFFFFFFFFFFFF
    document_offsets[0].zero_()
    _count_document_glyphs_kernel[(triton.cdiv(documents, 128),)](
        document_kind_ids,
        document_integer_values,
        document_integer_offsets,
        document_counts,
        documents,
        BLOCK=128,
    )
    torch.cumsum(
        document_counts[:documents],
        dim=0,
        out=document_offsets[1 : documents + 1],
    )
    _count_text_sample_candidates_kernel[
        (triton.cdiv(point_capacity, 128),)
    ](
        document_integer_values,
        document_integer_offsets,
        artifact_integer_values,
        descriptors,
        image_sizes,
        document_offsets,
        glyph_candidate_counts,
        required_text_point_capacity,
        status,
        documents,
        point_capacity,
        BLOCK=128,
    )
    torch.cumsum(
        glyph_candidate_counts,
        dim=0,
        out=glyph_candidate_prefix,
    )
    point_documents.fill_(sentinel)
    point_rows.fill_(sentinel)
    point_columns.fill_(sentinel)
    point_densities.zero_()
    point_count.zero_()
    _emit_atomic_compact_text_candidate_tiles_kernel[(tile_capacity,)](
        document_integer_values,
        document_integer_offsets,
        artifact_integer_values,
        descriptors,
        image_sizes,
        document_offsets,
        glyph_candidate_prefix,
        point_documents,
        point_rows,
        point_columns,
        point_densities,
        point_count,
        required_text_tile_capacity,
        required_text_point_capacity,
        status,
        documents,
        point_capacity,
        tile_capacity,
        point_capacity,
        BLOCK=256,
    )
    sparse_keyed_segmented_reduce(
        point_documents,
        point_rows,
        point_columns,
        point_densities,
        reduced_documents,
        reduced_rows,
        reduced_columns,
        reduced_densities,
        point_count,
        radix_workspace,
    )
    point_corrections[:output_point_capacity].zero_()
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
        reduced_documents,
        reduced_rows,
        reduced_columns,
        reduced_densities,
        point_corrections,
        point_count,
        required_row_capacity,
        status,
        output_point_capacity,
        coefficient_scale_count,
        documents,
        maximum_morton_bit_count,
        BACKGROUND=scene.coefficient_measure,
        BLOCK=128,
    )
    document_counts[:documents].zero_()
    _count_text_points_by_document_kernel[
        (triton.cdiv(output_point_capacity, 128),)
    ](
        reduced_documents,
        point_count,
        document_counts,
        output_point_capacity,
        documents,
        BLOCK=128,
    )
    document_offsets[0].zero_()
    torch.cumsum(
        document_counts[:documents],
        dim=0,
        out=document_offsets[1 : documents + 1],
    )
    _reduce_text_document_corrections_kernel[(documents,)](
        document_offsets,
        point_corrections,
        document_energy,
        documents,
        BLOCK=256,
    )
    return SparseTextPointRelation(
        reduced_documents[:output_point_capacity],
        reduced_rows[:output_point_capacity],
        reduced_columns[:output_point_capacity],
        reduced_densities[:output_point_capacity],
        point_count,
    )


__all__ = ["query_sparse_text_points"]
