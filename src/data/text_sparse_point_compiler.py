"""Lower sparse glyph coverage directly to counted spatial RGB deltas.

The font artifact already stores nonzero coverage coordinates.  Each authored
glyph instance therefore expands only its sparse coverage relation; it never
scans a glyph bounding box and never inserts into an image-sized hash table.
Equal output pixels are combined once by the shared keyed radix reducer.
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
def _find_segment_scalar(offsets, segment_count, index, active):
    low = tl.zeros((), tl.int64)
    high = segment_count.to(tl.int64)
    searching = active & (low < high)
    while searching:
        middle = (low + high) // 2
        stop = tl.load(offsets + middle + 1, mask=searching, other=0)
        before_stop = index < stop
        low = tl.where(searching & ~before_stop, middle + 1, low)
        high = tl.where(searching & before_stop, middle, high)
        searching = active & (low < high)
    return low


@triton.jit
def _find_inclusive_prefix_scalar(prefix, segment_count, index, active):
    low = tl.zeros((), tl.int64)
    high = segment_count.to(tl.int64)
    searching = active & (low < high)
    while searching:
        middle = (low + high) // 2
        stop = tl.load(prefix + middle, mask=searching, other=0)
        before_stop = index < stop
        low = tl.where(searching & ~before_stop, middle + 1, low)
        high = tl.where(searching & before_stop, middle, high)
        searching = active & (low < high)
    return low


@triton.jit(do_not_specialize=["documents"])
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


@triton.jit(
    do_not_specialize=["documents", "glyph_capacity"],
    do_not_specialize_on_alignment=["glyph_capacity"],
)
def _count_glyph_coverage_samples_kernel(
    document_integer_values,
    document_integer_offsets,
    artifact_integer_values,
    descriptors,
    glyph_offsets,
    glyph_sample_counts,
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
    record = integer_parameter + 15 + glyph_index * 3
    phase_glyph = tl.load(record, mask=live, other=0)
    descriptor = descriptors + TEXT_KIND_TL * DESCRIPTOR_WIDTH_TL
    artifact = artifact_integer_values + tl.load(descriptor)
    coverage_offsets = artifact + tl.load(artifact + 9)
    start = tl.load(coverage_offsets + phase_glyph, mask=live, other=0)
    stop = tl.load(coverage_offsets + phase_glyph + 1, mask=live, other=0)
    tl.store(
        glyph_sample_counts + glyph,
        tl.where(live, stop - start, 0),
        mask=physical,
    )
    leader = tl.program_id(0) == 0
    tl.atomic_max(required_capacity, glyph_total, mask=leader)
    tl.atomic_or(status, 8, mask=leader & (glyph_total > glyph_capacity))


@triton.jit(
    do_not_specialize=[
        "documents",
        "glyph_capacity",
        "candidate_capacity",
    ],
    do_not_specialize_on_alignment=["glyph_capacity", "candidate_capacity"],
)
def _emit_sparse_text_samples_kernel(
    document_integer_values,
    document_integer_offsets,
    artifact_integer_values,
    descriptors,
    image_sizes,
    glyph_offsets,
    glyph_sample_prefix,
    output_documents,
    output_rows,
    output_columns,
    output_densities,
    output_count,
    required_capacity,
    status,
    documents,
    glyph_capacity,
    candidate_capacity,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    sample_total = tl.load(glyph_sample_prefix + glyph_capacity - 1)
    glyph_total = tl.load(glyph_offsets + documents)
    available_glyphs = tl.minimum(glyph_total, glyph_capacity)
    descriptor = descriptors + TEXT_KIND_TL * DESCRIPTOR_WIDTH_TL
    artifact = artifact_integer_values + tl.load(descriptor)
    coverage_offsets = artifact + tl.load(artifact + 9)
    coverage_y = artifact + tl.load(artifact + 10)
    coverage_x = artifact + tl.load(artifact + 11)
    coverage_alpha = artifact + tl.load(artifact + 12)
    contrast = tl.load(artifact + 20).to(tl.float32) * (1.0 / 65536.0)
    sample = tl.program_id(0).to(tl.int64)
    sample_stride = tl.num_programs(0).to(tl.int64)
    processing = sample < sample_total
    while processing:
        glyph = _find_inclusive_prefix_scalar(
            glyph_sample_prefix,
            available_glyphs,
            sample,
            processing,
        )
        active = processing & (glyph < available_glyphs)
        prior = tl.load(
            glyph_sample_prefix + glyph - 1,
            mask=active & (glyph > 0),
            other=0,
        )
        document = _find_segment_scalar(
            glyph_offsets, documents, glyph, active
        )
        active &= document < documents
        glyph_index = glyph - tl.load(
            glyph_offsets + document, mask=active, other=0
        )
        integer_offset = tl.load(
            document_integer_offsets + document,
            mask=active,
            other=0,
        )
        integer_parameter = document_integer_values + integer_offset
        record = integer_parameter + 15 + glyph_index * 3
        phase_glyph = tl.load(record, mask=active, other=0)
        glyph_left = tl.load(record + 1, mask=active, other=0)
        glyph_top = tl.load(record + 2, mask=active, other=0)
        coverage_start = tl.load(
            coverage_offsets + phase_glyph, mask=active, other=0
        )
        coverage_stop = tl.load(
            coverage_offsets + phase_glyph + 1, mask=active, other=0
        )
        coverage = coverage_start + sample - prior
        active &= (coverage >= coverage_start) & (coverage < coverage_stop)
        relative_row = tl.load(coverage_y + coverage, mask=active, other=0)
        relative_column = tl.load(
            coverage_x + coverage, mask=active, other=0
        )
        source_alpha = tl.load(
            coverage_alpha + coverage, mask=active, other=0
        ).to(tl.float32) * contrast
        alpha = tl.minimum(255, tl.floor(source_alpha + 0.5).to(tl.int64))
        transmittance = tl.maximum(
            1.0 - alpha.to(tl.float32) * (1.0 / 255.0),
            1.0 / 255.0,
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
        shift_x = tl.load(integer_parameter + 3, mask=active, other=0).to(
            tl.float32
        ) * (1.0 / 65536.0)
        shift_y = tl.load(integer_parameter + 4, mask=active, other=0).to(
            tl.float32
        ) * (1.0 / 65536.0)
        scene_height = tl.load(
            integer_parameter + 7, mask=active, other=1
        ).to(tl.int64)
        scene_width = tl.load(
            integer_parameter + 8, mask=active, other=1
        ).to(tl.int64)
        glyph_scale = tl.load(
            integer_parameter + 12, mask=active, other=65536
        ).to(tl.float32) * (1.0 / 65536.0)
        glyph_offset_x = tl.load(
            integer_parameter + 13, mask=active, other=0
        ).to(tl.float32) * (1.0 / 65536.0)
        glyph_offset_y = tl.load(
            integer_parameter + 14, mask=active, other=0
        ).to(tl.float32) * (1.0 / 65536.0)
        query_height = tl.maximum(
            tl.load(image_sizes + document * 2, mask=active, other=1), 1
        ).to(tl.int64)
        query_width = tl.maximum(
            tl.load(
                image_sizes + document * 2 + 1,
                mask=active,
                other=1,
            ),
            1,
        ).to(tl.int64)
        source_row = glyph_top + relative_row
        source_column = glyph_left + relative_column
        for channel in range(CHANNELS_TL):
            channel_offset = channel - 1
            scene_row_low = (
                glyph_offset_y
                + glyph_scale
                * (source_row.to(tl.float32) + channel_offset * shift_y)
            )
            scene_row_high = scene_row_low + glyph_scale
            scene_column_low = (
                glyph_offset_x
                + glyph_scale
                * (source_column.to(tl.float32) + channel_offset * shift_x)
            )
            scene_column_high = scene_column_low + glyph_scale
            row_start = tl.maximum(
                0,
                tl.floor(
                    scene_row_low
                    * query_height.to(tl.float32)
                    / scene_height.to(tl.float32)
                    - 0.5
                ).to(tl.int64)
                - 2,
            )
            row_stop = tl.minimum(
                query_height - 1,
                tl.ceil(
                    scene_row_high
                    * query_height.to(tl.float32)
                    / scene_height.to(tl.float32)
                    - 0.5
                ).to(tl.int64)
                + 2,
            )
            column_start = tl.maximum(
                0,
                tl.floor(
                    scene_column_low
                    * query_width.to(tl.float32)
                    / scene_width.to(tl.float32)
                    - 0.5
                ).to(tl.int64)
                - 2,
            )
            column_stop = tl.minimum(
                query_width - 1,
                tl.ceil(
                    scene_column_high
                    * query_width.to(tl.float32)
                    / scene_width.to(tl.float32)
                    - 0.5
                ).to(tl.int64)
                + 2,
            )
            rows = tl.maximum(row_stop - row_start + 1, 0)
            columns = tl.maximum(column_stop - column_start + 1, 0)
            pixel = lane.to(tl.int64)
            pixel_count = rows * columns
            pixel_live = active & (pixel < pixel_count) & (alpha > 0)
            while tl.sum(pixel_live.to(tl.int32), axis=0) > 0:
                row = row_start + pixel // tl.maximum(columns, 1)
                column = column_start + pixel % tl.maximum(columns, 1)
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
                selected_row = tl.floor(
                    (sample_scene_row - glyph_offset_y) / glyph_scale
                    - channel_offset * shift_y
                ).to(tl.int64)
                selected_column = tl.floor(
                    (sample_scene_column - glyph_offset_x) / glyph_scale
                    - channel_offset * shift_x
                ).to(tl.int64)
                selected = pixel_live & (selected_row == source_row) & (
                    selected_column == source_column
                )
                prefix = tl.cumsum(selected.to(tl.int64), axis=0) - selected.to(
                    tl.int64
                )
                selected_count = tl.sum(selected.to(tl.int64), axis=0)
                base = tl.atomic_add(
                    output_count, selected_count, mask=selected_count != 0
                )
                output = base + prefix
                stored = selected & (output < candidate_capacity)
                tl.store(output_documents + output, document, mask=stored)
                tl.store(output_rows + output, row, mask=stored)
                tl.store(output_columns + output, column, mask=stored)
                for output_channel in range(CHANNELS_TL):
                    tl.store(
                        output_densities + output * 3 + output_channel,
                        tl.where(channel == output_channel, density, 0).to(
                            tl.float32
                        ),
                        mask=stored,
                    )
                required = base + selected_count
                tl.atomic_max(
                    required_capacity, required, mask=selected_count != 0
                )
                failed = selected & ~stored
                tl.atomic_or(
                    status,
                    8,
                    mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
                )
                pixel += BLOCK
                pixel_live = active & (pixel < pixel_count) & (alpha > 0)
        sample += sample_stride
        processing = sample < sample_total


@triton.jit(
    do_not_specialize=[
        "point_capacity",
        "documents",
        "maximum_morton_bit_count",
    ],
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
    BLOCK: tl.constexpr,
):
    point = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    physical = point < point_capacity
    logical_count = tl.load(point_count)
    live = physical & (point < logical_count)
    document = tl.load(point_documents + point, mask=live, other=0)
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
    )
    tl.store(point_densities + point * 3, delta0, mask=live)
    tl.store(point_densities + point * 3 + 1, delta1, mask=live)
    tl.store(point_densities + point * 3 + 2, delta2, mask=live)
    tl.atomic_add(document_energy + document, correction, mask=live)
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
    document_energy: torch.Tensor,
    document_glyph_counts: torch.Tensor,
    document_glyph_offsets: torch.Tensor,
    glyph_sample_counts: torch.Tensor,
    glyph_sample_prefix: torch.Tensor,
    candidate_documents: torch.Tensor,
    candidate_rows: torch.Tensor,
    candidate_columns: torch.Tensor,
    candidate_densities: torch.Tensor,
    candidate_count: torch.Tensor,
    point_documents: torch.Tensor,
    point_rows: torch.Tensor,
    point_columns: torch.Tensor,
    point_densities: torch.Tensor,
    point_count: torch.Tensor,
    radix_workspace: torch.Tensor,
    required_work_capacity: torch.Tensor,
    required_row_capacity: torch.Tensor,
    status: torch.Tensor,
    *,
    coefficient_scale_count: int,
    maximum_morton_bit_count: int,
) -> None:
    """Publish exact text RGB deltas from sparse glyph coverage rows."""

    documents = image_sizes.shape[0]
    glyph_capacity = glyph_sample_counts.shape[0]
    candidate_capacity = candidate_documents.shape[0]
    point_capacity = point_documents.shape[0]
    sentinel = 0x7FFFFFFFFFFFFFFF
    candidate_documents.fill_(sentinel)
    candidate_rows.fill_(sentinel)
    candidate_columns.fill_(sentinel)
    candidate_densities.zero_()
    candidate_count.zero_()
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
    _count_glyph_coverage_samples_kernel[
        (triton.cdiv(glyph_capacity, 128),)
    ](
        document_integer_values,
        document_integer_offsets,
        artifact_integer_values,
        descriptors,
        document_glyph_offsets,
        glyph_sample_counts,
        required_work_capacity,
        status,
        documents,
        glyph_capacity,
        BLOCK=128,
    )
    torch.cumsum(glyph_sample_counts, dim=0, out=glyph_sample_prefix)
    _emit_sparse_text_samples_kernel[(min(2048, glyph_capacity),)](
        document_integer_values,
        document_integer_offsets,
        artifact_integer_values,
        descriptors,
        image_sizes,
        document_glyph_offsets,
        glyph_sample_prefix,
        candidate_documents,
        candidate_rows,
        candidate_columns,
        candidate_densities,
        glyph_sample_counts,
        required_work_capacity,
        status,
        documents,
        glyph_capacity,
        candidate_capacity,
        BLOCK=128,
        num_warps=4,
    )
    sparse_keyed_segmented_reduce(
        candidate_documents,
        candidate_rows,
        candidate_columns,
        candidate_densities,
        point_documents,
        point_rows,
        point_columns,
        point_densities,
        point_count,
        radix_workspace,
    )
    _evaluate_text_points_kernel[(triton.cdiv(point_capacity, 128),)](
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
        BLOCK=128,
    )


__all__ = ["compile_sparse_text_points"]
