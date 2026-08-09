"""Counted Triton tree scheduler for discrete analytic sparse Haar rows."""

import torch
import triton
import triton.language as tl

from .analytic_field_program import execute_packed_analytic_field
from .analytic_sparse_haar import PackedAnalyticTraversalWorkspace
from . import analytic_field_triton as _analytic_field_cuda  # noqa: F401


SCAN_BLOCK = 1024


@triton.jit
def _initialize_metadata_kernel(
    image_sizes,
    levels,
    candidate_count,
    required_rows,
    required_work,
    status,
    scale_candidate_offsets,
    scale_document_offsets,
    scale_capacities,
    document_scale_counts,
    scale_valid_counts,
    field_geometry,
    coefficient_geometry,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    SCALES: tl.constexpr,
    CELLS: tl.constexpr,
    CHANNELS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    height = tl.load(image_sizes + document * 2, mask=live, other=0)
    width = tl.load(image_sizes + document * 2 + 1, mask=live, other=0)
    level = tl.load(levels + document, mask=live, other=0)
    admitted = tl.minimum(level + 1, SCALES)
    tl.store(document_scale_counts + document, admitted, mask=live)
    tl.store(field_geometry + document * 5, height, mask=live)
    tl.store(field_geometry + document * 5 + 1, width, mask=live)
    tl.store(field_geometry + document * 5 + 2, level, mask=live)
    tl.store(field_geometry + document * 5 + 3, CELLS, mask=live)
    tl.store(field_geometry + document * 5 + 4, admitted, mask=live)
    tl.store(coefficient_geometry + document * 5, height, mask=live)
    tl.store(coefficient_geometry + document * 5 + 1, width, mask=live)
    tl.store(coefficient_geometry + document * 5 + 2, level, mask=live)
    tl.store(coefficient_geometry + document * 5 + 3, CELLS, mask=live)
    tl.store(coefficient_geometry + document * 5 + 4, CHANNELS, mask=live)
    root_capacity = tl.zeros(document.shape, tl.int64)
    for scale in range(SCALES):
        active = live & (scale < admitted)
        exponent = tl.where(scale <= 1, level, level - scale + 1)
        # Inactive scale slots still execute vector arithmetic.  Keep their
        # placeholder shift defined; ``active`` remains the sole admission
        # authority for the stored count and capacity.
        span = 1 << tl.maximum(exponent, 0)
        cells = ((height + span - 1) // span) * ((width + span - 1) // span)
        capacity = (cells + CELLS - 1) // CELLS
        capacity = tl.where(active, capacity, 0)
        tl.store(
            scale_capacities + document * SCALES + scale,
            capacity,
            mask=live,
        )
        scalar_count = cells * tl.where(scale == 0, CHANNELS, 3 * CHANNELS)
        tl.store(
            scale_valid_counts + scale * DOCUMENT_CAPACITY + document,
            tl.where(active, scalar_count, 0),
            mask=live,
        )
        if scale == 0:
            root_capacity = capacity
    root_prefix = tl.cumsum(root_capacity, axis=0) - root_capacity
    root_total = tl.sum(root_capacity, axis=0)
    tl.store(
        scale_document_offsets + document,
        tl.minimum(root_prefix, ROW_CAPACITY),
        mask=live,
    )
    tl.store(
        scale_document_offsets + DOCUMENTS,
        tl.minimum(root_total, ROW_CAPACITY),
        mask=document == 0,
    )
    tl.store(scale_candidate_offsets, 0, mask=document == 0)
    tl.store(
        scale_candidate_offsets + 1,
        tl.minimum(root_total, ROW_CAPACITY),
        mask=document == 0,
    )
    tl.store(
        candidate_count,
        tl.minimum(root_total, ROW_CAPACITY),
        mask=document == 0,
    )
    tl.store(required_rows, root_total, mask=document == 0)
    tl.store(required_work, 0, mask=document == 0)
    tl.store(status, 0, mask=document == 0)


@triton.jit
def _fill_roots_kernel(
    scale_document_offsets,
    scale_capacities,
    candidate_documents,
    candidate_scales,
    candidate_ordinals,
    candidate_parents,
    candidate_parent_slots,
    candidate_masks,
    candidate_keep,
    status,
    DOCUMENTS: tl.constexpr,
    SCALES: tl.constexpr,
    MAXIMUM_ROOT_ROWS: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    ordinal = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    capacity = tl.load(scale_capacities + document * SCALES)
    output = tl.load(scale_document_offsets + document) + ordinal
    logical = (document < DOCUMENTS) & (ordinal < capacity)
    live = logical & (output < ROW_CAPACITY)
    tl.atomic_or(status, 1, mask=logical & ~live)
    tl.store(candidate_documents + output, document, mask=live)
    tl.store(candidate_scales + output, 0, mask=live)
    tl.store(candidate_ordinals + output, ordinal, mask=live)
    tl.store(candidate_parents + output, -1, mask=live)
    tl.store(candidate_parent_slots + output, 0, mask=live)
    tl.store(candidate_masks + output, 0, mask=live)
    tl.store(candidate_keep + output, False, mask=live)


@triton.jit
def _child_count(
    ordinal,
    bound,
    rms,
    relative_epsilon,
    child_capacity,
    live,
    SCALE: tl.constexpr,
):
    expandable = live & (bound > rms * relative_epsilon)
    capacity_count = tl.where(
        SCALE == 0,
        (ordinal < child_capacity).to(tl.int32),
        tl.minimum(tl.maximum(child_capacity - ordinal * 4, 0), 4).to(
            tl.int32
        ),
    )
    return tl.where(expandable, capacity_count, 0)


@triton.jit
def _count_children_by_document_kernel(
    scale_document_offsets,
    candidate_ordinals,
    candidate_variation,
    document_rms,
    relative_epsilon,
    scale_capacities,
    scale_document_counts,
    status,
    SCALE: tl.constexpr,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    live_document = (document < DOCUMENTS) & (tl.load(status) == 0)
    offset_base = SCALE * (DOCUMENT_CAPACITY + 1)
    start = tl.load(
        scale_document_offsets + offset_base + document,
        mask=live_document,
        other=0,
    )
    stop = tl.load(
        scale_document_offsets + offset_base + document + 1,
        mask=live_document,
        other=0,
    )
    start = tl.minimum(start, ROW_CAPACITY)
    stop = tl.minimum(tl.maximum(stop, start), ROW_CAPACITY)
    child_capacity = tl.load(
        scale_capacities + document * SCALES + SCALE + 1,
        mask=live_document,
        other=0,
    )
    rms = tl.load(document_rms + document, mask=live_document, other=0.0)
    epsilon = tl.load(
        relative_epsilon + document, mask=live_document, other=0.0
    )
    cursor = tl.zeros((), tl.int64)
    total = tl.zeros((), tl.int64)
    while cursor < stop - start:
        parent = start + cursor + lane
        live = live_document & (parent < stop)
        ordinal = tl.load(candidate_ordinals + parent, mask=live, other=0)
        bound = tl.load(
            candidate_variation + parent, mask=live, other=0.0
        )
        counts = _child_count(
            ordinal,
            bound,
            rms,
            epsilon,
            child_capacity,
            live,
            SCALE,
        )
        total += tl.sum(counts.to(tl.int64), axis=0)
        cursor += BLOCK
    tl.store(
        scale_document_counts
        + (SCALE + 1) * DOCUMENT_CAPACITY
        + document,
        total,
        mask=live_document,
    )


@triton.jit
def _prefix_child_documents_kernel(
    scale_document_counts,
    scale_document_offsets,
    scale_candidate_offsets,
    candidate_count,
    required_rows,
    status,
    SCALE: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    live = document < DOCUMENTS
    healthy = tl.load(status) == 0
    count = tl.load(
        scale_document_counts
        + (SCALE + 1) * DOCUMENT_CAPACITY
        + document,
        mask=live & healthy,
        other=0,
    ).to(tl.int64)
    prefix = tl.cumsum(count, axis=0) - count
    total = tl.sum(count, axis=0)
    base = tl.minimum(
        tl.load(scale_candidate_offsets + SCALE + 1), ROW_CAPACITY
    )
    offset_base = (SCALE + 1) * (DOCUMENT_CAPACITY + 1)
    tl.store(
        scale_document_offsets + offset_base + document,
        tl.minimum(base + prefix, ROW_CAPACITY),
        mask=live,
    )
    tl.store(
        scale_document_offsets + offset_base + DOCUMENTS,
        tl.minimum(base + total, ROW_CAPACITY),
        mask=document == 0,
    )
    tl.store(
        scale_candidate_offsets + SCALE + 2,
        tl.minimum(base + total, ROW_CAPACITY),
        mask=document == 0,
    )
    tl.store(
        candidate_count,
        tl.minimum(base + total, ROW_CAPACITY),
        mask=document == 0,
    )
    tl.atomic_max(
        required_rows,
        base + total,
        mask=(document == 0) & healthy,
    )
    tl.atomic_or(
        status,
        1,
        mask=(document == 0) & healthy & (base + total > ROW_CAPACITY),
    )


@triton.jit
def _emit_children_by_document_kernel(
    scale_document_offsets,
    scale_capacities,
    candidate_documents,
    candidate_scales,
    candidate_ordinals,
    candidate_parents,
    candidate_parent_slots,
    candidate_masks,
    candidate_keep,
    candidate_variation,
    document_rms,
    relative_epsilon,
    status,
    SCALE: tl.constexpr,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    live_document = (document < DOCUMENTS) & (tl.load(status) == 0)
    parent_offset_base = SCALE * (DOCUMENT_CAPACITY + 1)
    child_offset_base = (SCALE + 1) * (DOCUMENT_CAPACITY + 1)
    start = tl.load(
        scale_document_offsets + parent_offset_base + document,
        mask=live_document,
        other=0,
    )
    stop = tl.load(
        scale_document_offsets + parent_offset_base + document + 1,
        mask=live_document,
        other=0,
    )
    start = tl.minimum(start, ROW_CAPACITY)
    stop = tl.minimum(tl.maximum(stop, start), ROW_CAPACITY)
    output_base = tl.load(
        scale_document_offsets + child_offset_base + document,
        mask=live_document,
        other=0,
    )
    child_capacity = tl.load(
        scale_capacities + document * SCALES + SCALE + 1,
        mask=live_document,
        other=0,
    )
    rms = tl.load(document_rms + document, mask=live_document, other=0.0)
    epsilon = tl.load(
        relative_epsilon + document, mask=live_document, other=0.0
    )
    cursor = tl.zeros((), tl.int64)
    emitted = tl.zeros((), tl.int64)
    while cursor < stop - start:
        parent = start + cursor + lane
        live = live_document & (parent < stop)
        parent_ordinal = tl.load(
            candidate_ordinals + parent, mask=live, other=0
        )
        bound = tl.load(
            candidate_variation + parent, mask=live, other=0.0
        )
        count = _child_count(
            parent_ordinal,
            bound,
            rms,
            epsilon,
            child_capacity,
            live,
            SCALE,
        )
        prefix = tl.cumsum(count, axis=0) - count
        for slot in range(4):
            child_live = live & (slot < count)
            output = output_base + emitted + prefix + slot
            store_live = child_live & (output < ROW_CAPACITY)
            ordinal = tl.where(
                SCALE == 0,
                parent_ordinal,
                parent_ordinal * 4 + slot,
            )
            tl.store(candidate_documents + output, document, mask=store_live)
            tl.store(candidate_scales + output, SCALE + 1, mask=store_live)
            tl.store(candidate_ordinals + output, ordinal, mask=store_live)
            tl.store(candidate_parents + output, parent, mask=store_live)
            tl.store(candidate_parent_slots + output, slot, mask=store_live)
            tl.store(candidate_masks + output, 0, mask=store_live)
            tl.store(candidate_keep + output, False, mask=store_live)
        emitted += tl.sum(count.to(tl.int64), axis=0)
        cursor += BLOCK


@triton.jit
def _retain_and_link_by_document_kernel(
    scale_document_offsets,
    candidate_significant,
    candidate_masks,
    candidate_keep,
    candidate_parents,
    candidate_parent_slots,
    status,
    SCALE: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    live_document = (document < DOCUMENTS) & (tl.load(status) == 0)
    offset_base = SCALE * (DOCUMENT_CAPACITY + 1)
    start = tl.load(
        scale_document_offsets + offset_base + document,
        mask=live_document,
        other=0,
    )
    stop = tl.load(
        scale_document_offsets + offset_base + document + 1,
        mask=live_document,
        other=0,
    )
    start = tl.minimum(start, ROW_CAPACITY)
    stop = tl.minimum(tl.maximum(stop, start), ROW_CAPACITY)
    cursor = tl.zeros((), tl.int64)
    while cursor < stop - start:
        row = start + cursor + lane
        live = live_document & (row < stop)
        significant = tl.load(
            candidate_significant + row, mask=live, other=False
        )
        mask = tl.load(candidate_masks + row, mask=live, other=0)
        keep = live & ((SCALE == 0) | significant | (mask != 0))
        tl.store(candidate_keep + row, keep, mask=live)
        parent = tl.load(candidate_parents + row, mask=keep, other=-1)
        slot = tl.load(candidate_parent_slots + row, mask=keep, other=0)
        bit = tl.where(SCALE == 1, 1, 1 << slot)
        tl.atomic_or(
            candidate_masks + parent,
            bit,
            mask=keep & (parent >= 0) & (parent < ROW_CAPACITY),
        )
        cursor += BLOCK


@triton.jit
def _final_offsets_kernel(
    scale_document_counts,
    scale_offsets,
    scale_document_offsets,
    logical_row_count,
    status,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    scale_base = tl.zeros(document.shape, tl.int64)
    for scale in range(SCALES):
        live = (document < DOCUMENTS) & (tl.load(status) == 0)
        count = tl.load(
            scale_document_counts + scale * DOCUMENT_CAPACITY + document,
            mask=live,
            other=0,
        )
        prefix = tl.cumsum(count, axis=0) - count
        scale_total = tl.sum(count, axis=0)
        tl.store(scale_offsets + scale, scale_base, mask=document == 0)
        tl.store(
            scale_document_offsets + scale * (DOCUMENT_CAPACITY + 1) + document,
            scale_base + prefix,
            mask=live,
        )
        tl.store(
            scale_document_offsets + scale * (DOCUMENT_CAPACITY + 1) + DOCUMENTS,
            scale_base + scale_total,
            mask=document == 0,
        )
        scale_base += scale_total
    tl.store(scale_offsets + SCALES, scale_base, mask=document == 0)
    tl.store(logical_row_count, scale_base, mask=document == 0)


@triton.jit
def _count_retained_by_scale_document_kernel(
    candidate_scale_document_offsets,
    candidate_keep,
    scale_document_counts,
    status,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    scale = program // DOCUMENTS
    document = program % DOCUMENTS
    live_program = (scale < SCALES) & (tl.load(status) == 0)
    lane = tl.arange(0, BLOCK)
    offset_base = scale * (DOCUMENT_CAPACITY + 1)
    start = tl.load(
        candidate_scale_document_offsets + offset_base + document,
        mask=live_program,
        other=0,
    )
    stop = tl.load(
        candidate_scale_document_offsets + offset_base + document + 1,
        mask=live_program,
        other=0,
    )
    start = tl.minimum(start, ROW_CAPACITY)
    stop = tl.minimum(tl.maximum(stop, start), ROW_CAPACITY)
    cursor = tl.zeros((), tl.int64)
    total = tl.zeros((), tl.int64)
    while cursor < stop - start:
        row = start + cursor + lane
        live = live_program & (row < stop)
        keep = tl.load(candidate_keep + row, mask=live, other=False)
        total += tl.sum(keep.to(tl.int64), axis=0)
        cursor += BLOCK
    tl.store(
        scale_document_counts + scale * DOCUMENT_CAPACITY + document,
        total,
        mask=live_program,
    )


@triton.jit
def _compact_by_scale_document_kernel(
    candidate_scale_document_offsets,
    output_scale_document_offsets,
    candidate_values,
    candidate_ordinals,
    candidate_valid_counts,
    candidate_significant,
    candidate_masks,
    candidate_keep,
    values,
    documents,
    scales,
    ordinals,
    valid_counts,
    significant,
    masks,
    scale_squared_sums,
    status,
    SCALES: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_CAPACITY: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    scale = program // DOCUMENTS
    document = program % DOCUMENTS
    live_program = (scale < SCALES) & (tl.load(status) == 0)
    lane = tl.arange(0, BLOCK)
    offset_base = scale * (DOCUMENT_CAPACITY + 1)
    start = tl.load(
        candidate_scale_document_offsets + offset_base + document,
        mask=live_program,
        other=0,
    )
    stop = tl.load(
        candidate_scale_document_offsets + offset_base + document + 1,
        mask=live_program,
        other=0,
    )
    start = tl.minimum(start, ROW_CAPACITY)
    stop = tl.minimum(tl.maximum(stop, start), ROW_CAPACITY)
    output_base = tl.load(
        output_scale_document_offsets + offset_base + document,
        mask=live_program,
        other=0,
    )
    cursor = tl.zeros((), tl.int64)
    emitted = tl.zeros((), tl.int64)
    square_total = tl.zeros((), tl.float32)
    while cursor < stop - start:
        row = start + cursor + lane
        live = live_program & (row < stop)
        keep = tl.load(candidate_keep + row, mask=live, other=False)
        prefix = tl.cumsum(keep.to(tl.int32), axis=0) - keep.to(tl.int32)
        output = output_base + emitted + prefix
        valid = tl.load(
            candidate_valid_counts + row, mask=keep, other=0
        )
        output_live = keep & (output < ROW_CAPACITY)
        tl.store(documents + output, document, mask=output_live)
        tl.store(scales + output, scale, mask=output_live)
        tl.store(
            ordinals + output,
            tl.load(candidate_ordinals + row, mask=keep, other=0),
            mask=output_live,
        )
        tl.store(valid_counts + output, valid, mask=output_live)
        tl.store(
            significant + output,
            tl.load(candidate_significant + row, mask=keep, other=False),
            mask=output_live,
        )
        tl.store(
            masks + output,
            tl.load(candidate_masks + row, mask=keep, other=0),
            mask=output_live,
        )
        lane_square = tl.zeros(lane.shape, tl.float32)
        for column in range(ROW_WIDTH):
            value = tl.load(
                candidate_values + row * ROW_WIDTH + column,
                mask=keep & (column < valid),
                other=0.0,
            )
            tl.store(
                values + output * ROW_WIDTH + column,
                value,
                mask=output_live,
            )
            lane_square += value.to(tl.float32) * value.to(tl.float32)
        square_total += tl.sum(tl.where(keep, lane_square, 0.0), axis=0)
        emitted += tl.sum(keep.to(tl.int64), axis=0)
        cursor += BLOCK
    tl.store(
        scale_squared_sums + scale * DOCUMENT_CAPACITY + document,
        square_total,
        mask=live_program,
    )


def execute_sparse_haar_traversal(
    image_sizes: torch.Tensor,
    levels: torch.Tensor,
    relative_epsilon: torch.Tensor,
    document_kind_ids: torch.Tensor,
    document_artifact_ids: torch.Tensor,
    document_parameter_bytes: torch.Tensor,
    document_parameter_offsets: torch.Tensor,
    document_float_values: torch.Tensor,
    document_float_offsets: torch.Tensor,
    document_integer_values: torch.Tensor,
    document_integer_offsets: torch.Tensor,
    artifact_float_values: torch.Tensor,
    artifact_integer_values: torch.Tensor,
    kind_artifact_descriptors: torch.Tensor,
    workspace: PackedAnalyticTraversalWorkspace,
    *,
    maximum_scale_count: int,
    maximum_morton_bit_count: int,
    maximum_field_depth: int,
    maximum_root_row_count: int,
    channels: int,
    cells_per_brick: int,
) -> None:
    """Launch a counted traversal over explicit borrowed tensor operands."""

    documents = image_sizes.shape[0]
    scales = maximum_scale_count
    document_block = triton.next_power_of_2(workspace.document_capacity)
    row_block = 128
    _initialize_metadata_kernel[(1,)](
        image_sizes,
        levels,
        workspace.candidate_count,
        workspace.required_row_capacity,
        workspace.required_work_capacity,
        workspace.status,
        workspace.scale_candidate_offsets,
        workspace.candidate_scale_document_offsets,
        workspace.scale_capacities,
        workspace.document_scale_counts,
        workspace.ground_truth_scale_valid_counts,
        workspace.field_geometry,
        workspace.coefficient_layout_geometry,
        DOCUMENTS=documents,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        SCALES=scales,
        CELLS=cells_per_brick,
        CHANNELS=channels,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=document_block,
    )
    _fill_roots_kernel[
        (documents, triton.cdiv(maximum_root_row_count, row_block))
    ](
        workspace.candidate_scale_document_offsets,
        workspace.scale_capacities,
        workspace.candidate_document_ids,
        workspace.candidate_scale_ids,
        workspace.candidate_ordinals,
        workspace.candidate_parent_indices,
        workspace.candidate_parent_slots,
        workspace.candidate_successor_masks,
        workspace.candidate_keep,
        workspace.status,
        DOCUMENTS=documents,
        SCALES=scales,
        MAXIMUM_ROOT_ROWS=maximum_root_row_count,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=row_block,
    )
    for scale in range(scales):
        execute_packed_analytic_field(
            document_kind_ids,
            document_artifact_ids,
            document_parameter_bytes,
            document_parameter_offsets,
            document_float_values,
            document_float_offsets,
            document_integer_values,
            document_integer_offsets,
            artifact_float_values,
            artifact_integer_values,
            kind_artifact_descriptors,
            workspace.scale_candidate_offsets,
            scale,
            workspace.candidate_document_ids,
            workspace.candidate_scale_ids,
            workspace.candidate_ordinals,
            workspace.candidate_parent_indices,
            workspace.candidate_parent_indices,
            image_sizes,
            levels,
            relative_epsilon,
            maximum_morton_bit_count,
            (
                maximum_field_depth
                if scale == 0
                else max(maximum_field_depth - scale, 0)
            ),
            workspace.candidate_values,
            workspace.candidate_valid_counts,
            workspace.candidate_significant,
            workspace.candidate_variation_bounds,
            workspace.document_rms,
            workspace.document_square_sums,
            workspace.required_work_capacity,
            workspace.status,
            workspace.work_classes,
            workspace.work_sums,
            workspace.work_square_sums,
            workspace.root_work_indices,
        )
        if scale + 1 == scales:
            continue
        _count_children_by_document_kernel[(documents,)](
            workspace.candidate_scale_document_offsets,
            workspace.candidate_ordinals,
            workspace.candidate_variation_bounds,
            workspace.document_rms,
            relative_epsilon,
            workspace.scale_capacities,
            workspace.scale_document_counts,
            workspace.status,
            SCALE=scale,
            SCALES=scales,
            DOCUMENTS=documents,
            DOCUMENT_CAPACITY=workspace.document_capacity,
            ROW_CAPACITY=workspace.row_capacity,
            BLOCK=128,
        )
        _prefix_child_documents_kernel[(1,)](
            workspace.scale_document_counts,
            workspace.candidate_scale_document_offsets,
            workspace.scale_candidate_offsets,
            workspace.candidate_count,
            workspace.required_row_capacity,
            workspace.status,
            SCALE=scale,
            DOCUMENTS=documents,
            DOCUMENT_CAPACITY=workspace.document_capacity,
            ROW_CAPACITY=workspace.row_capacity,
            BLOCK=document_block,
        )
        _emit_children_by_document_kernel[(documents,)](
            workspace.candidate_scale_document_offsets,
            workspace.scale_capacities,
            workspace.candidate_document_ids,
            workspace.candidate_scale_ids,
            workspace.candidate_ordinals,
            workspace.candidate_parent_indices,
            workspace.candidate_parent_slots,
            workspace.candidate_successor_masks,
            workspace.candidate_keep,
            workspace.candidate_variation_bounds,
            workspace.document_rms,
            relative_epsilon,
            workspace.status,
            SCALE=scale,
            SCALES=scales,
            DOCUMENTS=documents,
            DOCUMENT_CAPACITY=workspace.document_capacity,
            ROW_CAPACITY=workspace.row_capacity,
            BLOCK=128,
        )
    for scale in reversed(range(scales)):
        _retain_and_link_by_document_kernel[(documents,)](
            workspace.candidate_scale_document_offsets,
            workspace.candidate_significant,
            workspace.candidate_successor_masks,
            workspace.candidate_keep,
            workspace.candidate_parent_indices,
            workspace.candidate_parent_slots,
            workspace.status,
            SCALE=scale,
            DOCUMENTS=documents,
            DOCUMENT_CAPACITY=workspace.document_capacity,
            ROW_CAPACITY=workspace.row_capacity,
            BLOCK=128,
        )
    _count_retained_by_scale_document_kernel[(scales * documents,)](
        workspace.candidate_scale_document_offsets,
        workspace.candidate_keep,
        workspace.scale_document_counts,
        workspace.status,
        SCALES=scales,
        DOCUMENTS=documents,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=128,
    )
    _final_offsets_kernel[(1,)](
        workspace.scale_document_counts,
        workspace.scale_offsets,
        workspace.scale_document_offsets,
        workspace.logical_row_count,
        workspace.status,
        SCALES=scales,
        DOCUMENTS=documents,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        BLOCK=document_block,
    )
    _compact_by_scale_document_kernel[(scales * documents,)](
        workspace.candidate_scale_document_offsets,
        workspace.scale_document_offsets,
        workspace.candidate_values,
        workspace.candidate_ordinals,
        workspace.candidate_valid_counts,
        workspace.candidate_significant,
        workspace.candidate_successor_masks,
        workspace.candidate_keep,
        workspace.values,
        workspace.document_ids,
        workspace.scale_ids,
        workspace.ordinals,
        workspace.valid_counts,
        workspace.significant,
        workspace.successor_masks,
        workspace.ground_truth_scale_squared_sums,
        workspace.status,
        SCALES=scales,
        DOCUMENTS=documents,
        DOCUMENT_CAPACITY=workspace.document_capacity,
        ROW_WIDTH=workspace.values.shape[1],
        ROW_CAPACITY=workspace.row_capacity,
        BLOCK=128,
    )


__all__ = ["execute_sparse_haar_traversal"]
