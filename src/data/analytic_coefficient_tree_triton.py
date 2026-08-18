"""Parallel analytic-scene lowering directly into sparse Haar rows.

The geometric quadtree is an intermediate relation, not a Python scheduler.
Every unresolved node in one wave is evaluated in parallel.  Resolved node
moments are reduced bottom-up into Haar coefficients, so no terminal-region ×
scale expansion, open-addressed region replay, or second geometry traversal is
performed.  The fixed wave sequence is intended to be captured once by the
source-owned CUDA graph; image depth remains device data.
"""

import torch
import triton
import triton.language as tl

from .analytic_field_triton import (
    CHANNELS_TL,
    DRAGON_KIND,
    DRAGON_KIND_TL,
    TEXT_CHECKERBOARD_RENDERER,
    TEXT_DRAGON_RENDERER,
    TEXT_DRAGON_RENDERER_TL,
    TEXT_KIND,
    TEXT_KIND_TL,
    TEXT_SOLID_RENDERER,
    TEXT_SOLID_RENDERER_TL,
    analytic_background_channel_sums,
    analytic_background_phase_moments,
    analytic_dragon_field_node_moments,
    analytic_morton_coordinates,
    analytic_text_field_node_moments,
)
from .sparse_haar_addressing import (
    compact_rectangular_morton_rank,
    find_or_insert_sparse_coefficient_key,
)


@triton.jit(
    do_not_specialize=[
        "node_capacity",
        "maximum_root_cells",
        "documents",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["node_capacity"],
)
def _seed_analytic_tree_kernel(
    image_sizes,
    levels,
    node_documents,
    node_tops,
    node_lefts,
    node_sizes,
    node_sums,
    node_first_children,
    node_count,
    document_node_counts,
    wave_offsets,
    required_capacity,
    status,
    node_capacity,
    maximum_root_cells,
    documents,
    maximum_morton_bit_count,
    BLOCK: tl.constexpr,
):
    node = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    root_total = documents.to(tl.int64) * maximum_root_cells.to(tl.int64)
    physical = node < tl.minimum(root_total, node_capacity)
    document = node // maximum_root_cells
    rank = node - document * maximum_root_cells
    level = tl.load(levels + document, mask=physical, other=0)
    size = 1 << level
    height = tl.load(image_sizes + document * 2, mask=physical, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=physical, other=1)
    shape_height = (height + size - 1) // size
    shape_width = (width + size - 1) // size
    live = physical & (rank < shape_height * shape_width)
    row, column = analytic_morton_coordinates(
        rank, shape_height, shape_width, maximum_morton_bit_count
    )
    tl.store(node_documents + node, document, mask=physical)
    tl.store(node_tops + node, row * size, mask=physical)
    tl.store(node_lefts + node, column * size, mask=physical)
    tl.store(node_sizes + node, tl.where(live, size, 0), mask=physical)
    tl.store(node_first_children + node, -2, mask=physical)
    for channel in range(CHANNELS_TL):
        tl.store(node_sums + node * 3 + channel, 0.0, mask=physical)
    leader = tl.program_id(0) == 0
    stored_total = tl.minimum(root_total, node_capacity)
    tl.store(node_count, stored_total, mask=leader)
    tl.store(wave_offsets, 0, mask=leader)
    tl.store(wave_offsets + 1, stored_total, mask=leader)
    tl.atomic_max(required_capacity, root_total, mask=leader)
    tl.atomic_or(status, 1, mask=leader & (root_total > node_capacity))
    root_count = shape_height * shape_width
    tl.store(
        document_node_counts + document,
        root_count,
        mask=physical & (rank == 0),
    )


@triton.jit(
    do_not_specialize=[
        "node_capacity",
        "documents",
        "wave",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["node_capacity"],
)
def _expand_analytic_tree_wave_kernel(
    document_kind_ids,
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    document_integer_values,
    document_integer_offsets,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    image_sizes,
    node_documents,
    node_tops,
    node_lefts,
    node_sizes,
    node_sums,
    node_first_children,
    node_count,
    document_node_counts,
    wave_offsets,
    rejection_budget,
    document_energy,
    required_capacity,
    status,
    node_capacity,
    documents,
    wave,
    maximum_morton_bit_count,
    SOURCE_KIND: tl.constexpr,
    CELLS_PER_BRICK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    start = tl.load(wave_offsets + wave)
    stop = tl.minimum(tl.load(wave_offsets + wave + 1), node_capacity)
    node = start + tl.program_id(0) * BLOCK + lane
    stride = tl.num_programs(0) * BLOCK
    active = node < stop
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        document = tl.load(node_documents + node, mask=active, other=0)
        size = tl.load(node_sizes + node, mask=active, other=0)
        live = active & (document < documents) & (size > 0)
        top = tl.load(node_tops + node, mask=live, other=0)
        left = tl.load(node_lefts + node, mask=live, other=0)
        kind = tl.load(document_kind_ids + document, mask=live, other=0)
        artifact_id = tl.load(
            document_artifact_ids + document, mask=live, other=0
        )
        height = tl.load(image_sizes + document * 2, mask=live, other=1)
        width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
        float_offset = tl.load(
            document_float_offsets + document, mask=live, other=0
        )
        integer_offset = tl.load(
            document_integer_offsets + document, mask=live, other=0
        )
        parameter = document_float_values + float_offset
        integer_parameter = document_integer_values + integer_offset
        renderer_kind = tl.where(
            kind == DRAGON_KIND_TL,
            DRAGON_KIND_TL,
            TEXT_SOLID_RENDERER_TL + (artifact_id & 3),
        )
        if SOURCE_KIND == DRAGON_KIND_TL:
            source_live = live & (kind == DRAGON_KIND_TL)
        else:
            source_live = (
                live
                & (kind == TEXT_KIND_TL)
                & (renderer_kind == SOURCE_KIND)
            )
        if SOURCE_KIND == DRAGON_KIND_TL:
            moments = analytic_dragon_field_node_moments(
                artifact_id,
                parameter,
                integer_parameter,
                artifact_float_values,
                artifact_integer_values,
                descriptors,
                top,
                left,
                size,
                height,
                width,
                source_live,
                maximum_morton_bit_count,
            )
        else:
            moments = analytic_text_field_node_moments(
                artifact_id,
                parameter,
                integer_parameter,
                artifact_float_values,
                artifact_integer_values,
                descriptors,
                top,
                left,
                size,
                height,
                width,
                source_live,
                maximum_morton_bit_count,
                RENDERER_KIND=SOURCE_KIND,
            )
        budget = tl.load(rejection_budget + document, mask=source_live, other=-1)
        residual = (budget < 0) & (
            (renderer_kind == DRAGON_KIND_TL)
            | (renderer_kind == TEXT_DRAGON_RENDERER_TL)
        )
        area, sine_sum, sine_square = analytic_background_phase_moments(
            parameter, top, left, size, height, width
        )
        background0, background_square0 = analytic_background_channel_sums(
            parameter, area, sine_sum, sine_square, 0
        )
        background1, background_square1 = analytic_background_channel_sums(
            parameter, area, sine_sum, sine_square, 1
        )
        background2, background_square2 = analytic_background_channel_sums(
            parameter, area, sine_sum, sine_square, 2
        )
        sum0 = tl.where(residual, moments[2] - background0, moments[2])
        sum1 = tl.where(residual, moments[3] - background1, moments[3])
        sum2 = tl.where(residual, moments[4] - background2, moments[4])
        square0 = tl.where(
            residual, moments[5] - background_square0, moments[5]
        )
        square1 = tl.where(
            residual, moments[6] - background_square1, moments[6]
        )
        square2 = tl.where(
            residual, moments[7] - background_square2, moments[7]
        )
        terminal = source_live & moments[0]
        requested_split = source_live & ~moments[0] & (size > 1)
        node_limit = tl.maximum(budget * CELLS_PER_BRICK, 1)
        reservation = tl.atomic_add(
            document_node_counts + document,
            4,
            mask=requested_split & (budget >= 0),
        )
        split = requested_split & (
            (budget < 0) | (reservation + 4 <= node_limit)
        )
        budget_terminal = requested_split & ~split

        center_top = top + (size >> 1)
        center_left = left + (size >> 1)
        if SOURCE_KIND == DRAGON_KIND_TL:
            estimate = analytic_dragon_field_node_moments(
                artifact_id,
                parameter,
                integer_parameter,
                artifact_float_values,
                artifact_integer_values,
                descriptors,
                center_top,
                center_left,
                tl.full(size.shape, 1, tl.int64),
                height,
                width,
                budget_terminal,
                maximum_morton_bit_count,
            )
        else:
            estimate = analytic_text_field_node_moments(
                artifact_id,
                parameter,
                integer_parameter,
                artifact_float_values,
                artifact_integer_values,
                descriptors,
                center_top,
                center_left,
                tl.full(size.shape, 1, tl.int64),
                height,
                width,
                budget_terminal,
                maximum_morton_bit_count,
                RENDERER_KIND=SOURCE_KIND,
            )
        bounded_height = tl.maximum(tl.minimum(top + size, height) - top, 0)
        bounded_width = tl.maximum(tl.minimum(left + size, width) - left, 0)
        node_area = (bounded_height * bounded_width).to(tl.float32)
        point_area, point_sine, point_sine_square = (
            analytic_background_phase_moments(
                parameter,
                center_top,
                center_left,
                tl.full(size.shape, 1, tl.int64),
                height,
                width,
            )
        )
        point_background0, point_background_square0 = (
            analytic_background_channel_sums(
                parameter, point_area, point_sine, point_sine_square, 0
            )
        )
        point_background1, point_background_square1 = (
            analytic_background_channel_sums(
                parameter, point_area, point_sine, point_sine_square, 1
            )
        )
        point_background2, point_background_square2 = (
            analytic_background_channel_sums(
                parameter, point_area, point_sine, point_sine_square, 2
            )
        )
        estimate_sum0 = tl.where(
            residual, estimate[2] - point_background0, estimate[2]
        ) * node_area
        estimate_sum1 = tl.where(
            residual, estimate[3] - point_background1, estimate[3]
        ) * node_area
        estimate_sum2 = tl.where(
            residual, estimate[4] - point_background2, estimate[4]
        ) * node_area
        estimate_square0 = tl.where(
            residual, estimate[5] - point_background_square0, estimate[5]
        ) * node_area
        estimate_square1 = tl.where(
            residual, estimate[6] - point_background_square1, estimate[6]
        ) * node_area
        estimate_square2 = tl.where(
            residual, estimate[7] - point_background_square2, estimate[7]
        ) * node_area
        resolved = terminal | budget_terminal
        tl.store(
            node_sums + node * 3,
            tl.where(budget_terminal, estimate_sum0, sum0),
            mask=resolved,
        )
        tl.store(
            node_sums + node * 3 + 1,
            tl.where(budget_terminal, estimate_sum1, sum1),
            mask=resolved,
        )
        tl.store(
            node_sums + node * 3 + 2,
            tl.where(budget_terminal, estimate_sum2, sum2),
            mask=resolved,
        )
        tl.store(node_first_children + node, -1, mask=resolved)
        tl.atomic_add(
            document_energy + document,
            tl.where(
                budget_terminal,
                estimate_square0 + estimate_square1 + estimate_square2,
                square0 + square1 + square2,
            ),
            mask=resolved,
        )

        prefix = tl.cumsum(split.to(tl.int64), axis=0) - split.to(tl.int64)
        split_count = tl.sum(split.to(tl.int64), axis=0)
        child_base = tl.atomic_add(
            node_count, split_count * 4, mask=split_count != 0
        )
        first_child = child_base + prefix * 4
        stored_parent = split & (first_child + 3 < node_capacity)
        tl.store(
            node_first_children + node, first_child, mask=stored_parent
        )
        half = size >> 1
        for slot in range(4):
            child = first_child + slot
            stored = stored_parent & (child < node_capacity)
            tl.store(node_documents + child, document, mask=stored)
            tl.store(
                node_tops + child,
                top + ((slot & 2) != 0) * half,
                mask=stored,
            )
            tl.store(
                node_lefts + child,
                left + ((slot & 1) != 0) * half,
                mask=stored,
            )
            tl.store(node_sizes + child, half, mask=stored)
            tl.store(node_first_children + child, -2, mask=stored)
            for channel in range(CHANNELS_TL):
                tl.store(
                    node_sums + child * 3 + channel, 0.0, mask=stored
                )
        required = child_base + split_count * 4
        tl.atomic_max(
            required_capacity, required, mask=split_count != 0
        )
        failed = split & ~stored_parent
        tl.atomic_or(
            status,
            1,
            mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
        )
        node += stride
        active = node < stop


@triton.jit(do_not_specialize=["node_capacity", "wave"])
def _close_analytic_tree_wave_kernel(
    node_count,
    wave_offsets,
    required_capacity,
    status,
    node_capacity,
    wave,
):
    count = tl.load(node_count)
    tl.store(wave_offsets + wave + 2, tl.minimum(count, node_capacity))
    tl.atomic_max(required_capacity, count)
    tl.atomic_or(status, 1, mask=count > node_capacity)


@triton.jit(
    do_not_specialize=[
        "node_capacity",
        "output_capacity",
        "documents",
        "wave",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["node_capacity", "output_capacity"],
)
def _reduce_analytic_tree_wave_kernel(
    image_sizes,
    levels,
    node_documents,
    node_tops,
    node_lefts,
    node_sizes,
    node_sums,
    node_first_children,
    wave_offsets,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_values,
    output_count,
    required_capacity,
    status,
    node_capacity,
    output_capacity,
    documents,
    wave,
    maximum_morton_bit_count,
    CELLS_PER_BRICK: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    start = tl.load(wave_offsets + wave)
    stop = tl.minimum(tl.load(wave_offsets + wave + 1), node_capacity)
    node = start + tl.program_id(0) * BLOCK + lane
    stride = tl.num_programs(0) * BLOCK
    active = node < stop
    while tl.sum(active.to(tl.int32), axis=0) > 0:
        document = tl.load(node_documents + node, mask=active, other=0)
        size = tl.load(node_sizes + node, mask=active, other=0)
        live = active & (document < documents) & (size > 0)
        first_child = tl.load(
            node_first_children + node, mask=live, other=-2
        )
        branch = live & (first_child >= 0) & (
            first_child + 3 < node_capacity
        )
        child0 = tl.load(node_sums + first_child * 3, mask=branch, other=0.0)
        child1 = tl.load(
            node_sums + (first_child + 1) * 3, mask=branch, other=0.0
        )
        child2 = tl.load(
            node_sums + (first_child + 2) * 3, mask=branch, other=0.0
        )
        child3 = tl.load(
            node_sums + (first_child + 3) * 3, mask=branch, other=0.0
        )
        parent0 = tl.where(
            branch,
            child0 + child1 + child2 + child3,
            tl.load(node_sums + node * 3, mask=live, other=0.0),
        )
        child0_1 = tl.load(
            node_sums + first_child * 3 + 1, mask=branch, other=0.0
        )
        child1_1 = tl.load(
            node_sums + (first_child + 1) * 3 + 1,
            mask=branch,
            other=0.0,
        )
        child2_1 = tl.load(
            node_sums + (first_child + 2) * 3 + 1,
            mask=branch,
            other=0.0,
        )
        child3_1 = tl.load(
            node_sums + (first_child + 3) * 3 + 1,
            mask=branch,
            other=0.0,
        )
        parent1 = tl.where(
            branch,
            child0_1 + child1_1 + child2_1 + child3_1,
            tl.load(node_sums + node * 3 + 1, mask=live, other=0.0),
        )
        child0_2 = tl.load(
            node_sums + first_child * 3 + 2, mask=branch, other=0.0
        )
        child1_2 = tl.load(
            node_sums + (first_child + 1) * 3 + 2,
            mask=branch,
            other=0.0,
        )
        child2_2 = tl.load(
            node_sums + (first_child + 2) * 3 + 2,
            mask=branch,
            other=0.0,
        )
        child3_2 = tl.load(
            node_sums + (first_child + 3) * 3 + 2,
            mask=branch,
            other=0.0,
        )
        parent2 = tl.where(
            branch,
            child0_2 + child1_2 + child2_2 + child3_2,
            tl.load(node_sums + node * 3 + 2, mask=live, other=0.0),
        )
        tl.store(node_sums + node * 3, parent0, mask=live)
        tl.store(node_sums + node * 3 + 1, parent1, mask=live)
        tl.store(node_sums + node * 3 + 2, parent2, mask=live)

        top = tl.load(node_tops + node, mask=live, other=0)
        left = tl.load(node_lefts + node, mask=live, other=0)
        height = tl.load(image_sizes + document * 2, mask=live, other=1)
        width = tl.load(image_sizes + document * 2 + 1, mask=live, other=1)
        shape_height = (height + size - 1) // size
        shape_width = (width + size - 1) // size
        cell_row = top // size
        cell_column = left // size
        rank = compact_rectangular_morton_rank(
            cell_row,
            cell_column,
            shape_height,
            shape_width,
            maximum_morton_bit_count,
        )
        brick = rank // CELLS_PER_BRICK
        cell = rank - brick * CELLS_PER_BRICK

        approximation_live = live & (wave == 0)
        approximation, approximation_stored, approximation_created = (
            find_or_insert_sparse_coefficient_key(
                output_document_ids,
                output_scale_ids,
                output_ordinals,
                document,
                tl.zeros(document.shape, tl.int64),
                brick,
                approximation_live,
                output_capacity,
            )
        )
        inverse_span = 1.0 / size.to(tl.float32)
        for channel in range(CHANNELS_TL):
            parent = tl.where(
                channel == 0,
                parent0,
                tl.where(channel == 1, parent1, parent2),
            )
            tl.atomic_add(
                output_values
                + approximation * ROW_WIDTH
                + channel * CELLS_PER_BRICK
                + cell,
                parent * inverse_span,
                mask=approximation_stored,
            )

        detail_live = branch
        detail, detail_stored, detail_created = (
            find_or_insert_sparse_coefficient_key(
                output_document_ids,
                output_scale_ids,
                output_ordinals,
                document,
                tl.full(document.shape, wave + 1, tl.int64),
                brick,
                detail_live,
                output_capacity,
            )
        )
        for channel in range(CHANNELS_TL):
            ul = tl.where(
                channel == 0,
                child0,
                tl.where(channel == 1, child0_1, child0_2),
            )
            ur = tl.where(
                channel == 0,
                child1,
                tl.where(channel == 1, child1_1, child1_2),
            )
            ll = tl.where(
                channel == 0,
                child2,
                tl.where(channel == 1, child2_1, child2_2),
            )
            lr = tl.where(
                channel == 0,
                child3,
                tl.where(channel == 1, child3_1, child3_2),
            )
            horizontal = (ul - ur + ll - lr) * inverse_span
            vertical = (ul + ur - ll - lr) * inverse_span
            diagonal = (ul - ur - ll + lr) * inverse_span
            for orientation in range(3):
                value = tl.where(
                    orientation == 0,
                    horizontal,
                    tl.where(orientation == 1, vertical, diagonal),
                )
                column = (
                    orientation * CHANNELS_TL * CELLS_PER_BRICK
                    + channel * CELLS_PER_BRICK
                    + cell
                )
                tl.atomic_add(
                    output_values + detail * ROW_WIDTH + column,
                    value,
                    mask=detail_stored & (value != 0.0),
                )

        created = approximation_created.to(tl.int32) + detail_created.to(
            tl.int32
        )
        created_count = tl.sum(created, axis=0)
        logical_base = tl.atomic_add(
            output_count, created_count, mask=created_count != 0
        )
        tl.atomic_max(
            required_capacity,
            logical_base + created_count,
            mask=created_count != 0,
        )
        failed = (approximation_live & ~approximation_stored) | (
            detail_live & ~detail_stored
        )
        tl.atomic_or(
            status,
            16,
            mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
        )
        node += stride
        active = node < stop


def execute_analytic_coefficient_tree(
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
    levels: torch.Tensor,
    rejection_budget: torch.Tensor,
    node_documents: torch.Tensor,
    node_tops: torch.Tensor,
    node_lefts: torch.Tensor,
    node_sizes: torch.Tensor,
    node_sums: torch.Tensor,
    node_first_children: torch.Tensor,
    node_count: torch.Tensor,
    wave_offsets: torch.Tensor,
    document_node_counts: torch.Tensor,
    document_energy: torch.Tensor,
    output_document_ids: torch.Tensor,
    output_scale_ids: torch.Tensor,
    output_ordinals: torch.Tensor,
    output_values: torch.Tensor,
    output_count: torch.Tensor,
    required_work_capacity: torch.Tensor,
    required_row_capacity: torch.Tensor,
    status: torch.Tensor,
    *,
    scale_capacity: int,
    cells_per_brick: int,
    maximum_root_cells: int,
    maximum_morton_bit_count: int,
) -> None:
    """Lower one mixed analytic batch without terminal-region replay."""

    documents = image_sizes.shape[0]
    node_capacity = node_documents.shape[0]
    row_capacity = output_document_ids.shape[0]
    block = 128
    wave_offsets.zero_()
    document_node_counts[:documents].zero_()
    _seed_analytic_tree_kernel[
        (triton.cdiv(documents * maximum_root_cells, block),)
    ](
        image_sizes,
        levels,
        node_documents,
        node_tops,
        node_lefts,
        node_sizes,
        node_sums,
        node_first_children,
        node_count,
        document_node_counts,
        wave_offsets,
        required_work_capacity,
        status,
        node_capacity,
        maximum_root_cells,
        documents,
        maximum_morton_bit_count,
        BLOCK=block,
    )
    # Every expansion and reduction kernel is already a persistent
    # grid-stride program.  Launching one CTA for every physical arena tile
    # defeats that design: a counted frontier of a few thousand rows was
    # scheduling thousands of empty CTAs for every source kind and wave.
    # One resident CTA per SM covers the device while the grid-stride loop
    # consumes the device-authored wave terminal.
    resident_programs = torch.cuda.get_device_properties(
        node_documents.device
    ).multi_processor_count
    programs = min(
        resident_programs,
        triton.cdiv(node_capacity, block),
    )
    for wave in range(scale_capacity):
        for source_kind in (
            DRAGON_KIND,
            TEXT_SOLID_RENDERER,
            TEXT_CHECKERBOARD_RENDERER,
            TEXT_DRAGON_RENDERER,
        ):
            _expand_analytic_tree_wave_kernel[(programs,)](
                document_kind_ids,
                document_artifact_ids,
                document_float_values,
                document_float_offsets,
                document_integer_values,
                document_integer_offsets,
                artifact_float_values,
                artifact_integer_values,
                descriptors,
                image_sizes,
                node_documents,
                node_tops,
                node_lefts,
                node_sizes,
                node_sums,
                node_first_children,
                node_count,
                document_node_counts,
                wave_offsets,
                rejection_budget,
                document_energy,
                required_work_capacity,
                status,
                node_capacity,
                documents,
                wave,
                maximum_morton_bit_count,
                SOURCE_KIND=source_kind,
                CELLS_PER_BRICK=cells_per_brick,
                BLOCK=block,
                num_warps=4,
            )
        _close_analytic_tree_wave_kernel[(1,)](
            node_count,
            wave_offsets,
            required_work_capacity,
            status,
            node_capacity,
            wave,
        )
    for wave in reversed(range(scale_capacity)):
        _reduce_analytic_tree_wave_kernel[(programs,)](
            image_sizes,
            levels,
            node_documents,
            node_tops,
            node_lefts,
            node_sizes,
            node_sums,
            node_first_children,
            wave_offsets,
            output_document_ids,
            output_scale_ids,
            output_ordinals,
            output_values,
            output_count,
            required_row_capacity,
            status,
            node_capacity,
            row_capacity,
            documents,
            wave,
            maximum_morton_bit_count,
            CELLS_PER_BRICK=cells_per_brick,
            ROW_WIDTH=output_values.shape[1],
            BLOCK=block,
            num_warps=4,
        )


__all__ = ["execute_analytic_coefficient_tree"]
