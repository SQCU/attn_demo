"""Adaptive sparse-tree fold from analytic moments to keyed Haar rows.

The moment, expansion-measure, and expansion-predicate programs are operands
of one root-parallel fold. Each independent coarsest Morton root retains only
its local reduction stack and emits keyed Haar rows while unwinding. Image
depth remains tensor data rather than host scheduling or launch structure.
"""

import torch
import triton
import triton.language as tl

from .analytic_field_triton import CHANNELS_TL
from .sparse_haar_addressing import (
    compact_rectangular_morton_coordinates,
    compact_rectangular_morton_rank,
    find_or_insert_sparse_coefficient_key,
)
from .triton_function_composition import (
    AnalyticMomentFunctional,
    evaluate_analytic_moment_functional,
)


@triton.jit
def _stack_read(values, pointer, slots):
    return tl.sum(
        tl.where(slots == pointer[:, None], values, 0),
        axis=1,
    )


@triton.jit
def _stack_write(values, pointer, slots, update, active):
    selected = active[:, None] & (slots == pointer[:, None])
    return tl.where(selected, update[:, None], values)


@triton.jit(
    do_not_specialize=[
        "output_capacity",
        "scratch_capacity",
        "documents",
        "maximum_root_cells",
        "maximum_morton_bit_count",
    ],
    do_not_specialize_on_alignment=["output_capacity", "scratch_capacity"],
)
def _lower_analytic_roots_kernel(
    document_producer_ids,
    document_artifact_ids,
    document_float_values,
    document_float_offsets,
    document_integer_values,
    document_integer_offsets,
    artifact_float_values,
    artifact_integer_values,
    descriptors,
    image_sizes,
    levels,
    expansion_integer_operands,
    expansion_float_operands,
    document_energy,
    scratch_sums,
    output_document_ids,
    output_scale_ids,
    output_ordinals,
    output_values,
    output_count,
    required_work_capacity,
    required_row_capacity,
    status,
    output_capacity,
    scratch_capacity,
    documents,
    maximum_root_cells,
    maximum_morton_bit_count,
    MOMENT_FUNCTIONS: tl.constexpr,
    EXPANSION_MEASURE: tl.constexpr,
    EXPANSION_PREDICATE: tl.constexpr,
    EXPANSION_INTEGER_STRIDE: tl.constexpr,
    EXPANSION_FLOAT_STRIDE: tl.constexpr,
    CELLS_PER_BRICK: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    ACTIVE_SCALE_COUNT: tl.constexpr,
    STACK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    root = (tl.program_id(0) * BLOCK + lane).to(tl.int64)
    root_total = documents.to(tl.int64) * maximum_root_cells.to(tl.int64)
    physical = root < root_total
    document = root // maximum_root_cells
    root_rank = root - document * maximum_root_cells
    level = tl.load(levels + document, mask=physical, other=0)
    root_size = 1 << level
    height = tl.load(image_sizes + document * 2, mask=physical, other=1)
    width = tl.load(image_sizes + document * 2 + 1, mask=physical, other=1)
    root_height = (height + root_size - 1) // root_size
    root_width = (width + root_size - 1) // root_size
    active = physical & (root_rank < root_height * root_width)
    root_row, root_column = compact_rectangular_morton_coordinates(
        root_rank,
        root_height,
        root_width,
        maximum_morton_bit_count,
    )

    scratch_required = root_total * STACK_SIZE * 4
    scratch_fits = scratch_required <= scratch_capacity
    leader = (tl.program_id(0) == 0) & (lane == 0)
    scratch_required_lanes = tl.full((BLOCK,), 0, tl.int64)
    scratch_required_lanes += scratch_required
    tl.atomic_max(
        required_work_capacity + lane * 0,
        scratch_required_lanes,
        mask=leader,
    )
    tl.atomic_or(
        status + lane * 0,
        tl.full((BLOCK,), 1, tl.int32),
        mask=leader & ~scratch_fits,
    )
    active &= scratch_fits

    slots = tl.arange(0, STACK_SIZE)[None, :]
    top_stack = tl.zeros((BLOCK, STACK_SIZE), tl.int64)
    left_stack = tl.zeros((BLOCK, STACK_SIZE), tl.int64)
    size_stack = tl.full((BLOCK, STACK_SIZE), 1, tl.int64)
    child_stack = tl.zeros((BLOCK, STACK_SIZE), tl.int32)
    pointer = tl.zeros((BLOCK,), tl.int32)
    top_stack = _stack_write(
        top_stack, pointer, slots, root_row * root_size, active
    )
    left_stack = _stack_write(
        left_stack, pointer, slots, root_column * root_size, active
    )
    size_stack = _stack_write(
        size_stack, pointer, slots, root_size, active
    )

    artifact_id = tl.load(
        document_artifact_ids + document, mask=active, other=0
    )
    producer = tl.load(
        document_producer_ids + document, mask=active, other=-1
    )
    float_offset = tl.load(
        document_float_offsets + document, mask=active, other=0
    )
    integer_offset = tl.load(
        document_integer_offsets + document, mask=active, other=0
    )
    parameter = document_float_values + float_offset
    integer_parameter = document_integer_values + integer_offset

    while tl.sum(active.to(tl.int32), axis=0) > 0:
        top = _stack_read(top_stack, pointer, slots)
        left = _stack_read(left_stack, pointer, slots)
        size = _stack_read(size_stack, pointer, slots)
        child = _stack_read(child_stack, pointer, slots)
        entering = active & (child == 0)
        moments = evaluate_analytic_moment_functional(
            producer,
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
            entering,
            maximum_morton_bit_count,
            LEAVES=MOMENT_FUNCTIONS,
        )
        requested_split = (
            entering
            & ~moments[0]
            & (size > 1)
            & (pointer + 1 < ACTIVE_SCALE_COUNT)
        )
        expansion_measure = EXPANSION_MEASURE(
            top,
            left,
            size,
            height,
            width,
            pointer,
            maximum_morton_bit_count,
        )
        split = EXPANSION_PREDICATE(
            expansion_measure,
            expansion_integer_operands,
            expansion_float_operands,
            document,
            requested_split,
            INTEGER_STRIDE=EXPANSION_INTEGER_STRIDE,
            _FLOAT_STRIDE=EXPANSION_FLOAT_STRIDE,
            CELLS_PER_BRICK=CELLS_PER_BRICK,
        )
        resolved = entering & (moments[0] | ~split)

        scratch_base = (root * STACK_SIZE + pointer) * 4
        branch = active & (child == 4)
        q0_0 = tl.load(
            scratch_sums + (scratch_base + 0) * 3,
            mask=branch,
            other=0.0,
        )
        q1_0 = tl.load(
            scratch_sums + (scratch_base + 1) * 3,
            mask=branch,
            other=0.0,
        )
        q2_0 = tl.load(
            scratch_sums + (scratch_base + 2) * 3,
            mask=branch,
            other=0.0,
        )
        q3_0 = tl.load(
            scratch_sums + (scratch_base + 3) * 3,
            mask=branch,
            other=0.0,
        )
        q0_1 = tl.load(
            scratch_sums + (scratch_base + 0) * 3 + 1,
            mask=branch,
            other=0.0,
        )
        q1_1 = tl.load(
            scratch_sums + (scratch_base + 1) * 3 + 1,
            mask=branch,
            other=0.0,
        )
        q2_1 = tl.load(
            scratch_sums + (scratch_base + 2) * 3 + 1,
            mask=branch,
            other=0.0,
        )
        q3_1 = tl.load(
            scratch_sums + (scratch_base + 3) * 3 + 1,
            mask=branch,
            other=0.0,
        )
        q0_2 = tl.load(
            scratch_sums + (scratch_base + 0) * 3 + 2,
            mask=branch,
            other=0.0,
        )
        q1_2 = tl.load(
            scratch_sums + (scratch_base + 1) * 3 + 2,
            mask=branch,
            other=0.0,
        )
        q2_2 = tl.load(
            scratch_sums + (scratch_base + 2) * 3 + 2,
            mask=branch,
            other=0.0,
        )
        q3_2 = tl.load(
            scratch_sums + (scratch_base + 3) * 3 + 2,
            mask=branch,
            other=0.0,
        )
        sum0 = tl.where(
            branch,
            q0_0 + q1_0 + q2_0 + q3_0,
            moments[2],
        )
        sum1 = tl.where(
            branch,
            q0_1 + q1_1 + q2_1 + q3_1,
            moments[3],
        )
        sum2 = tl.where(
            branch,
            q0_2 + q1_2 + q2_2 + q3_2,
            moments[4],
        )
        tl.atomic_add(
            document_energy + document,
            moments[5] + moments[6] + moments[7],
            mask=resolved,
        )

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
        detail, detail_stored, detail_created = (
            find_or_insert_sparse_coefficient_key(
                output_document_ids,
                output_scale_ids,
                output_ordinals,
                document,
                pointer.to(tl.int64) + 1,
                brick,
                branch,
                output_capacity,
            )
        )
        inverse_span = 1.0 / size.to(tl.float32)
        for channel in range(CHANNELS_TL):
            q0 = tl.where(
                channel == 0, q0_0, tl.where(channel == 1, q0_1, q0_2)
            )
            q1 = tl.where(
                channel == 0, q1_0, tl.where(channel == 1, q1_1, q1_2)
            )
            q2 = tl.where(
                channel == 0, q2_0, tl.where(channel == 1, q2_1, q2_2)
            )
            q3 = tl.where(
                channel == 0, q3_0, tl.where(channel == 1, q3_1, q3_2)
            )
            horizontal = (q0 - q1 + q2 - q3) * inverse_span
            vertical = (q0 + q1 - q2 - q3) * inverse_span
            diagonal = (q0 - q1 - q2 + q3) * inverse_span
            for orientation in range(3):
                value = tl.where(
                    orientation == 0,
                    horizontal,
                    tl.where(orientation == 1, vertical, diagonal),
                )
                column = (
                    cell * (3 * CHANNELS_TL)
                    + orientation * CHANNELS_TL
                    + channel
                )
                tl.atomic_add(
                    output_values + detail * ROW_WIDTH + column,
                    value,
                    mask=detail_stored & (value != 0.0),
                )

        completed = resolved | branch
        root_complete = completed & (pointer == 0)
        root_brick = root_rank // CELLS_PER_BRICK
        root_cell = root_rank - root_brick * CELLS_PER_BRICK
        approximation, approximation_stored, approximation_created = (
            find_or_insert_sparse_coefficient_key(
                output_document_ids,
                output_scale_ids,
                output_ordinals,
                document,
                tl.zeros(document.shape, tl.int64),
                root_brick,
                root_complete,
                output_capacity,
            )
        )
        for channel in range(CHANNELS_TL):
            value = tl.where(
                channel == 0,
                sum0,
                tl.where(channel == 1, sum1, sum2),
            ) / root_size.to(tl.float32)
            tl.atomic_add(
                output_values
                + approximation * ROW_WIDTH
                + root_cell * CHANNELS_TL
                + channel,
                value,
                mask=approximation_stored,
            )

        created = detail_created.to(tl.int32) + approximation_created.to(
            tl.int32
        )
        created_count = tl.sum(created, axis=0)
        logical_base = tl.atomic_add(
            output_count, created_count, mask=created_count != 0
        )
        tl.atomic_max(
            required_row_capacity,
            logical_base + created_count,
            mask=created_count != 0,
        )
        failed = (branch & ~detail_stored) | (
            root_complete & ~approximation_stored
        )
        tl.atomic_or(
            status,
            16,
            mask=tl.sum(failed.to(tl.int32), axis=0) != 0,
        )

        active &= ~root_complete
        parent_pointer = pointer - 1
        return_to_parent = completed & (pointer > 0)
        parent_child = _stack_read(
            child_stack, parent_pointer, slots
        ) - 1
        parent_scratch = (
            (root * STACK_SIZE + parent_pointer) * 4 + parent_child
        )
        tl.store(
            scratch_sums + parent_scratch * 3,
            sum0,
            mask=return_to_parent,
        )
        tl.store(
            scratch_sums + parent_scratch * 3 + 1,
            sum1,
            mask=return_to_parent,
        )
        tl.store(
            scratch_sums + parent_scratch * 3 + 2,
            sum2,
            mask=return_to_parent,
        )
        pointer = tl.where(return_to_parent, parent_pointer, pointer)
        child = _stack_read(child_stack, pointer, slots)
        descend = (
            active
            & ~completed
            & (split | (child > 0))
            & (child < 4)
        )
        child_stack = _stack_write(
            child_stack, pointer, slots, child + 1, descend
        )
        half = size >> 1
        pointer = tl.where(descend, pointer + 1, pointer)
        top_stack = _stack_write(
            top_stack,
            pointer,
            slots,
            top + tl.where((child & 2) != 0, half, 0),
            descend,
        )
        left_stack = _stack_write(
            left_stack,
            pointer,
            slots,
            left + tl.where((child & 1) != 0, half, 0),
            descend,
        )
        size_stack = _stack_write(
            size_stack, pointer, slots, half, descend
        )
        child_stack = _stack_write(
            child_stack,
            pointer,
            slots,
            tl.zeros(child.shape, tl.int32),
            descend,
        )


def fold_sparse_haar_moments(
    document_producer_ids: torch.Tensor,
    moment_functional: AnalyticMomentFunctional,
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
    expansion_integer_operands: torch.Tensor,
    expansion_float_operands: torch.Tensor,
    scratch_sums: torch.Tensor,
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
    expansion_measure: object,
    expansion_predicate: object,
) -> None:
    """Apply one composed moment functional over independent Morton roots."""

    documents = image_sizes.shape[0]
    roots = documents * maximum_root_cells
    block = 8
    stack_size = triton.next_power_of_2(scale_capacity + 1)
    _lower_analytic_roots_kernel[(triton.cdiv(roots, block),)](
        document_producer_ids,
        document_artifact_ids,
        document_float_values,
        document_float_offsets,
        document_integer_values,
        document_integer_offsets,
        artifact_float_values,
        artifact_integer_values,
        descriptors,
        image_sizes,
        levels,
        expansion_integer_operands,
        expansion_float_operands,
        document_energy,
        scratch_sums,
        output_document_ids,
        output_scale_ids,
        output_ordinals,
        output_values,
        output_count,
        required_work_capacity,
        required_row_capacity,
        status,
        output_document_ids.shape[0],
        scratch_sums.shape[0],
        documents,
        maximum_root_cells,
        maximum_morton_bit_count,
        MOMENT_FUNCTIONS=moment_functional.leaves,
        EXPANSION_MEASURE=expansion_measure,
        EXPANSION_PREDICATE=expansion_predicate,
        EXPANSION_INTEGER_STRIDE=expansion_integer_operands.size(1),
        EXPANSION_FLOAT_STRIDE=expansion_float_operands.size(1),
        CELLS_PER_BRICK=cells_per_brick,
        ROW_WIDTH=output_values.shape[1],
        ACTIVE_SCALE_COUNT=scale_capacity,
        STACK_SIZE=stack_size,
        BLOCK=block,
        num_warps=1,
    )


__all__ = ["fold_sparse_haar_moments"]
