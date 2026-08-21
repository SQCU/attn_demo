"""Graph-resident sufficient statistics for MiniMax-H3 behavior evaluation.

The kernels in this module are terminal measurement epilogues.  They consume
the architecturally visible prediction values, form both models' canonical
clean-state coordinates, and publish only exact scalar moments plus a fixed
metric-whitened CountSketch.  They never publish a prediction-sized canonical
output tensor.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class H3CanonicalPairMeasurement(NamedTuple):
    """Compact common-output coordinates and exact diagonal-metric moments."""

    teacher_sketch: torch.Tensor
    student_sketch: torch.Tensor
    moments: torch.Tensor


@triton.jit
def _row_squared_norm_kernel(
    values,
    output,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    value = tl.load(
        values + row * WIDTH + columns,
        mask=columns < WIDTH,
        other=0.0,
    ).to(tl.float32)
    tl.store(output + row, tl.sum(value * value, axis=0))


@triton.jit
def _canonical_pair_tile_kernel(
    teacher_base,
    teacher_scale,
    teacher_prediction,
    student_base,
    student_scale,
    student_prediction,
    metric_sqrt,
    sketch_buckets,
    sketch_signs,
    logical_point_count,
    partial_sketches,
    partial_moments,
    POINT_CAPACITY: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    SKETCH_WIDTH: tl.constexpr,
    TILE_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    point = tl.program_id(0)
    tile = tl.program_id(1)
    coordinates = tile * BLOCK + tl.arange(0, BLOCK)
    live = (
        (point < tl.minimum(tl.load(logical_point_count), POINT_CAPACITY))
        & (coordinates < OUTPUT_WIDTH)
    )
    locations = point * OUTPUT_WIDTH + coordinates
    teacher = (
        tl.load(teacher_base + locations, mask=live, other=0.0).to(tl.float32)
        + tl.load(teacher_scale + locations, mask=live, other=0.0).to(tl.float32)
        * tl.load(teacher_prediction + locations, mask=live, other=0.0).to(tl.float32)
    )
    student = (
        tl.load(student_base + locations, mask=live, other=0.0).to(tl.float32)
        + tl.load(student_scale + locations, mask=live, other=0.0).to(tl.float32)
        * tl.load(student_prediction + locations, mask=live, other=0.0).to(tl.float32)
    )
    whitening = tl.load(metric_sqrt + coordinates, mask=live, other=0.0).to(
        tl.float32
    )
    teacher = whitening * teacher
    student = whitening * student
    difference = student - teacher

    signs = tl.load(sketch_signs + coordinates, mask=live, other=0.0).to(tl.float32)
    buckets = tl.load(sketch_buckets + coordinates, mask=live, other=0).to(tl.int64)
    partial_base = (point * TILE_COUNT + tile) * SKETCH_WIDTH
    tl.atomic_add(
        partial_sketches + partial_base + buckets,
        signs * teacher,
        mask=live,
    )
    student_partial_base = (
        (POINT_CAPACITY * TILE_COUNT + point * TILE_COUNT + tile) * SKETCH_WIDTH
    )
    tl.atomic_add(
        partial_sketches + student_partial_base + buckets,
        signs * student,
        mask=live,
    )

    moment_base = (point * TILE_COUNT + tile) * 5
    tl.store(partial_moments + moment_base, tl.sum(difference * difference, axis=0))
    tl.store(partial_moments + moment_base + 1, tl.sum(teacher * teacher, axis=0))
    tl.store(partial_moments + moment_base + 2, tl.sum(student * student, axis=0))
    tl.store(partial_moments + moment_base + 3, tl.sum(teacher * student, axis=0))
    tl.store(partial_moments + moment_base + 4, tl.max(tl.abs(difference), axis=0))


@triton.jit
def _final_projection_pair_tile_kernel(
    noisy_state,
    teacher_prediction,
    student_prediction,
    centered_state,
    skip,
    residual_scale,
    teacher_state_to_clean,
    teacher_prediction_to_clean,
    student_clean_mean,
    metric_sqrt,
    sketch_buckets,
    sketch_signs,
    published_student_prediction,
    logical_point_count,
    partial_sketches,
    partial_moments,
    CENTERED_ROW_STRIDE: tl.constexpr,
    CENTERED_COLUMN_STRIDE: tl.constexpr,
    SKIP_ROW_STRIDE: tl.constexpr,
    SKIP_COLUMN_STRIDE: tl.constexpr,
    RESIDUAL_ROW_STRIDE: tl.constexpr,
    RESIDUAL_COLUMN_STRIDE: tl.constexpr,
    POINT_CAPACITY: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    SKETCH_WIDTH: tl.constexpr,
    TILE_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    point = tl.program_id(0)
    tile = tl.program_id(1)
    coordinates = tile * BLOCK + tl.arange(0, BLOCK)
    live = (
        (point < tl.minimum(tl.load(logical_point_count), POINT_CAPACITY))
        & (coordinates < OUTPUT_WIDTH)
    )
    locations = point * OUTPUT_WIDTH + coordinates
    teacher = (
        tl.load(teacher_state_to_clean + point).to(tl.float32)
        * tl.load(noisy_state + locations, mask=live, other=0.0).to(tl.float32)
        + tl.load(teacher_prediction_to_clean + point).to(tl.float32)
        * tl.load(teacher_prediction + locations, mask=live, other=0.0).to(
            tl.float32
        )
    )
    raw_student = tl.load(
        student_prediction + locations,
        mask=live,
        other=0.0,
    ).to(tl.float32)
    student = (
        tl.load(student_clean_mean + locations, mask=live, other=0.0).to(
            tl.float32
        )
        + tl.load(
            skip + point * SKIP_ROW_STRIDE + coordinates * SKIP_COLUMN_STRIDE,
            mask=live,
            other=0.0,
        ).to(tl.float32)
        * tl.load(
            centered_state
            + point * CENTERED_ROW_STRIDE
            + coordinates * CENTERED_COLUMN_STRIDE,
            mask=live,
            other=0.0,
        ).to(tl.float32)
        + tl.load(
            residual_scale
            + point * RESIDUAL_ROW_STRIDE
            + coordinates * RESIDUAL_COLUMN_STRIDE,
            mask=live,
            other=0.0,
        ).to(tl.float32)
        * raw_student
    )
    tl.store(published_student_prediction + locations, raw_student, mask=live)

    whitening = tl.load(metric_sqrt + coordinates, mask=live, other=0.0).to(
        tl.float32
    )
    teacher = whitening * teacher
    student = whitening * student
    difference = student - teacher
    signs = tl.load(sketch_signs + coordinates, mask=live, other=0.0).to(tl.float32)
    buckets = tl.load(sketch_buckets + coordinates, mask=live, other=0).to(tl.int64)
    partial_base = (point * TILE_COUNT + tile) * SKETCH_WIDTH
    tl.atomic_add(
        partial_sketches + partial_base + buckets,
        signs * teacher,
        mask=live,
    )
    student_partial_base = (
        (POINT_CAPACITY * TILE_COUNT + point * TILE_COUNT + tile) * SKETCH_WIDTH
    )
    tl.atomic_add(
        partial_sketches + student_partial_base + buckets,
        signs * student,
        mask=live,
    )
    moment_base = (point * TILE_COUNT + tile) * 5
    tl.store(partial_moments + moment_base, tl.sum(difference * difference, axis=0))
    tl.store(partial_moments + moment_base + 1, tl.sum(teacher * teacher, axis=0))
    tl.store(partial_moments + moment_base + 2, tl.sum(student * student, axis=0))
    tl.store(partial_moments + moment_base + 3, tl.sum(teacher * student, axis=0))
    tl.store(partial_moments + moment_base + 4, tl.max(tl.abs(difference), axis=0))


@triton.jit
def _publish_prediction_kernel(
    prediction,
    published_prediction,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offsets < ELEMENTS
    values = tl.load(prediction + offsets, mask=live, other=0.0)
    tl.store(published_prediction + offsets, values, mask=live)


@triton.jit
def _canonical_pair_reduce_kernel(
    partial_sketches,
    partial_moments,
    sketches,
    moments,
    POINT_CAPACITY: tl.constexpr,
    SKETCH_WIDTH: tl.constexpr,
    TILE_COUNT: tl.constexpr,
    REDUCE_BLOCK: tl.constexpr,
):
    point = tl.program_id(0)
    channel = tl.program_id(1)
    chunk = tl.program_id(2)
    tiles = chunk * REDUCE_BLOCK + tl.arange(0, REDUCE_BLOCK)
    live = tiles < TILE_COUNT
    is_sketch = channel < 2 * SKETCH_WIDTH
    sketch_model = channel // SKETCH_WIDTH
    sketch_coordinate = channel - sketch_model * SKETCH_WIDTH
    sketch_locations = (
        (sketch_model * POINT_CAPACITY + point) * TILE_COUNT * SKETCH_WIDTH
        + tiles * SKETCH_WIDTH
        + sketch_coordinate
    )
    sketch_values = tl.load(
        partial_sketches + sketch_locations,
        mask=is_sketch & live,
        other=0.0,
    ).to(tl.float32)
    tl.atomic_add(
        sketches + (sketch_model * POINT_CAPACITY + point) * SKETCH_WIDTH + sketch_coordinate,
        tl.sum(sketch_values, axis=0),
        mask=is_sketch,
    )

    moment = channel - 2 * SKETCH_WIDTH
    moment_locations = (point * TILE_COUNT + tiles) * 5 + moment
    moment_values = tl.load(
        partial_moments + moment_locations,
        mask=(~is_sketch) & live,
        other=0.0,
    ).to(tl.float32)
    is_maximum = (~is_sketch) & (moment == 4)
    tl.atomic_add(
        moments + point * 5 + moment,
        tl.sum(moment_values, axis=0),
        mask=(~is_sketch) & (~is_maximum),
    )
    tl.atomic_max(
        moments + point * 5 + moment,
        tl.max(moment_values, axis=0),
        mask=is_maximum,
    )


def h3_canonical_pair_measurement_out(
    teacher_base: torch.Tensor,
    teacher_scale: torch.Tensor,
    teacher_prediction: torch.Tensor,
    student_base: torch.Tensor,
    student_scale: torch.Tensor,
    student_prediction: torch.Tensor,
    metric_sqrt: torch.Tensor,
    sketch_buckets: torch.Tensor,
    sketch_signs: torch.Tensor,
    logical_point_count: torch.Tensor,
    partial_sketches: torch.Tensor,
    partial_moments: torch.Tensor,
    sketches: torch.Tensor,
    moments: torch.Tensor,
) -> H3CanonicalPairMeasurement:
    """Publish a paired canonical behavior tape into caller-owned buffers.

    Every model operand is a contiguous ``[point_capacity, output_width]``
    tensor.  ``teacher_base + teacher_scale * teacher_prediction`` and its
    student counterpart are the sole parameterization boundary.  Consequently
    scheduler velocity, epsilon, EDM residual, and future task conventions all
    use the same kernel after their constructors author these affine operands.

    Moment columns are squared pair error, teacher energy, student energy,
    teacher/student inner product, and maximum absolute pair error.
    """

    point_capacity = teacher_prediction.shape[0]
    output_width = teacher_prediction.shape[1]
    sketch_width = sketches.shape[2]
    block = 1024
    tile_count = triton.cdiv(output_width, block)
    partial_sketches.zero_()
    sketches.zero_()
    moments.zero_()
    _canonical_pair_tile_kernel[(point_capacity, tile_count)](
        teacher_base,
        teacher_scale,
        teacher_prediction,
        student_base,
        student_scale,
        student_prediction,
        metric_sqrt,
        sketch_buckets,
        sketch_signs,
        logical_point_count,
        partial_sketches,
        partial_moments,
        POINT_CAPACITY=point_capacity,
        OUTPUT_WIDTH=output_width,
        SKETCH_WIDTH=sketch_width,
        TILE_COUNT=tile_count,
        BLOCK=block,
    )
    reduce_block = 256
    _canonical_pair_reduce_kernel[
        (
            point_capacity,
            2 * sketch_width + 5,
            triton.cdiv(tile_count, reduce_block),
        )
    ](
        partial_sketches,
        partial_moments,
        sketches,
        moments,
        POINT_CAPACITY=point_capacity,
        SKETCH_WIDTH=sketch_width,
        TILE_COUNT=tile_count,
        REDUCE_BLOCK=reduce_block,
    )
    return H3CanonicalPairMeasurement(sketches[0], sketches[1], moments)


def h3_final_projection_pair_measurement_out(
    noisy_state: torch.Tensor,
    teacher_prediction: torch.Tensor,
    student_prediction: torch.Tensor,
    centered_state: torch.Tensor,
    skip: torch.Tensor,
    residual_scale: torch.Tensor,
    teacher_state_to_clean: torch.Tensor,
    teacher_prediction_to_clean: torch.Tensor,
    student_clean_mean: torch.Tensor,
    metric_sqrt: torch.Tensor,
    sketch_buckets: torch.Tensor,
    sketch_signs: torch.Tensor,
    published_student_prediction: torch.Tensor,
    logical_point_count: torch.Tensor,
    partial_sketches: torch.Tensor,
    partial_moments: torch.Tensor,
    sketches: torch.Tensor,
    moments: torch.Tensor,
) -> H3CanonicalPairMeasurement:
    """Publish the raw student output and its canonical pair tape in one read.

    The task constructor supplies the two teacher coefficients.  The EDM-style
    boundary constructor supplies ``centered_state``, ``skip``, and
    ``residual_scale``.  This terminal kernel is therefore convention-free: it
    merely evaluates both declared clean-state formulas while the native
    projection result is read for publication into stable caller storage.
    """

    point_capacity = student_prediction.shape[0]
    output_width = student_prediction.shape[1]
    sketch_width = sketches.shape[2]
    block = 1024
    tile_count = triton.cdiv(output_width, block)
    partial_sketches.zero_()
    sketches.zero_()
    moments.zero_()
    _final_projection_pair_tile_kernel[(point_capacity, tile_count)](
        noisy_state,
        teacher_prediction,
        student_prediction,
        centered_state,
        skip,
        residual_scale,
        teacher_state_to_clean,
        teacher_prediction_to_clean,
        student_clean_mean,
        metric_sqrt,
        sketch_buckets,
        sketch_signs,
        published_student_prediction,
        logical_point_count,
        partial_sketches,
        partial_moments,
        CENTERED_ROW_STRIDE=centered_state.stride(0),
        CENTERED_COLUMN_STRIDE=centered_state.stride(1),
        SKIP_ROW_STRIDE=skip.stride(0),
        SKIP_COLUMN_STRIDE=skip.stride(1),
        RESIDUAL_ROW_STRIDE=residual_scale.stride(0),
        RESIDUAL_COLUMN_STRIDE=residual_scale.stride(1),
        POINT_CAPACITY=point_capacity,
        OUTPUT_WIDTH=output_width,
        SKETCH_WIDTH=sketch_width,
        TILE_COUNT=tile_count,
        BLOCK=block,
    )
    reduce_block = 256
    _canonical_pair_reduce_kernel[
        (
            point_capacity,
            2 * sketch_width + 5,
            triton.cdiv(tile_count, reduce_block),
        )
    ](
        partial_sketches,
        partial_moments,
        sketches,
        moments,
        POINT_CAPACITY=point_capacity,
        SKETCH_WIDTH=sketch_width,
        TILE_COUNT=tile_count,
        REDUCE_BLOCK=reduce_block,
    )
    return H3CanonicalPairMeasurement(sketches[0], sketches[1], moments)


def h3_publish_prediction_out(
    prediction: torch.Tensor,
    published_prediction: torch.Tensor,
) -> torch.Tensor:
    """Publish one native linear result into graph-stable caller storage."""

    elements = prediction.numel()
    block = 256
    _publish_prediction_kernel[(triton.cdiv(elements, block),)](
        prediction,
        published_prediction,
        ELEMENTS=elements,
        BLOCK=block,
    )
    return published_prediction


def h3_row_squared_norm_out(
    values: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Reduce the final axis of a compact tape into caller-owned FP32 rows."""

    width = values.shape[-1]
    rows = values.numel() // width
    _row_squared_norm_kernel[(rows,)](
        values,
        output,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
    )
    return output


__all__ = [
    "H3CanonicalPairMeasurement",
    "h3_canonical_pair_measurement_out",
    "h3_final_projection_pair_measurement_out",
    "h3_publish_prediction_out",
    "h3_row_squared_norm_out",
]
