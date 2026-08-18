"""Shared Haar functional from four child moments to sparse brick rows.

Sources may differ in how they obtain spatial moments.  They do not differ in
the Haar map or in coefficient-row publication.  This module applies the one
shared four-moment transform, then publishes epsilon-supported Morton bricks to
the caller-owned counted relation.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from torch import Tensor

from quack import utils
from quack.cache import jit_cache
from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.cute_dsl_utils import torch2cute_dtype_map
from quack.dsl import cute_op

from .raster_child_moments_cute import RasterChildMomentWorkspace
from .sparse_haar_functional import haar_coefficients_from_child_moments


_THREADS = 256


class PublishMomentHaarBricks:
    """Compact supported Haar bricks without recomputing source moments."""

    def __init__(
        self,
        work_capacity: int,
        document_capacity: int,
        row_capacity: int,
        cells_per_brick: int,
        channels: int,
        row_width: int,
    ) -> None:
        self.work_capacity = work_capacity
        self.document_capacity = document_capacity
        self.row_capacity = row_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels
        self.row_width = row_width

    @cute.jit
    def __call__(
        self,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        analysis_relative_epsilon: cute.Tensor,
        document_rms: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_ids: cute.Tensor,
        work_local_units: cute.Tensor,
        approximation: cute.Tensor,
        details: cute.Tensor,
        output_scale_ids: cute.Tensor,
        output_document_ids: cute.Tensor,
        output_ordinals: cute.Tensor,
        output_values: cute.Tensor,
        output_count: cute.Tensor,
        required_capacity: cute.Tensor,
        status: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            image_sizes,
            levels,
            analysis_relative_epsilon,
            document_rms,
            active_document_count,
            active_scale_count,
            work_group_ids,
            work_local_units,
            approximation,
            details,
            output_scale_ids,
            output_document_ids,
            output_ordinals,
            output_values,
            output_count,
            required_capacity,
            status,
        ).launch(
            grid=[self.work_capacity, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        analysis_relative_epsilon: cute.Tensor,
        document_rms: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_ids: cute.Tensor,
        work_local_units: cute.Tensor,
        approximation: cute.Tensor,
        details: cute.Tensor,
        output_scale_ids: cute.Tensor,
        output_document_ids: cute.Tensor,
        output_ordinals: cute.Tensor,
        output_values: cute.Tensor,
        output_count: cute.Tensor,
        required_capacity: cute.Tensor,
        status: cute.Tensor,
    ):
        thread, _, _ = cute.arch.thread_idx()
        work, _, _ = cute.arch.block_idx()
        thread = Int32(thread)
        work = Int64(work)
        group = Int64(work_group_ids[work])
        scale = group // Int64(self.document_capacity)
        document = group - scale * Int64(self.document_capacity)
        document_live = (
            document < Int64(active_document_count[0])
            and scale < Int64(active_scale_count[0])
            and scale <= Int64(levels[document])
        )
        level = Int64(0)
        height = Int64(1)
        width = Int64(1)
        if document_live:
            level = Int64(levels[document])
            height = Int64(image_sizes[document, 0])
            width = Int64(image_sizes[document, 1])
        exponent = level if scale <= 1 else level - scale + Int64(1)
        span = Int64(1) << cutlass.max(exponent, Int64(0))
        plane_height = (height + span - Int64(1)) // span
        plane_width = (width + span - Int64(1)) // span
        plane_cells = plane_height * plane_width
        ordinal = Int64(work_local_units[work])
        brick_first_cell = ordinal * Int64(self.cells_per_brick)
        brick_live = document_live and brick_first_cell < plane_cells
        component_count = (
            Int32(self.channels * self.cells_per_brick)
            if scale == 0
            else Int32(3 * self.channels * self.cells_per_brick)
        )
        value = Float32(0.0)
        component_live = brick_live and thread < component_count
        if component_live:
            if scale == 0:
                channel = thread // Int32(self.cells_per_brick)
                cell = thread - channel * Int32(self.cells_per_brick)
                value = Float32(approximation[work, cell, channel])
            else:
                orientation_span = Int32(
                    self.channels * self.cells_per_brick
                )
                orientation = thread // orientation_span
                residual = thread - orientation * orientation_span
                channel = residual // Int32(self.cells_per_brick)
                cell = residual - channel * Int32(self.cells_per_brick)
                value = Float32(details[work, cell, orientation, channel])
        threshold = Float32(0.0)
        if document_live:
            threshold = (
                Float32(document_rms[document])
                * Float32(analysis_relative_epsilon[document])
            )
        magnitude = -value if value < 0.0 else value
        smem = cutlass.utils.SmemAllocator()
        support = smem.allocate_tensor(
            Float32, cute.make_layout((_THREADS,)), byte_alignment=16
        )
        destination = smem.allocate_tensor(
            Int64, cute.make_layout((1,)), byte_alignment=16
        )
        support[thread] = Float32(
            1.0 if component_live and magnitude > threshold else 0.0
        )
        cute.arch.sync_threads()
        stride = Int32(_THREADS // 2)
        while stride > 0:
            if thread < stride:
                support[thread] = Float32(support[thread]) + Float32(
                    support[thread + stride]
                )
            cute.arch.sync_threads()
            stride = stride >> Int32(1)
        retained = brick_live and (
            scale == 0 or Float32(support[0]) > 0.0
        )
        if thread == 0:
            target = Int64(-1)
            if retained:
                target = cute.arch.atomic_add(
                    utils.elem_pointer(required_capacity, 0), Int64(1)
                )
                if target < self.row_capacity:
                    output_scale_ids[target] = scale
                    output_document_ids[target] = document
                    output_ordinals[target] = ordinal
                else:
                    cute.arch.atomic_add(
                        utils.elem_pointer(status, 0), Int32(1)
                    )
            destination[0] = target
        cute.arch.sync_threads()
        target = Int64(destination[0])
        if component_live and retained and target < self.row_capacity:
            output_values[target, thread] = value


class FinalizeMomentHaarCount:
    def __init__(self, row_capacity: int) -> None:
        self.row_capacity = row_capacity

    @cute.jit
    def __call__(
        self,
        required_capacity: cute.Tensor,
        logical_count: cute.Tensor,
        status: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(required_capacity, logical_count, status).launch(
            grid=[1, 1, 1], block=[1, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        required_capacity: cute.Tensor,
        logical_count: cute.Tensor,
        status: cute.Tensor,
    ):
        required = Int64(required_capacity[0])
        logical_count[0] = cutlass.min(required, Int64(self.row_capacity))
        if required > self.row_capacity:
            status[0] = Int32(1)


class GatherMomentHaarBricks:
    """Join a counted ZTC address relation to retained moment-Haar values."""

    def __init__(
        self,
        row_capacity: int,
        work_capacity: int,
        document_capacity: int,
        cells_per_brick: int,
        channels: int,
        row_width: int,
    ) -> None:
        self.row_capacity = row_capacity
        self.work_capacity = work_capacity
        self.document_capacity = document_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels
        self.row_width = row_width

    @cute.jit
    def __call__(
        self,
        scale_ids: cute.Tensor,
        document_ids: cute.Tensor,
        ordinals: cute.Tensor,
        logical_count: cute.Tensor,
        group_offsets: cute.Tensor,
        approximation: cute.Tensor,
        details: cute.Tensor,
        output_values: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            scale_ids,
            document_ids,
            ordinals,
            logical_count,
            group_offsets,
            approximation,
            details,
            output_values,
        ).launch(
            grid=[self.row_capacity, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        scale_ids: cute.Tensor,
        document_ids: cute.Tensor,
        ordinals: cute.Tensor,
        logical_count: cute.Tensor,
        group_offsets: cute.Tensor,
        approximation: cute.Tensor,
        details: cute.Tensor,
        output_values: cute.Tensor,
    ):
        thread, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        thread = Int32(thread)
        row = Int64(row)
        live = row < cutlass.min(
            Int64(logical_count[0]), Int64(self.row_capacity)
        )
        scale = Int64(0)
        document = Int64(0)
        ordinal = Int64(0)
        if live:
            scale = Int64(scale_ids[row])
            document = Int64(document_ids[row])
            ordinal = Int64(ordinals[row])
        group = scale * Int64(self.document_capacity) + document
        work = Int64(0)
        if live:
            work = Int64(group_offsets[group]) + ordinal
        component_count = (
            Int32(self.channels * self.cells_per_brick)
            if scale == 0
            else Int32(3 * self.channels * self.cells_per_brick)
        )
        component_live = (
            live
            and work < Int64(self.work_capacity)
            and thread < component_count
        )
        value = Float32(0.0)
        if component_live:
            if scale == 0:
                channel = thread // Int32(self.cells_per_brick)
                cell = thread - channel * Int32(self.cells_per_brick)
                value = Float32(approximation[work, cell, channel])
            else:
                orientation_span = Int32(
                    self.channels * self.cells_per_brick
                )
                orientation = thread // orientation_span
                residual = thread - orientation * orientation_span
                channel = residual // Int32(self.cells_per_brick)
                cell = residual - channel * Int32(self.cells_per_brick)
                value = Float32(details[work, cell, orientation, channel])
            output_values[row, thread] = value


@jit_cache
def _compile_publish_moment_haar_bricks(
    output_dtype,
    *,
    work_capacity: int,
    document_capacity: int,
    row_capacity: int,
    cells_per_brick: int,
    channels: int,
    row_width: int,
):
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    documents_f32 = fake_tensor(Float32, (document_capacity,))
    scalar_i64 = fake_tensor(Int64, (1,))
    relation = fake_tensor(Int64, (work_capacity,))
    approximation = fake_tensor(
        output_dtype, (work_capacity, cells_per_brick, channels)
    )
    details = fake_tensor(
        output_dtype, (work_capacity, cells_per_brick, 3, channels)
    )
    rows_i64 = fake_tensor(Int64, (row_capacity,))
    values = fake_tensor(output_dtype, (row_capacity, row_width))
    scalar_i32 = fake_tensor(Int32, (1,))
    return cute.compile(
        PublishMomentHaarBricks(
            work_capacity,
            document_capacity,
            row_capacity,
            cells_per_brick,
            channels,
            row_width,
        ),
        sizes,
        levels,
        documents_f32,
        documents_f32,
        scalar_i64,
        scalar_i64,
        relation,
        relation,
        approximation,
        details,
        rows_i64,
        rows_i64,
        rows_i64,
        values,
        scalar_i64,
        scalar_i64,
        scalar_i32,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@jit_cache
def _compile_finalize_moment_haar_count(row_capacity: int):
    scalar_i64 = fake_tensor(Int64, (1,))
    scalar_i32 = fake_tensor(Int32, (1,))
    return cute.compile(
        FinalizeMomentHaarCount(row_capacity),
        scalar_i64,
        scalar_i64,
        scalar_i32,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@jit_cache
def _compile_gather_moment_haar_bricks(
    output_dtype,
    *,
    row_capacity: int,
    work_capacity: int,
    document_capacity: int,
    group_count: int,
    cells_per_brick: int,
    channels: int,
    row_width: int,
):
    rows_i64 = fake_tensor(Int64, (row_capacity,))
    scalar_i64 = fake_tensor(Int64, (1,))
    group_offsets = fake_tensor(Int64, (group_count + 1,))
    approximation = fake_tensor(
        output_dtype, (work_capacity, cells_per_brick, channels)
    )
    details = fake_tensor(
        output_dtype, (work_capacity, cells_per_brick, 3, channels)
    )
    values = fake_tensor(output_dtype, (row_capacity, row_width))
    return cute.compile(
        GatherMomentHaarBricks(
            row_capacity,
            work_capacity,
            document_capacity,
            cells_per_brick,
            channels,
            row_width,
        ),
        rows_i64,
        rows_i64,
        rows_i64,
        scalar_i64,
        group_offsets,
        approximation,
        details,
        values,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cute_op(
    "attn_demo::publish_moment_haar_bricks_out",
    mutates_args=(
        "output_scale_ids",
        "output_document_ids",
        "output_ordinals",
        "output_values",
        "output_count",
        "required_capacity",
        "status",
    ),
    device_types="cuda",
)
def publish_moment_haar_bricks_out(
    image_sizes: Tensor,
    levels: Tensor,
    analysis_relative_epsilon: Tensor,
    document_rms: Tensor,
    active_document_count: Tensor,
    active_scale_count: Tensor,
    work_group_ids: Tensor,
    work_local_units: Tensor,
    approximation: Tensor,
    details: Tensor,
    output_scale_ids: Tensor,
    output_document_ids: Tensor,
    output_ordinals: Tensor,
    output_values: Tensor,
    output_count: Tensor,
    required_capacity: Tensor,
    status: Tensor,
    cells_per_brick: int,
    channels: int,
) -> None:
    compiled = _compile_publish_moment_haar_bricks(
        torch2cute_dtype_map[output_values.dtype],
        work_capacity=work_group_ids.shape[0],
        document_capacity=image_sizes.shape[0],
        row_capacity=output_values.shape[0],
        cells_per_brick=cells_per_brick,
        channels=channels,
        row_width=output_values.shape[1],
    )
    required_capacity.zero_()
    output_count.zero_()
    compiled(
        image_sizes,
        levels,
        analysis_relative_epsilon,
        document_rms,
        active_document_count.reshape(1),
        active_scale_count.reshape(1),
        work_group_ids,
        work_local_units,
        approximation,
        details,
        output_scale_ids,
        output_document_ids,
        output_ordinals,
        output_values,
        output_count.reshape(1),
        required_capacity.reshape(1),
        status.reshape(1),
    )
    _compile_finalize_moment_haar_count(output_values.shape[0])(
        required_capacity.reshape(1),
        output_count.reshape(1),
        status.reshape(1),
    )


def transform_and_publish_child_moments(
    moments: RasterChildMomentWorkspace,
    *,
    image_sizes: Tensor,
    levels: Tensor,
    analysis_relative_epsilon: Tensor,
    document_rms: Tensor,
    active_document_count: Tensor,
    active_scale_count: Tensor,
    work_group_ids: Tensor,
    work_local_units: Tensor,
    output_scale_ids: Tensor,
    output_document_ids: Tensor,
    output_ordinals: Tensor,
    output_values: Tensor,
    output_count: Tensor,
    required_capacity: Tensor,
    status: Tensor,
) -> None:
    """Apply the shared Haar map, then compact its supported brick rows."""

    cell_count = moments.brick_capacity * moments.cells_per_brick
    haar_coefficients_from_child_moments(
        moments.child_sums.reshape(cell_count, 4, moments.channels),
        moments.normalization_spans.reshape(cell_count),
        moments.approximation.reshape(cell_count, moments.channels),
        moments.details.reshape(cell_count, 3, moments.channels),
    )
    publish_moment_haar_bricks_out(
        image_sizes,
        levels,
        analysis_relative_epsilon,
        document_rms,
        active_document_count,
        active_scale_count,
        work_group_ids,
        work_local_units,
        moments.approximation,
        moments.details,
        output_scale_ids,
        output_document_ids,
        output_ordinals,
        output_values,
        output_count,
        required_capacity,
        status,
        moments.cells_per_brick,
        moments.channels,
    )


@cute_op(
    "attn_demo::gather_moment_haar_bricks_out",
    mutates_args=("output_values",),
    device_types="cuda",
)
def gather_moment_haar_bricks_out(
    scale_ids: Tensor,
    document_ids: Tensor,
    ordinals: Tensor,
    logical_count: Tensor,
    group_offsets: Tensor,
    approximation: Tensor,
    details: Tensor,
    output_values: Tensor,
    document_capacity: int,
    cells_per_brick: int,
    channels: int,
) -> None:
    output_values.zero_()
    compiled = _compile_gather_moment_haar_bricks(
        torch2cute_dtype_map[output_values.dtype],
        row_capacity=output_values.shape[0],
        work_capacity=approximation.shape[0],
        document_capacity=document_capacity,
        group_count=group_offsets.shape[0] - 1,
        cells_per_brick=cells_per_brick,
        channels=channels,
        row_width=output_values.shape[1],
    )
    compiled(
        scale_ids,
        document_ids,
        ordinals,
        logical_count.reshape(1),
        group_offsets,
        approximation,
        details,
        output_values,
    )


__all__ = [
    "gather_moment_haar_bricks_out",
    "publish_moment_haar_bricks_out",
    "transform_and_publish_child_moments",
]
