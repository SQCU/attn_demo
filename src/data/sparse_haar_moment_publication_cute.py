"""Shared counted Haar publication from source-authored child moments."""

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

from .sparse_haar_moment_relation import (
    HaarCoefficientMomentRelation,
    haar_coefficient_from_child_moments,
)


_THREADS = 256


class PublishChildMomentHaarBricks:
    def __init__(
        self,
        work_capacity: int,
        document_capacity: int,
        row_capacity: int,
        cells_per_brick: int,
        channels: int,
        cell_major: bool,
    ) -> None:
        self.work_capacity = work_capacity
        self.document_capacity = document_capacity
        self.row_capacity = row_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels
        self.cell_major = cell_major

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
        child_sums: cute.Tensor,
        normalization_spans: cute.Tensor,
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
            child_sums,
            normalization_spans,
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
        child_sums: cute.Tensor,
        normalization_spans: cute.Tensor,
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
        component_live = brick_live and thread < component_count
        value = Float32(0.0)
        if component_live:
            if scale == 0:
                cell = thread // Int32(self.channels)
                channel = thread - cell * Int32(self.channels)
                if not self.cell_major:
                    channel = thread // Int32(self.cells_per_brick)
                    cell = thread - channel * Int32(self.cells_per_brick)
                value = haar_coefficient_from_child_moments(
                    child_sums,
                    normalization_spans,
                    work,
                    cell,
                    scale,
                    Int32(0),
                    channel,
                )
            else:
                component_span = Int32(3 * self.channels)
                cell = thread // component_span
                residual = thread - cell * component_span
                orientation = residual // Int32(self.channels)
                channel = residual - orientation * Int32(self.channels)
                if not self.cell_major:
                    orientation_span = Int32(
                        self.channels * self.cells_per_brick
                    )
                    orientation = thread // orientation_span
                    residual = thread - orientation * orientation_span
                    channel = residual // Int32(self.cells_per_brick)
                    cell = residual - channel * Int32(self.cells_per_brick)
                value = haar_coefficient_from_child_moments(
                    child_sums,
                    normalization_spans,
                    work,
                    cell,
                    scale,
                    orientation,
                    channel,
                )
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
            Int64, cute.make_layout((2,)), byte_alignment=16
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
        retained = brick_live and (scale == 0 or Float32(support[0]) > 0.0)
        if thread == 0:
            approximation_target = Int64(-1)
            if brick_live and scale == 1:
                approximation_target = cute.arch.atomic_add(
                    utils.elem_pointer(required_capacity, 0), Int64(1)
                )
                if approximation_target < self.row_capacity:
                    output_scale_ids[approximation_target] = Int64(0)
                    output_document_ids[approximation_target] = document
                    output_ordinals[approximation_target] = ordinal
                else:
                    cute.arch.atomic_add(
                        utils.elem_pointer(status, 0), Int32(1)
                    )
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
                    cute.arch.atomic_add(utils.elem_pointer(status, 0), Int32(1))
            destination[0] = approximation_target
            destination[1] = target
        cute.arch.sync_threads()
        approximation_target = Int64(destination[0])
        target = Int64(destination[1])
        approximation_component_count = Int32(
            self.channels * self.cells_per_brick
        )
        output_component_count = Int32(
            3 * self.channels * self.cells_per_brick
        )
        if (
            brick_live
            and scale == 1
            and thread < output_component_count
            and approximation_target < self.row_capacity
        ):
            approximation = Float32(0.0)
            if thread < approximation_component_count:
                cell = thread // Int32(self.channels)
                channel = thread - cell * Int32(self.channels)
                if not self.cell_major:
                    channel = thread // Int32(self.cells_per_brick)
                    cell = thread - channel * Int32(self.cells_per_brick)
                approximation = haar_coefficient_from_child_moments(
                    child_sums,
                    normalization_spans,
                    work,
                    cell,
                    Int64(0),
                    Int32(0),
                    channel,
                )
            output_values[approximation_target, thread] = approximation
        if retained and target < self.row_capacity and thread < output_component_count:
            output_values[target, thread] = (
                value if component_live else Float32(0.0)
            )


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


class GatherChildMomentHaarBricks:
    def __init__(
        self,
        row_capacity: int,
        work_capacity: int,
        document_capacity: int,
        cells_per_brick: int,
        channels: int,
        cell_major: bool,
    ) -> None:
        self.row_capacity = row_capacity
        self.work_capacity = work_capacity
        self.document_capacity = document_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels
        self.cell_major = cell_major

    @cute.jit
    def __call__(
        self,
        scale_ids: cute.Tensor,
        document_ids: cute.Tensor,
        ordinals: cute.Tensor,
        logical_count: cute.Tensor,
        group_offsets: cute.Tensor,
        child_sums: cute.Tensor,
        normalization_spans: cute.Tensor,
        output_values: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            scale_ids,
            document_ids,
            ordinals,
            logical_count,
            group_offsets,
            child_sums,
            normalization_spans,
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
        child_sums: cute.Tensor,
        normalization_spans: cute.Tensor,
        output_values: cute.Tensor,
    ):
        thread, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        thread = Int32(thread)
        row = Int64(row)
        live = row < cutlass.min(Int64(logical_count[0]), Int64(self.row_capacity))
        scale = Int64(0)
        document = Int64(0)
        ordinal = Int64(0)
        if live:
            scale = Int64(scale_ids[row])
            document = Int64(document_ids[row])
            ordinal = Int64(ordinals[row])
        group = scale * Int64(self.document_capacity) + document
        if live and scale == 0:
            root_empty = Int64(group_offsets[group + Int64(1)]) == Int64(
                group_offsets[group]
            )
            if root_empty:
                group = Int64(self.document_capacity) + document
        work = Int64(0)
        if live:
            work = Int64(group_offsets[group]) + ordinal
        component_count = (
            Int32(self.channels * self.cells_per_brick)
            if scale == 0
            else Int32(3 * self.channels * self.cells_per_brick)
        )
        component_live = live and work < Int64(self.work_capacity) and thread < component_count
        if component_live:
            value = Float32(0.0)
            if scale == 0:
                cell = thread // Int32(self.channels)
                channel = thread - cell * Int32(self.channels)
                if not self.cell_major:
                    channel = thread // Int32(self.cells_per_brick)
                    cell = thread - channel * Int32(self.cells_per_brick)
                value = haar_coefficient_from_child_moments(
                    child_sums,
                    normalization_spans,
                    work,
                    cell,
                    scale,
                    Int32(0),
                    channel,
                )
            else:
                component_span = Int32(3 * self.channels)
                cell = thread // component_span
                residual = thread - cell * component_span
                orientation = residual // Int32(self.channels)
                channel = residual - orientation * Int32(self.channels)
                if not self.cell_major:
                    orientation_span = Int32(
                        self.channels * self.cells_per_brick
                    )
                    orientation = thread // orientation_span
                    residual = thread - orientation * orientation_span
                    channel = residual // Int32(self.cells_per_brick)
                    cell = residual - channel * Int32(self.cells_per_brick)
                value = haar_coefficient_from_child_moments(
                    child_sums,
                    normalization_spans,
                    work,
                    cell,
                    scale,
                    orientation,
                    channel,
                )
            output_values[row, thread] = value


@jit_cache
def _compile_child_moment_publish(
    output_dtype,
    work_capacity: int,
    document_capacity: int,
    row_capacity: int,
    cells_per_brick: int,
    channels: int,
    cell_major: bool,
):
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    documents_f32 = fake_tensor(Float32, (document_capacity,))
    scalar_i64 = fake_tensor(Int64, (1,))
    relation = fake_tensor(Int64, (work_capacity,))
    child_sums = fake_tensor(
        Float32, (work_capacity, cells_per_brick, 4, channels)
    )
    normalization_spans = fake_tensor(
        Float32, (work_capacity, cells_per_brick)
    )
    rows_i64 = fake_tensor(Int64, (row_capacity,))
    values = fake_tensor(output_dtype, (row_capacity, 3 * channels * cells_per_brick))
    scalar_i32 = fake_tensor(Int32, (1,))
    return cute.compile(
        PublishChildMomentHaarBricks(
            work_capacity,
            document_capacity,
            row_capacity,
            cells_per_brick,
            channels,
            cell_major,
        ),
        sizes,
        levels,
        documents_f32,
        documents_f32,
        scalar_i64,
        scalar_i64,
        relation,
        relation,
        child_sums,
        normalization_spans,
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
def _compile_finalize(row_capacity: int):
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
def _compile_child_moment_gather(
    output_dtype,
    row_capacity: int,
    work_capacity: int,
    document_capacity: int,
    group_count: int,
    cells_per_brick: int,
    channels: int,
    cell_major: bool,
):
    rows_i64 = fake_tensor(Int64, (row_capacity,))
    scalar_i64 = fake_tensor(Int64, (1,))
    offsets = fake_tensor(Int64, (group_count + 1,))
    child_sums = fake_tensor(
        Float32, (work_capacity, cells_per_brick, 4, channels)
    )
    normalization_spans = fake_tensor(
        Float32, (work_capacity, cells_per_brick)
    )
    values = fake_tensor(output_dtype, (row_capacity, 3 * channels * cells_per_brick))
    return cute.compile(
        GatherChildMomentHaarBricks(
            row_capacity,
            work_capacity,
            document_capacity,
            cells_per_brick,
            channels,
            cell_major,
        ),
        rows_i64,
        rows_i64,
        rows_i64,
        scalar_i64,
        offsets,
        child_sums,
        normalization_spans,
        values,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cute_op(
    "attn_demo::publish_child_moment_haar_bricks_out",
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
def _publish_moment_haar_bricks_out(
    image_sizes: Tensor,
    levels: Tensor,
    analysis_relative_epsilon: Tensor,
    document_rms: Tensor,
    active_document_count: Tensor,
    active_scale_count: Tensor,
    work_group_ids: Tensor,
    work_local_units: Tensor,
    child_sums: Tensor,
    normalization_spans: Tensor,
    output_scale_ids: Tensor,
    output_document_ids: Tensor,
    output_ordinals: Tensor,
    output_values: Tensor,
    output_count: Tensor,
    required_capacity: Tensor,
    status: Tensor,
    cells_per_brick: int,
    channels: int,
    cell_major: bool,
) -> None:
    required_capacity.zero_()
    output_count.zero_()
    _compile_child_moment_publish(
        torch2cute_dtype_map[output_values.dtype],
        work_group_ids.shape[0],
        image_sizes.shape[0],
        output_values.shape[0],
        cells_per_brick,
        channels,
        cell_major,
    )(
        image_sizes,
        levels,
        analysis_relative_epsilon,
        document_rms,
        active_document_count.reshape(1),
        active_scale_count.reshape(1),
        work_group_ids,
        work_local_units,
        child_sums,
        normalization_spans,
        output_scale_ids,
        output_document_ids,
        output_ordinals,
        output_values,
        output_count.reshape(1),
        required_capacity.reshape(1),
        status.reshape(1),
    )
    _compile_finalize(output_values.shape[0])(
        required_capacity.reshape(1),
        output_count.reshape(1),
        status.reshape(1),
    )


def publish_moment_haar_bricks_out(
    coefficient_relation: HaarCoefficientMomentRelation,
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
    scalar_order: str,
) -> None:
    _publish_moment_haar_bricks_out(
        image_sizes,
        levels,
        analysis_relative_epsilon,
        document_rms,
        active_document_count,
        active_scale_count,
        work_group_ids,
        work_local_units,
        coefficient_relation.child_sums,
        coefficient_relation.normalization_spans,
        output_scale_ids,
        output_document_ids,
        output_ordinals,
        output_values,
        output_count,
        required_capacity,
        status,
        coefficient_relation.cells_per_brick,
        coefficient_relation.channels,
        scalar_order == "cell_major_component_minor",
    )


@cute_op(
    "attn_demo::gather_child_moment_haar_bricks_out",
    mutates_args=("output_values",),
    device_types="cuda",
)
def _gather_moment_haar_bricks_out(
    scale_ids: Tensor,
    document_ids: Tensor,
    ordinals: Tensor,
    logical_count: Tensor,
    group_offsets: Tensor,
    child_sums: Tensor,
    normalization_spans: Tensor,
    output_values: Tensor,
    document_capacity: int,
    cells_per_brick: int,
    channels: int,
    cell_major: bool,
) -> None:
    output_values.zero_()
    _compile_child_moment_gather(
        torch2cute_dtype_map[output_values.dtype],
        output_values.shape[0],
        child_sums.shape[0],
        document_capacity,
        group_offsets.shape[0] - 1,
        cells_per_brick,
        channels,
        cell_major,
    )(
        scale_ids,
        document_ids,
        ordinals,
        logical_count.reshape(1),
        group_offsets,
        child_sums,
        normalization_spans,
        output_values,
    )


def gather_moment_haar_bricks_out(
    coefficient_relation: HaarCoefficientMomentRelation,
    *,
    scale_ids: Tensor,
    document_ids: Tensor,
    ordinals: Tensor,
    logical_count: Tensor,
    group_offsets: Tensor,
    output_values: Tensor,
    document_capacity: int,
    scalar_order: str,
) -> None:
    """Gather through the same lazy relation without materializing coefficients."""

    _gather_moment_haar_bricks_out(
        scale_ids,
        document_ids,
        ordinals,
        logical_count,
        group_offsets,
        coefficient_relation.child_sums,
        coefficient_relation.normalization_spans,
        output_values,
        document_capacity,
        coefficient_relation.cells_per_brick,
        coefficient_relation.channels,
        scalar_order == "cell_major_component_minor",
    )


__all__ = [
    "gather_moment_haar_bricks_out",
    "publish_moment_haar_bricks_out",
]
