"""Direct raster evaluation for an already-counted sparse Haar relation."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8
import torch
from torch import Tensor

from quack import utils
from quack.cache import jit_cache
from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.cute_dsl_utils import torch2cute_dtype_map
from quack.dsl import cute_op

from .sparse_morton_cute import inverse_compact_rectangular_morton


THREADS = 256


@cute.jit
def cta_sum(value: Float32, shared: cute.Tensor, thread: Int32):
    shared[thread] = value
    cute.arch.sync_threads()
    stride = Int32(THREADS // 2)
    while stride > 0:
        if thread < stride:
            shared[thread] = Float32(shared[thread]) + Float32(
                shared[thread + stride]
            )
        cute.arch.sync_threads()
        stride = stride >> Int32(1)
    return Float32(shared[0])


@cute.jit
def raster_component_sample(
    raster_pointers: cute.Tensor,
    document: Int64,
    height: Int64,
    width: Int64,
    image_row: Int64,
    image_column: Int64,
    local_row: Int64,
    local_column: Int64,
    span: Int64,
    channel: Int64,
    orientation: Int64,
    channels: Int64,
    input_scale: Float32,
):
    half = span >> Int64(1)
    sample = Float32(0.0)
    if image_row < height and image_column < width:
        source = (image_row * width + image_column) * channels + channel
        pointer = cute.make_ptr(
            Uint8,
            Int64(raster_pointers[document]) + source,
            cute.AddressSpace.gmem,
            assumed_align=1,
        )
        sample = (
            Float32(cute.make_tensor(pointer, cute.make_layout(1))[0])
            * input_scale
        )
    if orientation == 1 and local_column >= half:
        sample = -sample
    elif orientation == 2 and local_row >= half:
        sample = -sample
    elif orientation == 3 and (
        (local_row >= half) != (local_column >= half)
    ):
        sample = -sample
    return sample


@cute.jit
def raster_component_sum(
    raster_pointers: cute.Tensor,
    document: Int64,
    height: Int64,
    width: Int64,
    coefficient_row: Int64,
    coefficient_column: Int64,
    span: Int64,
    channel: Int64,
    orientation: Int64,
    channels: Int64,
    input_scale: Float32,
    shared: cute.Tensor,
    thread: Int32,
):
    """Cooperatively form one coefficient from its exact pixel support."""

    support = span * span
    pixel = Int64(thread)
    partial = Float32(0.0)
    top = coefficient_row * span
    left = coefficient_column * span
    while pixel < support:
        local_row = pixel // span
        local_column = pixel - local_row * span
        image_row = top + local_row
        image_column = left + local_column
        partial = partial + raster_component_sample(
            raster_pointers,
            document,
            height,
            width,
            image_row,
            image_column,
            local_row,
            local_column,
            span,
            channel,
            orientation,
            channels,
            input_scale,
        )
        pixel = pixel + Int64(THREADS)
    return cta_sum(partial, shared, thread) / Float32(span)


@cute.jit
def raster_fine_brick_component_sum(
    raster_pointers: cute.Tensor,
    document: Int64,
    height: Int64,
    width: Int64,
    coefficient_row: Int64,
    coefficient_column: Int64,
    cell_live,
    span: Int64,
    channel: Int64,
    orientation: Int64,
    channels: Int64,
    input_scale: Float32,
    shared: cute.Tensor,
    thread: Int32,
    cell: Int32,
    lane: Int32,
    lanes_per_cell: Int32,
):
    """Reduce every cell in a fine brick concurrently."""

    support = span * span
    pixel = Int64(lane)
    partial = Float32(0.0)
    top = coefficient_row * span
    left = coefficient_column * span
    while pixel < support:
        local_row = pixel // span
        local_column = pixel - local_row * span
        if cell_live:
            partial = partial + raster_component_sample(
                raster_pointers,
                document,
                height,
                width,
                top + local_row,
                left + local_column,
                local_row,
                local_column,
                span,
                channel,
                orientation,
                channels,
                input_scale,
            )
        pixel = pixel + Int64(lanes_per_cell)
    shared[thread] = partial
    cute.arch.sync_threads()
    stride = lanes_per_cell >> Int32(1)
    while stride > 0:
        if lane < stride:
            shared[thread] = Float32(shared[thread]) + Float32(
                shared[thread + stride]
            )
        cute.arch.sync_threads()
        stride = stride >> Int32(1)
    return Float32(shared[cell * lanes_per_cell]) / Float32(span)


class RasterHaarRetainedBricks:
    """Evaluate only addresses already selected by sparse ZTC closure."""

    def __init__(
        self,
        row_capacity: int,
        cells_per_brick: int,
        channels: int,
        row_width: int,
    ) -> None:
        self.row_capacity = row_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels
        self.row_width = row_width

    @cute.jit
    def __call__(
        self,
        raster_pointers: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        scale_ids: cute.Tensor,
        document_ids: cute.Tensor,
        ordinals: cute.Tensor,
        values: cute.Tensor,
        logical_row_count: cute.Tensor,
        input_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            raster_pointers,
            image_sizes,
            levels,
            scale_ids,
            document_ids,
            ordinals,
            values,
            logical_row_count,
            input_scale,
        ).launch(
            grid=[self.row_capacity, 1, 1],
            block=[THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        raster_pointers: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        scale_ids: cute.Tensor,
        document_ids: cute.Tensor,
        ordinals: cute.Tensor,
        values: cute.Tensor,
        logical_row_count: cute.Tensor,
        input_scale: Float32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        thread = Int32(thread)
        row = Int64(row)
        live = row < Int64(logical_row_count[0])
        if live:
            scale = Int64(scale_ids[row])
            document = Int64(document_ids[row])
            ordinal = Int64(ordinals[row])
            level = Int64(levels[document])
            height = Int64(image_sizes[document, 0])
            width = Int64(image_sizes[document, 1])
            exponent = level if scale <= 1 else level - scale + Int64(1)
            span = Int64(1) << cutlass.max(exponent, Int64(0))
            plane_height = (height + span - Int64(1)) // span
            plane_width = (width + span - Int64(1)) // span
            plane_cells = plane_height * plane_width
            brick_first_cell = ordinal * Int64(self.cells_per_brick)
            smem = cutlass.utils.SmemAllocator()
            reduction = smem.allocate_tensor(
                Float32,
                cute.make_layout((THREADS,)),
                byte_alignment=16,
            )
            fine = (
                span * span
                <= Int64(THREADS // self.cells_per_brick)
            )
            if fine:
                lanes_per_cell = Int32(THREADS // self.cells_per_brick)
                cell_index = thread // lanes_per_cell
                lane = thread - cell_index * lanes_per_cell
                morton_cell = brick_first_cell + Int64(cell_index)
                cell_live = morton_cell < plane_cells
                coefficient_row = Int64(0)
                coefficient_column = Int64(0)
                if cell_live:
                    coefficient_row, coefficient_column = (
                        inverse_compact_rectangular_morton(
                            morton_cell, plane_height, plane_width
                        )
                    )
                component_count = Int64(
                    self.channels if scale == 0 else 3 * self.channels
                )
                component = Int64(0)
                while component < component_count:
                    orientation = Int64(0)
                    channel = component
                    if scale != 0:
                        orientation = component // Int64(self.channels) + Int64(1)
                        channel = component % Int64(self.channels)
                    value = raster_fine_brick_component_sum(
                        raster_pointers,
                        document,
                        height,
                        width,
                        coefficient_row,
                        coefficient_column,
                        cell_live,
                        span,
                        channel,
                        orientation,
                        Int64(self.channels),
                        input_scale,
                        reduction,
                        thread,
                        cell_index,
                        lane,
                        lanes_per_cell,
                    )
                    if lane == 0 and cell_live:
                        column = (
                            channel * Int64(self.cells_per_brick)
                            + Int64(cell_index)
                            if scale == 0
                            else (
                                (orientation - Int64(1))
                                * Int64(self.channels)
                                + channel
                            )
                            * Int64(self.cells_per_brick)
                            + Int64(cell_index)
                        )
                        values[row, column] = value
                    component = component + Int64(1)
            else:
                cell = Int64(0)
                while cell < self.cells_per_brick:
                    morton_cell = brick_first_cell + cell
                    cell_live = morton_cell < plane_cells
                    coefficient_row = Int64(0)
                    coefficient_column = Int64(0)
                    if cell_live:
                        coefficient_row, coefficient_column = (
                            inverse_compact_rectangular_morton(
                                morton_cell, plane_height, plane_width
                            )
                        )
                    component_count = Int64(
                        self.channels if scale == 0 else 3 * self.channels
                    )
                    component = Int64(0)
                    while component < component_count:
                        orientation = Int64(0)
                        channel = component
                        if scale != 0:
                            orientation = (
                                component // Int64(self.channels) + Int64(1)
                            )
                            channel = component % Int64(self.channels)
                        value = Float32(0.0)
                        if cell_live:
                            value = raster_component_sum(
                                raster_pointers,
                                document,
                                height,
                                width,
                                coefficient_row,
                                coefficient_column,
                                span,
                                channel,
                                orientation,
                                Int64(self.channels),
                                input_scale,
                                reduction,
                                thread,
                            )
                        if thread == 0 and cell_live:
                            column = (
                                channel * Int64(self.cells_per_brick) + cell
                                if scale == 0
                                else (
                                    (orientation - Int64(1))
                                    * Int64(self.channels)
                                    + channel
                                )
                                * Int64(self.cells_per_brick)
                                + cell
                            )
                            values[row, column] = value
                        component = component + Int64(1)
                    cell = cell + Int64(1)


@jit_cache
def _compile_raster_haar_retained_bricks(
    output_dtype,
    document_capacity: int,
    row_capacity: int,
    cells_per_brick: int,
    channels: int,
    row_width: int,
):
    pointers = fake_tensor(Int64, (document_capacity,))
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    rows_i64 = fake_tensor(Int64, (row_capacity,))
    values = fake_tensor(output_dtype, (row_capacity, row_width))
    scalar = fake_tensor(Int64, (1,))
    return cute.compile(
        RasterHaarRetainedBricks(
            row_capacity, cells_per_brick, channels, row_width
        ),
        pointers,
        sizes,
        levels,
        rows_i64,
        rows_i64,
        rows_i64,
        values,
        scalar,
        Float32(1.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cute_op(
    "attn_demo::raster_haar_retained_bricks_out",
    mutates_args=("values",),
    device_types="cuda",
)
def raster_haar_retained_bricks_out(
    raster_pointers: Tensor,
    image_sizes: Tensor,
    levels: Tensor,
    scale_ids: Tensor,
    document_ids: Tensor,
    ordinals: Tensor,
    values: Tensor,
    logical_row_count: Tensor,
    input_scale: float,
    cells_per_brick: int,
    channels: int,
) -> None:
    compiled = _compile_raster_haar_retained_bricks(
        torch2cute_dtype_map[values.dtype],
        image_sizes.shape[0],
        values.shape[0],
        cells_per_brick,
        channels,
        values.shape[1],
    )
    compiled(
        raster_pointers,
        image_sizes,
        levels,
        scale_ids,
        document_ids,
        ordinals,
        values,
        logical_row_count.reshape(1),
        input_scale,
    )


__all__ = [
    "THREADS",
    "cta_sum",
    "raster_component_sample",
    "raster_component_sum",
    "raster_haar_retained_bricks_out",
]
