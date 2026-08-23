"""Shared direct raster-to-sparse-Haar CuTe functional.

The source caller supplies DLPack device-surface addresses and a flat
scale/document work relation.  This module alone owns raster Haar arithmetic
and publishes only counted sparse coefficient bricks.  ZTC closure and
rejection sampling are separate imported functionals.
"""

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


_THREADS = 256
_FINE_CELLS_PER_CTA = 128
_FINE_SUPPORT_LIMIT = 64
_SEARCH_STEPS = 48



@cute.jit
def _cta_sum(value: Float32, shared: cute.Tensor, thread: Int32):
    shared[thread] = value
    cute.arch.sync_threads()
    stride = Int32(_THREADS // 2)
    while stride > 0:
        if thread < stride:
            shared[thread] = Float32(shared[thread]) + Float32(
                shared[thread + stride]
            )
        cute.arch.sync_threads()
        stride = stride >> Int32(1)
    return Float32(shared[0])


@cute.jit
def _raster_component_sum(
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
    """Cooperatively form one approximation or detail scalar."""

    support = span * span
    pixel = Int64(thread)
    partial = Float32(0.0)
    half = span >> Int64(1)
    top = coefficient_row * span
    left = coefficient_column * span
    while pixel < support:
        local_row = pixel // span
        local_column = pixel - local_row * span
        image_row = top + local_row
        image_column = left + local_column
        inside = image_row < height and image_column < width
        source = (image_row * width + image_column) * channels + channel
        sample = Float32(0.0)
        if inside:
            pointer = cute.make_ptr(
                Uint8,
                Int64(raster_pointers[document]) + source,
                cute.AddressSpace.gmem,
                assumed_align=1,
            )
            sample = Float32(cute.make_tensor(pointer, cute.make_layout(1))[0]) * input_scale
        if orientation == 0:
            partial = partial + sample
        elif orientation == 1:
            partial = partial + (
                -sample if local_column >= half else sample
            )
        elif orientation == 2:
            partial = partial + (-sample if local_row >= half else sample)
        else:
            diagonal = (local_row >= half) != (local_column >= half)
            partial = partial + (-sample if diagonal else sample)
        pixel = pixel + Int64(_THREADS)
    return _cta_sum(partial, shared, thread) / Float32(span)


@cute.jit
def _raster_component_serial_sum(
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
):
    """Form one small-support coefficient in one scalar lane."""

    support = span * span
    pixel = Int64(0)
    partial = Float32(0.0)
    half = span >> Int64(1)
    top = coefficient_row * span
    left = coefficient_column * span
    while pixel < support:
        local_row = pixel // span
        local_column = pixel - local_row * span
        image_row = top + local_row
        image_column = left + local_column
        sample = Float32(0.0)
        if image_row < height and image_column < width:
            source = (image_row * width + image_column) * channels + channel
            pointer = cute.make_ptr(
                Uint8,
                Int64(raster_pointers[document]) + source,
                cute.AddressSpace.gmem,
                assumed_align=1,
            )
            sample = Float32(cute.make_tensor(pointer, cute.make_layout(1))[0]) * input_scale
        if orientation == 0:
            partial = partial + sample
        elif orientation == 1:
            partial = partial + (
                -sample if local_column >= half else sample
            )
        elif orientation == 2:
            partial = partial + (-sample if local_row >= half else sample)
        else:
            diagonal = (local_row >= half) != (local_column >= half)
            partial = partial + (-sample if diagonal else sample)
        pixel = pixel + Int64(1)
    return partial / Float32(span)


class RasterDocumentRMS:
    """One cooperative pixel-energy reduction per ragged document."""

    def __init__(self, document_capacity: int, channels: int) -> None:
        self.document_capacity = document_capacity
        self.channels = channels

    @cute.jit
    def __call__(
        self,
        raster_pointers: cute.Tensor,
        image_sizes: cute.Tensor,
        active_document_count: cute.Tensor,
        document_square_sums: cute.Tensor,
        document_rms: cute.Tensor,
        input_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            raster_pointers,
            image_sizes,
            active_document_count,
            document_square_sums,
            document_rms,
            input_scale,
        ).launch(
            grid=[self.document_capacity, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        raster_pointers: cute.Tensor,
        image_sizes: cute.Tensor,
        active_document_count: cute.Tensor,
        document_square_sums: cute.Tensor,
        document_rms: cute.Tensor,
        input_scale: Float32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        document, _, _ = cute.arch.block_idx()
        thread = Int32(thread)
        document = Int64(document)
        active = Int64(active_document_count[0])
        smem = cutlass.utils.SmemAllocator()
        reduction = smem.allocate_tensor(
            Float32,
            cute.make_layout((_THREADS,)),
            byte_alignment=16,
        )
        partial = Float32(0.0)
        scalar_count = Int64(0)
        if document < active:
            scalar_count = (
                Int64(image_sizes[document, 0])
                * Int64(image_sizes[document, 1])
                * Int64(self.channels)
            )
            index = Int64(thread)
            base = Int64(raster_pointers[document])
            while index < scalar_count:
                pointer = cute.make_ptr(
                    Uint8,
                    base + index,
                    cute.AddressSpace.gmem,
                    assumed_align=1,
                )
                value = Float32(cute.make_tensor(pointer, cute.make_layout(1))[0]) * input_scale
                partial = partial + value * value
                index = index + Int64(_THREADS)
        square_sum = _cta_sum(partial, reduction, thread)
        if thread == 0 and document < active:
            document_square_sums[document] = square_sum
            denominator = cutlass.max(scalar_count, Int64(1))
            document_rms[document] = cute.math.sqrt(
                square_sum / Float32(denominator), approx=False
            )


class RasterHaarPass:
    """Analyze all scale/document cells in one scale-parallel launch."""

    def __init__(
        self,
        work_capacity: int,
        document_capacity: int,
        row_capacity: int,
        cells_per_brick: int,
        channels: int,
        row_width: int,
        write_values: bool,
        cell_major: bool,
    ) -> None:
        self.work_capacity = work_capacity
        self.document_capacity = document_capacity
        self.row_capacity = row_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels
        self.row_width = row_width
        self.write_values = write_values
        self.cell_major = cell_major

    @cute.jit
    def __call__(
        self,
        raster_pointers: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        analysis_relative_epsilon: cute.Tensor,
        document_rms: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_ids: cute.Tensor,
        work_local_units: cute.Tensor,
        output_scale_ids: cute.Tensor,
        output_document_ids: cute.Tensor,
        output_ordinals: cute.Tensor,
        output_values: cute.Tensor,
        output_count: cute.Tensor,
        required_work_capacity: cute.Tensor,
        status: cute.Tensor,
        input_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            raster_pointers,
            image_sizes,
            levels,
            analysis_relative_epsilon,
            document_rms,
            active_document_count,
            active_scale_count,
            work_group_ids,
            work_local_units,
            output_scale_ids,
            output_document_ids,
            output_ordinals,
            output_values,
            output_count,
            required_work_capacity,
            status,
            input_scale,
        ).launch(
            grid=[self.work_capacity, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        raster_pointers: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        analysis_relative_epsilon: cute.Tensor,
        document_rms: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_ids: cute.Tensor,
        work_local_units: cute.Tensor,
        output_scale_ids: cute.Tensor,
        output_document_ids: cute.Tensor,
        output_ordinals: cute.Tensor,
        output_values: cute.Tensor,
        output_count: cute.Tensor,
        required_work_capacity: cute.Tensor,
        status: cute.Tensor,
        input_scale: Float32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        work, _, _ = cute.arch.block_idx()
        thread = Int32(thread)
        work = Int64(work)
        group = Int64(work_group_ids[work])
        local_unit = Int64(work_local_units[work])
        documents = Int64(self.document_capacity)
        scale = group // documents
        document = group - scale * documents
        live = (
            document < Int64(active_document_count[0])
            and scale < Int64(active_scale_count[0])
            and scale <= Int64(levels[document])
        )
        level = Int64(0)
        height = Int64(1)
        width = Int64(1)
        if live:
            level = Int64(levels[document])
            height = Int64(image_sizes[document, 0])
            width = Int64(image_sizes[document, 1])
        exponent = level if scale <= 1 else level - scale + Int64(1)
        span = Int64(1) << cutlass.max(exponent, Int64(0))
        plane_height = (height + span - Int64(1)) // span
        plane_width = (width + span - Int64(1)) // span
        plane_cells = plane_height * plane_width
        fine = span * span <= Int64(_FINE_SUPPORT_LIMIT)
        work_units = (
            plane_cells + Int64(self.cells_per_brick - 1)
        ) // Int64(self.cells_per_brick)
        if fine:
            work_units = (
                plane_cells + Int64(_FINE_CELLS_PER_CTA - 1)
            ) // Int64(_FINE_CELLS_PER_CTA)
        live = live and local_unit < work_units
        smem = cutlass.utils.SmemAllocator()
        reduction = smem.allocate_tensor(
            Float32,
            cute.make_layout((_THREADS,)),
            byte_alignment=16,
        )
        component_count = self.channels if scale == 0 else 3 * self.channels
        threshold = Float32(0.0)
        if live:
            threshold = (
                Float32(document_rms[document])
                * Float32(analysis_relative_epsilon[document])
            )
        if fine:
            local_cell = (
                local_unit * Int64(_FINE_CELLS_PER_CTA) + Int64(thread)
            )
            cell_live = (
                live
                and thread < _FINE_CELLS_PER_CTA
                and local_cell < plane_cells
            )
            coefficient_row = Int64(0)
            coefficient_column = Int64(0)
            if cell_live:
                coefficient_row, coefficient_column = (
                    inverse_compact_rectangular_morton(
                        local_cell, plane_height, plane_width
                    )
                )
            ordinal = local_cell // Int64(self.cells_per_brick)
            destination_row = Int64(-1)
            if self.write_values and cell_live:
                destination_row = _find_candidate_row(
                    scale,
                    document,
                    ordinal,
                    output_scale_ids,
                    output_document_ids,
                    output_ordinals,
                    output_count,
                    self.row_capacity,
                )
            retained = False
            component = Int64(0)
            while component < component_count:
                orientation = Int64(0)
                channel = component
                if scale != 0:
                    orientation = (
                        component // Int64(self.channels) + Int64(1)
                    )
                    channel = component - (
                        orientation - Int64(1)
                    ) * Int64(self.channels)
                value = Float32(0.0)
                if cell_live:
                    value = _raster_component_serial_sum(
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
                    )
                    magnitude = -value if value < 0.0 else value
                    retained = retained or magnitude > threshold
                if self.write_values and destination_row >= 0:
                    cell = local_cell - ordinal * Int64(self.cells_per_brick)
                    column = cell * Int64(self.channels) + channel
                    if scale != 0:
                        column = (
                            cell * Int64(3 * self.channels)
                            + (orientation - Int64(1))
                            * Int64(self.channels)
                            + channel
                        )
                    if not self.cell_major:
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
                    output_values[destination_row, column] = value
                component = component + Int64(1)
            reduction[thread] = Float32(1.0 if retained else 0.0)
            cute.arch.sync_threads()
            brick_leader = (
                cell_live
                and thread % Int32(self.cells_per_brick) == 0
            )
            if brick_leader and not self.write_values:
                brick_retained = scale == 0
                sibling = Int32(0)
                while sibling < self.cells_per_brick:
                    sibling_live = (
                        local_cell + Int64(sibling) < plane_cells
                    )
                    if sibling_live:
                        brick_retained = (
                            brick_retained
                            or Float32(reduction[thread + sibling]) > 0.0
                        )
                    sibling = sibling + Int32(1)
                if brick_retained:
                    destination = cute.arch.atomic_add(
                        utils.elem_pointer(required_work_capacity, 0),
                        Int64(1),
                    )
                    if destination < self.row_capacity:
                        output_scale_ids[destination] = scale
                        output_document_ids[destination] = document
                        output_ordinals[destination] = ordinal
                    else:
                        cute.arch.atomic_add(
                            utils.elem_pointer(status, 0), Int32(1)
                        )
        else:
            ordinal = local_unit
            brick_first_cell = ordinal * Int64(self.cells_per_brick)
            brick_live = live and brick_first_cell < plane_cells
            destination_row = Int64(-1)
            if self.write_values and thread == 0 and brick_live:
                destination_row = _find_candidate_row(
                    scale,
                    document,
                    ordinal,
                    output_scale_ids,
                    output_document_ids,
                    output_ordinals,
                    output_count,
                    self.row_capacity,
                )
            brick_retained = scale == 0
            cell = Int64(0)
            while cell < self.cells_per_brick:
                local_cell = brick_first_cell + cell
                cell_live = brick_live and local_cell < plane_cells
                coefficient_row = Int64(0)
                coefficient_column = Int64(0)
                if cell_live:
                    coefficient_row, coefficient_column = (
                        inverse_compact_rectangular_morton(
                            local_cell, plane_height, plane_width
                        )
                    )
                component = Int64(0)
                while component < component_count:
                    orientation = Int64(0)
                    channel = component
                    if scale != 0:
                        orientation = (
                            component // Int64(self.channels) + Int64(1)
                        )
                        channel = component - (
                            orientation - Int64(1)
                        ) * Int64(self.channels)
                    value = Float32(0.0)
                    if cell_live:
                        value = _raster_component_sum(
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
                        magnitude = -value if value < 0.0 else value
                        brick_retained = (
                            brick_retained or magnitude > threshold
                        )
                        if self.write_values and destination_row >= 0:
                            column = cell * Int64(self.channels) + channel
                            if scale != 0:
                                column = (
                                    cell * Int64(3 * self.channels)
                                    + (orientation - Int64(1))
                                    * Int64(self.channels)
                                    + channel
                                )
                            if not self.cell_major:
                                column = (
                                    channel * Int64(self.cells_per_brick)
                                    + cell
                                    if scale == 0
                                    else (
                                        (orientation - Int64(1))
                                        * Int64(self.channels)
                                        + channel
                                    )
                                    * Int64(self.cells_per_brick)
                                    + cell
                                )
                            output_values[destination_row, column] = value
                    component = component + Int64(1)
                cell = cell + Int64(1)
            if thread == 0 and brick_live and not self.write_values:
                if brick_retained:
                    destination = cute.arch.atomic_add(
                        utils.elem_pointer(required_work_capacity, 0),
                        Int64(1),
                    )
                    if destination < self.row_capacity:
                        output_scale_ids[destination] = scale
                        output_document_ids[destination] = document
                        output_ordinals[destination] = ordinal
                    else:
                        cute.arch.atomic_add(
                            utils.elem_pointer(status, 0), Int32(1)
                        )


@cute.jit
def _find_candidate_row(
    scale: Int64,
    document: Int64,
    ordinal: Int64,
    scale_ids: cute.Tensor,
    document_ids: cute.Tensor,
    ordinals: cute.Tensor,
    logical_count: cute.Tensor,
    capacity: int,
):
    active = cutlass.min(Int64(logical_count[0]), Int64(capacity))
    lower = Int64(0)
    upper = active
    for _ in cutlass.range(_SEARCH_STEPS, unroll=1):
        middle = (lower + upper) >> Int64(1)
        probe = middle < upper
        bounded = cutlass.max(Int64(0), cutlass.min(middle, active - 1))
        found_scale = Int64(0)
        found_document = Int64(0)
        found_ordinal = Int64(0)
        if probe and active > 0:
            found_scale = Int64(scale_ids[bounded])
            found_document = Int64(document_ids[bounded])
            found_ordinal = Int64(ordinals[bounded])
        precedes = found_scale < scale or (
            found_scale == scale
            and (
                found_document < document
                or (
                    found_document == document and found_ordinal < ordinal
                )
            )
        )
        if probe and precedes:
            lower = middle + 1
        elif probe:
            upper = middle
    result = Int64(-1)
    if lower < active:
        matched = (
            Int64(scale_ids[lower]) == scale
            and Int64(document_ids[lower]) == document
            and Int64(ordinals[lower]) == ordinal
        )
        result = lower if matched else Int64(-1)
    return result

class FinalizeIngressCount:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity

    @cute.jit
    def __call__(
        self,
        required: cute.Tensor,
        logical: cute.Tensor,
        status: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(required, logical, status).launch(
            grid=[1, 1, 1], block=[1, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        required: cute.Tensor,
        logical: cute.Tensor,
        status: cute.Tensor,
    ):
        count = Int64(required[0])
        logical[0] = cutlass.min(count, Int64(self.capacity))
        if count > self.capacity:
            status[0] = Int32(1)

@jit_cache
def _compile_raster_document_rms(
    document_capacity: int,
    channels: int,
):
    pointers = fake_tensor(Int64, (document_capacity,))
    sizes = fake_tensor(Int64, (document_capacity, 2))
    scalar = fake_tensor(Int64, (1,))
    documents_f32 = fake_tensor(Float32, (document_capacity,))
    return cute.compile(
        RasterDocumentRMS(document_capacity, channels),
        pointers,
        sizes,
        scalar,
        documents_f32,
        documents_f32,
        Float32(1.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@jit_cache
def _compile_raster_haar_pass(
    output_dtype,
    document_capacity: int,
    work_capacity: int,
    row_capacity: int,
    cells_per_brick: int,
    channels: int,
    row_width: int,
    write_values: bool,
    cell_major: bool,
):
    pointers = fake_tensor(Int64, (document_capacity,))
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    documents_f32 = fake_tensor(Float32, (document_capacity,))
    work_i64 = fake_tensor(Int64, (work_capacity,))
    scalar = fake_tensor(Int64, (1,))
    rows_i64 = fake_tensor(Int64, (row_capacity,))
    rows = fake_tensor(output_dtype, (row_capacity, row_width))
    scalar_i64 = fake_tensor(Int64, (1,))
    scalar_i32 = fake_tensor(Int32, (1,))
    return cute.compile(
        RasterHaarPass(
            work_capacity,
            document_capacity,
            row_capacity,
            cells_per_brick,
            channels,
            row_width,
            write_values,
            cell_major,
        ),
        pointers,
        sizes,
        levels,
        documents_f32,
        documents_f32,
        scalar,
        scalar,
        work_i64,
        work_i64,
        rows_i64,
        rows_i64,
        rows_i64,
        rows,
        scalar_i64,
        scalar_i64,
        scalar_i32,
        Float32(1.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )

@jit_cache
def _compile_finalize_ingress_count(capacity: int):
    i64 = fake_tensor(Int64, (1,))
    i32 = fake_tensor(Int32, (1,))
    return cute.compile(
        FinalizeIngressCount(capacity),
        i64,
        i64,
        i32,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _cute_dtype(dtype: torch.dtype):
    if dtype == torch.uint8:
        return Uint8
    return torch2cute_dtype_map[dtype]


@cute_op(
    "attn_demo::raster_document_rms_out",
    mutates_args=("document_square_sums", "document_rms"),
    device_types="cuda",
)
def raster_document_rms_out(
    raster_pointers: Tensor,
    image_sizes: Tensor,
    active_document_count: Tensor,
    document_square_sums: Tensor,
    document_rms: Tensor,
    input_scale: float,
    channels: int,
) -> None:
    compiled = _compile_raster_document_rms(
        image_sizes.shape[0],
        channels,
    )
    compiled(
        raster_pointers,
        image_sizes,
        active_document_count.reshape(1),
        document_square_sums,
        document_rms,
        input_scale,
    )


@cute_op(
    "attn_demo::raster_haar_significant_keys_out",
    mutates_args=(
        "output_scale_ids",
        "output_document_ids",
        "output_ordinals",
        "output_count",
        "required_work_capacity",
        "status",
    ),
    device_types="cuda",
)
def raster_haar_significant_keys_out(
    raster_pointers: Tensor,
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
    required_work_capacity: Tensor,
    status: Tensor,
    input_scale: float,
    cells_per_brick: int,
    channels: int,
    cell_major: bool,
) -> None:
    row_width = output_values.shape[1]
    compiled = _compile_raster_haar_pass(
        _cute_dtype(output_values.dtype),
        image_sizes.shape[0],
        work_group_ids.shape[0],
        output_values.shape[0],
        cells_per_brick,
        channels,
        row_width,
        False,
        cell_major,
    )
    required_work_capacity.zero_()
    output_count.zero_()
    compiled(
        raster_pointers,
        image_sizes,
        levels,
        analysis_relative_epsilon,
        document_rms,
        active_document_count.reshape(1),
        active_scale_count.reshape(1),
        work_group_ids,
        work_local_units,
        output_scale_ids,
        output_document_ids,
        output_ordinals,
        output_values,
        output_count.reshape(1),
        required_work_capacity.reshape(1),
        status.reshape(1),
        input_scale,
    )
    _compile_finalize_ingress_count(output_values.shape[0])(
        required_work_capacity.reshape(1),
        output_count.reshape(1),
        status.reshape(1),
    )


@cute_op(
    "attn_demo::raster_haar_retained_values_out",
    mutates_args=("output_values",),
    device_types="cuda",
)
def raster_haar_retained_values_out(
    raster_pointers: Tensor,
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
    required_work_capacity: Tensor,
    status: Tensor,
    input_scale: float,
    cells_per_brick: int,
    channels: int,
    cell_major: bool,
) -> None:
    compiled = _compile_raster_haar_pass(
        _cute_dtype(output_values.dtype),
        image_sizes.shape[0],
        work_group_ids.shape[0],
        output_values.shape[0],
        cells_per_brick,
        channels,
        output_values.shape[1],
        True,
        cell_major,
    )
    compiled(
        raster_pointers,
        image_sizes,
        levels,
        analysis_relative_epsilon,
        document_rms,
        active_document_count.reshape(1),
        active_scale_count.reshape(1),
        work_group_ids,
        work_local_units,
        output_scale_ids,
        output_document_ids,
        output_ordinals,
        output_values,
        output_count.reshape(1),
        required_work_capacity.reshape(1),
        status.reshape(1),
        input_scale,
    )


__all__ = [
    "raster_document_rms_out",
    "raster_haar_retained_values_out",
    "raster_haar_significant_keys_out",
]
