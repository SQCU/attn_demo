"""CuTe producer from packed Haar storage into sparse candidates.

The kernels in this module stop at the common sparse-Haar candidate boundary.
They do not construct ZTC topology, sample epsilon, or bind model rows.  Those
operations are owned by :mod:`src.data.analytic_sparse_haar_triton` for every
source.

Packed coefficient input uses the same two-pass publication.  Morton input is
read directly.  Row-major input gathers each Morton cell by address arithmetic;
it never builds or sorts a dense permutation.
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
_SEARCH_STEPS = 48


@cute.jit
def _find_group(index: Int64, terminal: Int64, offsets: cute.Tensor):
    """Find the scale/document segment containing one physical work index."""

    lower = Int64(0)
    upper = terminal
    for _ in cutlass.range(_SEARCH_STEPS, unroll=1):
        middle = (lower + upper) >> Int64(1)
        probe = middle < upper
        bounded = cutlass.max(Int64(0), cutlass.min(middle, terminal - 1))
        end = Int64(0)
        if probe and terminal > 0:
            end = Int64(offsets[bounded + 1])
        if probe and end <= index:
            lower = middle + Int64(1)
        elif probe:
            upper = middle
    return lower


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


class PackedHaarDocumentEnergy:
    """Accumulate Parseval energy directly from supplied coefficient bricks."""

    def __init__(
        self,
        row_capacity: int,
        group_capacity: int,
        document_capacity: int,
        cells_per_brick: int,
        channels: int,
        row_width: int,
    ) -> None:
        self.row_capacity = row_capacity
        self.group_capacity = group_capacity
        self.document_capacity = document_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels
        self.row_width = row_width
        self.blocks = (row_capacity + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        input_values: cute.Tensor,
        input_group_offsets: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        active_group_control: cute.Tensor,
        document_square_sums: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            input_values,
            input_group_offsets,
            image_sizes,
            levels,
            active_group_control,
            document_square_sums,
        ).launch(
            grid=[self.blocks, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        input_values: cute.Tensor,
        input_group_offsets: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        active_group_control: cute.Tensor,
        document_square_sums: cute.Tensor,
    ):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        row = Int64(block * _THREADS + thread)
        groups = Int64(active_group_control[0])
        documents = Int64(active_group_control[1])
        terminal = Int64(0)
        if groups > 0:
            terminal = Int64(input_group_offsets[groups])
        if row < terminal:
            group = _find_group(row, groups, input_group_offsets)
            scale = group // documents
            document = group - scale * documents
            local_row = row - Int64(input_group_offsets[group])
            level = Int64(levels[document])
            height = Int64(image_sizes[document, 0])
            width = Int64(image_sizes[document, 1])
            exponent = level if scale <= 1 else level - scale + Int64(1)
            span = Int64(1) << cutlass.max(exponent, Int64(0))
            cells = (
                (height + span - Int64(1)) // span
                * ((width + span - Int64(1)) // span)
            )
            live_cells = cutlass.min(
                cutlass.max(
                    cells - local_row * Int64(self.cells_per_brick),
                    Int64(0),
                ),
                Int64(self.cells_per_brick),
            )
            valid = live_cells * Int64(
                self.channels if scale == 0 else 3 * self.channels
            )
            column = Int64(0)
            energy = Float32(0.0)
            while column < valid:
                value = Float32(
                    input_values[row, column]
                )
                energy = energy + value * value
                column = column + Int64(1)
            cute.arch.atomic_add(
                utils.elem_pointer(document_square_sums, document), energy
            )


class FinalizePackedDocumentRMS:
    def __init__(self, document_capacity: int, channels: int) -> None:
        self.document_capacity = document_capacity
        self.channels = channels
        self.blocks = (document_capacity + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        image_sizes: cute.Tensor,
        active_document_count: cute.Tensor,
        document_square_sums: cute.Tensor,
        document_rms: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            image_sizes,
            active_document_count,
            document_square_sums,
            document_rms,
        ).launch(
            grid=[self.blocks, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        image_sizes: cute.Tensor,
        active_document_count: cute.Tensor,
        document_square_sums: cute.Tensor,
        document_rms: cute.Tensor,
    ):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        document = Int64(block * _THREADS + thread)
        if document < Int64(active_document_count[0]):
            scalars = (
                Int64(image_sizes[document, 0])
                * Int64(image_sizes[document, 1])
                * Int64(self.channels)
            )
            document_rms[document] = cute.math.sqrt(
                Float32(document_square_sums[document])
                / Float32(cutlass.max(scalars, Int64(1))),
                approx=False,
            )


class PackedHaarCandidates:
    """Compact row-major or Morton coefficient bricks into candidate rows."""

    def __init__(
        self,
        row_capacity: int,
        group_capacity: int,
        document_capacity: int,
        output_capacity: int,
        cells_per_brick: int,
        channels: int,
        row_width: int,
        morton_input: bool,
        cell_major: bool,
    ) -> None:
        self.row_capacity = row_capacity
        self.group_capacity = group_capacity
        self.document_capacity = document_capacity
        self.output_capacity = output_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels
        self.row_width = row_width
        self.morton_input = morton_input
        self.cell_major = cell_major
        self.blocks = (row_capacity + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        input_values: cute.Tensor,
        input_group_offsets: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        analysis_relative_epsilon: cute.Tensor,
        document_rms: cute.Tensor,
        active_group_control: cute.Tensor,
        output_scale_ids: cute.Tensor,
        output_document_ids: cute.Tensor,
        output_ordinals: cute.Tensor,
        output_values: cute.Tensor,
        output_count: cute.Tensor,
        required_work_capacity: cute.Tensor,
        status: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            input_values,
            input_group_offsets,
            image_sizes,
            levels,
            analysis_relative_epsilon,
            document_rms,
            active_group_control,
            output_scale_ids,
            output_document_ids,
            output_ordinals,
            output_values,
            output_count,
            required_work_capacity,
            status,
        ).launch(
            grid=[self.blocks, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        input_values: cute.Tensor,
        input_group_offsets: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        analysis_relative_epsilon: cute.Tensor,
        document_rms: cute.Tensor,
        active_group_control: cute.Tensor,
        output_scale_ids: cute.Tensor,
        output_document_ids: cute.Tensor,
        output_ordinals: cute.Tensor,
        output_values: cute.Tensor,
        output_count: cute.Tensor,
        required_work_capacity: cute.Tensor,
        status: cute.Tensor,
    ):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        work = Int64(block * _THREADS + thread)
        groups = Int64(active_group_control[0])
        documents = Int64(active_group_control[1])
        terminal = Int64(0)
        if groups > 0:
            terminal = Int64(input_group_offsets[groups])
        if work < terminal:
            group = _find_group(work, groups, input_group_offsets)
            scale = group // documents
            document = group - scale * documents
            ordinal = work - Int64(input_group_offsets[group])
            level = Int64(levels[document])
            height = Int64(image_sizes[document, 0])
            width = Int64(image_sizes[document, 1])
            exponent = level if scale <= 1 else level - scale + Int64(1)
            span = Int64(1) << cutlass.max(exponent, Int64(0))
            plane_height = (height + span - Int64(1)) // span
            plane_width = (width + span - Int64(1)) // span
            plane_cells = plane_height * plane_width
            threshold = (
                Float32(document_rms[document])
                * Float32(analysis_relative_epsilon[document])
            )
            retained = scale == 0
            column = Int64(0)
            while column < self.row_width:
                components = Int64(
                    self.channels if scale == 0 else 3 * self.channels
                )
                component_cell = column // components
                component = column - component_cell * components
                if not self.cell_major:
                    component_cell = column % Int64(self.cells_per_brick)
                    component = column // Int64(self.cells_per_brick)
                morton_cell = (
                    ordinal * Int64(self.cells_per_brick) + component_cell
                )
                valid_components = Int64(
                    self.channels if scale == 0 else 3 * self.channels
                )
                valid = (
                    component_cell < Int64(self.cells_per_brick)
                    and morton_cell < plane_cells
                    and component < valid_components
                )
                value = Float32(0.0)
                if valid:
                    source_row = work
                    source_cell = component_cell
                    if not self.morton_input:
                        source_y, source_x = inverse_compact_rectangular_morton(
                            morton_cell, plane_height, plane_width
                        )
                        row_major_cell = source_y * plane_width + source_x
                        source_row = (
                            Int64(input_group_offsets[group])
                            + row_major_cell // Int64(self.cells_per_brick)
                        )
                        source_cell = row_major_cell % Int64(
                            self.cells_per_brick
                        )
                    source_column = source_cell * components + component
                    if not self.cell_major:
                        source_column = (
                            component * Int64(self.cells_per_brick)
                            + source_cell
                        )
                    value = Float32(
                        input_values[source_row, source_column]
                    )
                    magnitude = -value if value < 0.0 else value
                    retained = retained or magnitude > threshold
                column = column + Int64(1)
            if retained:
                destination = cute.arch.atomic_add(
                    utils.elem_pointer(required_work_capacity, 0), Int64(1)
                )
                if destination < self.output_capacity:
                    output_scale_ids[destination] = scale
                    output_document_ids[destination] = document
                    output_ordinals[destination] = ordinal
                    column = Int64(0)
                    while column < self.row_width:
                        components = Int64(
                            self.channels
                            if scale == 0
                            else 3 * self.channels
                        )
                        component_cell = column // components
                        component = column - component_cell * components
                        if not self.cell_major:
                            component_cell = column % Int64(
                                self.cells_per_brick
                            )
                            component = column // Int64(self.cells_per_brick)
                        morton_cell = (
                            ordinal * Int64(self.cells_per_brick)
                            + component_cell
                        )
                        valid_components = Int64(
                            self.channels if scale == 0 else 3 * self.channels
                        )
                        valid = (
                            component_cell < Int64(self.cells_per_brick)
                            and morton_cell < plane_cells
                            and component < valid_components
                        )
                        value = Float32(0.0)
                        if valid:
                            source_row = work
                            source_cell = component_cell
                            if not self.morton_input:
                                source_y, source_x = (
                                    inverse_compact_rectangular_morton(
                                        morton_cell,
                                        plane_height,
                                        plane_width,
                                    )
                                )
                                row_major_cell = source_y * plane_width + source_x
                                source_row = (
                                    Int64(input_group_offsets[group])
                                    + row_major_cell
                                    // Int64(self.cells_per_brick)
                                )
                                source_cell = row_major_cell % Int64(
                                    self.cells_per_brick
                                )
                            source_column = source_cell * components + component
                            if not self.cell_major:
                                source_column = (
                                    component * Int64(self.cells_per_brick)
                                    + source_cell
                                )
                            value = Float32(
                                input_values[source_row, source_column]
                            )
                        output_values[destination, column] = value
                        column = column + Int64(1)
                else:
                    cute.arch.atomic_add(utils.elem_pointer(status, 0), Int32(1))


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


@jit_cache
def _compile_packed_haar_document_rms(
    dtype,
    row_capacity: int,
    group_capacity: int,
    document_capacity: int,
    cells_per_brick: int,
    channels: int,
    row_width: int,
):
    values = fake_tensor(dtype, (row_capacity, row_width))
    groups = fake_tensor(Int64, (group_capacity + 1,))
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    control = fake_tensor(Int64, (2,))
    documents_f32 = fake_tensor(Float32, (document_capacity,))
    scalar = fake_tensor(Int64, (1,))
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    energy = cute.compile(
        PackedHaarDocumentEnergy(
            row_capacity,
            group_capacity,
            document_capacity,
            cells_per_brick,
            channels,
            row_width,
        ),
        values,
        groups,
        sizes,
        levels,
        control,
        documents_f32,
        stream,
        options="--enable-tvm-ffi",
    )
    finalize = cute.compile(
        FinalizePackedDocumentRMS(document_capacity, channels),
        sizes,
        scalar,
        documents_f32,
        documents_f32,
        stream,
        options="--enable-tvm-ffi",
    )
    return energy, finalize


@jit_cache
def _compile_packed_haar_candidates(
    dtype,
    row_capacity: int,
    group_capacity: int,
    document_capacity: int,
    output_capacity: int,
    cells_per_brick: int,
    channels: int,
    row_width: int,
    morton_input: bool,
    cell_major: bool,
):
    input_values = fake_tensor(dtype, (row_capacity, row_width))
    output_values = fake_tensor(dtype, (output_capacity, row_width))
    groups = fake_tensor(Int64, (group_capacity + 1,))
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    documents_f32 = fake_tensor(Float32, (document_capacity,))
    control = fake_tensor(Int64, (2,))
    rows_i64 = fake_tensor(Int64, (output_capacity,))
    scalar_i64 = fake_tensor(Int64, (1,))
    scalar_i32 = fake_tensor(Int32, (1,))
    return cute.compile(
        PackedHaarCandidates(
            row_capacity,
            group_capacity,
            document_capacity,
            output_capacity,
            cells_per_brick,
            channels,
            row_width,
            morton_input,
            cell_major,
        ),
        input_values,
        groups,
        sizes,
        levels,
        documents_f32,
        documents_f32,
        control,
        rows_i64,
        rows_i64,
        rows_i64,
        output_values,
        scalar_i64,
        scalar_i64,
        scalar_i32,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _cute_dtype(dtype: torch.dtype):
    if dtype == torch.uint8:
        return Uint8
    return torch2cute_dtype_map[dtype]


@cute_op(
    "attn_demo::packed_haar_document_rms_out",
    mutates_args=("document_square_sums", "document_rms"),
    device_types="cuda",
)
def packed_haar_document_rms_out(
    input_values: Tensor,
    input_group_offsets: Tensor,
    image_sizes: Tensor,
    levels: Tensor,
    active_group_control: Tensor,
    active_document_count: Tensor,
    document_square_sums: Tensor,
    document_rms: Tensor,
    cells_per_brick: int,
    channels: int,
) -> None:
    energy, finalize = _compile_packed_haar_document_rms(
        _cute_dtype(input_values.dtype),
        input_values.shape[0],
        input_group_offsets.shape[0] - 1,
        image_sizes.shape[0],
        cells_per_brick,
        channels,
        input_values.shape[1],
    )
    document_square_sums.zero_()
    energy(
        input_values,
        input_group_offsets,
        image_sizes,
        levels,
        active_group_control,
        document_square_sums,
    )
    finalize(
        image_sizes,
        active_document_count.reshape(1),
        document_square_sums,
        document_rms,
    )


@cute_op(
    "attn_demo::packed_haar_candidates_out",
    mutates_args=(
        "output_scale_ids",
        "output_document_ids",
        "output_ordinals",
        "output_values",
        "output_count",
        "required_work_capacity",
        "status",
    ),
    device_types="cuda",
)
def packed_haar_candidates_out(
    input_values: Tensor,
    input_group_offsets: Tensor,
    image_sizes: Tensor,
    levels: Tensor,
    analysis_relative_epsilon: Tensor,
    document_rms: Tensor,
    active_group_control: Tensor,
    output_scale_ids: Tensor,
    output_document_ids: Tensor,
    output_ordinals: Tensor,
    output_values: Tensor,
    output_count: Tensor,
    required_work_capacity: Tensor,
    status: Tensor,
    cells_per_brick: int,
    channels: int,
    morton_input: bool,
    cell_major: bool,
) -> None:
    compiled = _compile_packed_haar_candidates(
        _cute_dtype(input_values.dtype),
        input_values.shape[0],
        input_group_offsets.shape[0] - 1,
        image_sizes.shape[0],
        output_values.shape[0],
        cells_per_brick,
        channels,
        input_values.shape[1],
        morton_input,
        cell_major,
    )
    required_work_capacity.zero_()
    output_count.zero_()
    compiled(
        input_values,
        input_group_offsets,
        image_sizes,
        levels,
        analysis_relative_epsilon,
        document_rms,
        active_group_control,
        output_scale_ids,
        output_document_ids,
        output_ordinals,
        output_values,
        output_count.reshape(1),
        required_work_capacity.reshape(1),
        status.reshape(1),
    )
    _compile_finalize_ingress_count(output_values.shape[0])(
        required_work_capacity.reshape(1),
        output_count.reshape(1),
        status.reshape(1),
    )


__all__ = [
    "packed_haar_candidates_out",
    "packed_haar_document_rms_out",
]
