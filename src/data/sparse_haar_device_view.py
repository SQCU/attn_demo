"""Batched device views of counted sparse Haar coefficient carriers.

The output is a bounded evaluation raster, not a native image allocation.  A
thread represents one ``(rate, document, channel, y, x, scale)`` contribution;
scale is tensor work rather than host control flow.  Each contribution derives
one compact Morton address and reads at most one retained coefficient brick.
"""

from __future__ import annotations

from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64
import torch
from torch import Tensor

from quack import utils
from quack.cache import jit_cache
from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.cute_dsl_utils import torch2cute_dtype_map
from quack.dsl import cute_op

from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .sparse_morton_cute import compact_rectangular_morton_rank


_THREADS = 256
_SEARCH_STEPS = 48


class SparseHaarDeviceView(NamedTuple):
    """One device-resident rate/document image relation."""

    values: torch.Tensor
    image_sizes: torch.Tensor
    scale_counts: torch.Tensor


@cute.jit
def _find_ordinal_row(
    ordinal: Int64,
    begin: Int64,
    end: Int64,
    ordinals: cute.Tensor,
):
    lower = begin
    upper = end
    for _ in cutlass.range(_SEARCH_STEPS, unroll=1):
        active = lower < upper
        middle = (lower + upper) >> Int64(1)
        probe = Int64(0)
        if active:
            probe = Int64(ordinals[middle])
        if active and probe < ordinal:
            lower = middle + Int64(1)
        elif active:
            upper = middle
    found = Int64(-1)
    if lower < end and Int64(ordinals[lower]) == ordinal:
        found = lower
    return found


class SparseHaarPrefixView:
    def __init__(
        self,
        row_capacity: int,
        rate_capacity: int,
        document_capacity: int,
        scale_capacity: int,
        channels: int,
        cells_per_brick: int,
        maximum_edge: int,
        cell_major: bool,
    ) -> None:
        self.row_capacity = row_capacity
        self.rate_capacity = rate_capacity
        self.document_capacity = document_capacity
        self.scale_capacity = scale_capacity
        self.channels = channels
        self.cells_per_brick = cells_per_brick
        self.maximum_edge = maximum_edge
        self.cell_major = cell_major
        output_count = (
            rate_capacity
            * document_capacity
            * channels
            * maximum_edge
            * maximum_edge
        )
        work_count = output_count * scale_capacity
        self.blocks = (work_count + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        coefficient_values: cute.Tensor,
        valid_counts: cute.Tensor,
        ordinals: cute.Tensor,
        logical_row_count: cute.Tensor,
        scale_document_offsets: cute.Tensor,
        document_scale_counts: cute.Tensor,
        coefficient_layout_geometry: cute.Tensor,
        requested_scale_counts: cute.Tensor,
        output_values: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            coefficient_values,
            valid_counts,
            ordinals,
            logical_row_count,
            scale_document_offsets,
            document_scale_counts,
            coefficient_layout_geometry,
            requested_scale_counts,
            output_values,
        ).launch(
            grid=[self.blocks, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        coefficient_values: cute.Tensor,
        valid_counts: cute.Tensor,
        ordinals: cute.Tensor,
        logical_row_count: cute.Tensor,
        scale_document_offsets: cute.Tensor,
        document_scale_counts: cute.Tensor,
        coefficient_layout_geometry: cute.Tensor,
        requested_scale_counts: cute.Tensor,
        output_values: cute.Tensor,
    ):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        work = Int64(block * _THREADS + thread)
        output_count = Int64(
            self.rate_capacity
            * self.document_capacity
            * self.channels
            * self.maximum_edge
            * self.maximum_edge
        )
        work_count = output_count * Int64(self.scale_capacity)
        if work < work_count:
            output = work // Int64(self.scale_capacity)
            scale = work - output * Int64(self.scale_capacity)
            cursor = output
            x = cursor % Int64(self.maximum_edge)
            cursor = cursor // Int64(self.maximum_edge)
            y = cursor % Int64(self.maximum_edge)
            cursor = cursor // Int64(self.maximum_edge)
            channel = cursor % Int64(self.channels)
            cursor = cursor // Int64(self.channels)
            document = cursor % Int64(self.document_capacity)
            rate = cursor // Int64(self.document_capacity)

            height = Int64(coefficient_layout_geometry[document, 0])
            width = Int64(coefficient_layout_geometry[document, 1])
            levels = Int64(coefficient_layout_geometry[document, 2])
            longest = cutlass.max(height, width)
            display_height = height
            display_width = width
            if longest > Int64(self.maximum_edge):
                display_height = cutlass.max(
                    Int64(1),
                    (
                        height * Int64(self.maximum_edge)
                        + longest // Int64(2)
                    )
                    // longest,
                )
                display_width = cutlass.max(
                    Int64(1),
                    (
                        width * Int64(self.maximum_edge)
                        + longest // Int64(2)
                    )
                    // longest,
                )
            requested = cutlass.min(
                Int64(requested_scale_counts[rate]),
                Int64(document_scale_counts[document]),
            )
            live = (
                y < display_height
                and x < display_width
                and scale < requested
                and scale < Int64(self.scale_capacity)
            )
            if live:
                native_y = cutlass.min(
                    ((y * Int64(2) + Int64(1)) * height)
                    // (display_height * Int64(2)),
                    height - Int64(1),
                )
                native_x = cutlass.min(
                    ((x * Int64(2) + Int64(1)) * width)
                    // (display_width * Int64(2)),
                    width - Int64(1),
                )
                exponent = (
                    levels if scale <= Int64(1)
                    else levels - scale + Int64(1)
                )
                span = Int64(1) << cutlass.max(exponent, Int64(0))
                plane_height = (height + span - Int64(1)) // span
                plane_width = (width + span - Int64(1)) // span
                cell_y = native_y // span
                cell_x = native_x // span
                rank = compact_rectangular_morton_rank(
                    cell_y,
                    cell_x,
                    plane_height,
                    plane_width,
                )
                brick_ordinal = rank // Int64(self.cells_per_brick)
                cell = rank - brick_ordinal * Int64(self.cells_per_brick)
                begin = Int64(
                    scale_document_offsets[scale, document]
                )
                end = cutlass.min(
                    Int64(scale_document_offsets[scale, document + 1]),
                    Int64(logical_row_count[0]),
                )
                row = _find_ordinal_row(
                    brick_ordinal,
                    begin,
                    end,
                    ordinals,
                )
                if row >= 0:
                    contribution = Float32(0.0)
                    if scale == 0:
                        column = cell * Int64(self.channels) + channel
                        if not self.cell_major:
                            column = (
                                channel * Int64(self.cells_per_brick) + cell
                            )
                        if column < Int64(valid_counts[row]):
                            contribution = Float32(
                                coefficient_values[row, column]
                            )
                    else:
                        half = span >> Int64(1)
                        local_y = native_y - cell_y * span
                        local_x = native_x - cell_x * span
                        row_sign = (
                            Float32(-1.0)
                            if local_y >= half
                            else Float32(1.0)
                        )
                        column_sign = (
                            Float32(-1.0)
                            if local_x >= half
                            else Float32(1.0)
                        )
                        base = cell * Int64(3 * self.channels) + channel
                        stride = Int64(self.channels)
                        if not self.cell_major:
                            base = (
                                channel * Int64(self.cells_per_brick) + cell
                            )
                            stride = Int64(
                                self.channels * self.cells_per_brick
                            )
                        valid = Int64(valid_counts[row])
                        horizontal = Float32(0.0)
                        vertical = Float32(0.0)
                        diagonal = Float32(0.0)
                        if base < valid:
                            horizontal = Float32(coefficient_values[row, base])
                        if base + stride < valid:
                            vertical = Float32(
                                coefficient_values[row, base + stride]
                            )
                        if base + stride * Int64(2) < valid:
                            diagonal = Float32(
                                coefficient_values[
                                    row, base + stride * Int64(2)
                                ]
                            )
                        contribution = (
                            horizontal * column_sign
                            + vertical * row_sign
                            + diagonal * row_sign * column_sign
                        )
                    contribution = contribution / Float32(span)
                    cute.arch.atomic_add(
                        utils.elem_pointer(output_values, output),
                        contribution,
                    )


@jit_cache
def _compile_sparse_haar_prefix_view(
    dtype,
    row_capacity: int,
    row_width: int,
    valid_count_dtype,
    rate_capacity: int,
    document_capacity: int,
    scale_capacity: int,
    channels: int,
    cells_per_brick: int,
    maximum_edge: int,
    cell_major: bool,
):
    rows = fake_tensor(dtype, (row_capacity, row_width))
    valid_counts = fake_tensor(valid_count_dtype, (row_capacity,))
    row_i64 = fake_tensor(Int64, (row_capacity,))
    scalar_i64 = fake_tensor(Int64, (1,))
    scale_documents = fake_tensor(
        Int64, (scale_capacity, document_capacity + 1)
    )
    documents = fake_tensor(Int64, (document_capacity,))
    geometry = fake_tensor(Int64, (document_capacity, 5))
    rates = fake_tensor(Int64, (rate_capacity,))
    output = fake_tensor(
        Float32,
        (
            rate_capacity
            * document_capacity
            * channels
            * maximum_edge
            * maximum_edge,
        ),
    )
    return cute.compile(
        SparseHaarPrefixView(
            row_capacity,
            rate_capacity,
            document_capacity,
            scale_capacity,
            channels,
            cells_per_brick,
            maximum_edge,
            cell_major,
        ),
        rows,
        valid_counts,
        row_i64,
        scalar_i64,
        scale_documents,
        documents,
        geometry,
        rates,
        output,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cute_op(
    "attn_demo::sparse_haar_prefix_device_view_out",
    mutates_args=("output_values",),
    device_types="cuda",
)
def sparse_haar_prefix_device_view_out(
    coefficient_values: Tensor,
    valid_counts: Tensor,
    ordinals: Tensor,
    logical_row_count: Tensor,
    scale_document_offsets: Tensor,
    document_scale_counts: Tensor,
    coefficient_layout_geometry: Tensor,
    requested_scale_counts: Tensor,
    output_values: Tensor,
    cells_per_brick: int,
    cell_major: bool,
) -> None:
    output_values.zero_()
    _compile_sparse_haar_prefix_view(
        torch2cute_dtype_map[coefficient_values.dtype],
        coefficient_values.shape[0],
        coefficient_values.shape[1],
        torch2cute_dtype_map[valid_counts.dtype],
        requested_scale_counts.shape[0],
        coefficient_layout_geometry.shape[0],
        scale_document_offsets.shape[0],
        output_values.shape[2],
        cells_per_brick,
        output_values.shape[-1],
        cell_major,
    )(
        coefficient_values,
        valid_counts,
        ordinals,
        logical_row_count.reshape(1),
        scale_document_offsets,
        document_scale_counts,
        coefficient_layout_geometry,
        requested_scale_counts,
        output_values.reshape(-1),
    )


def sparse_haar_prefix_device_view(
    coefficients: PackedSparseHaarCoefficients,
    requested_scale_counts: torch.Tensor,
    *,
    maximum_edge: int,
    scalar_order: str,
) -> SparseHaarDeviceView:
    """Project one counted carrier to all requested device-resident rates."""

    return sparse_haar_prefix_device_view_from_rows(
        values=coefficients.values,
        valid_counts=coefficients.valid_counts,
        ordinals=coefficients.ordinals,
        logical_row_count=coefficients.logical_row_count,
        scale_document_offsets=coefficients.scale_document_offsets,
        document_scale_counts=coefficients.document_scale_counts,
        coefficient_layout_geometry=(
            coefficients.coefficient_layout_geometry
        ),
        requested_scale_counts=requested_scale_counts,
        channels=coefficients.channels,
        cells_per_brick=coefficients.cells_per_brick,
        maximum_edge=maximum_edge,
        scalar_order=scalar_order,
    )


def sparse_haar_prefix_device_view_from_rows(
    *,
    values: torch.Tensor,
    valid_counts: torch.Tensor,
    ordinals: torch.Tensor,
    logical_row_count: torch.Tensor,
    scale_document_offsets: torch.Tensor,
    document_scale_counts: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
    requested_scale_counts: torch.Tensor,
    channels: int,
    cells_per_brick: int,
    maximum_edge: int,
    scalar_order: str,
) -> SparseHaarDeviceView:
    """Project counted sparse rows with geometry supplied by the caller."""

    documents = coefficient_layout_geometry.shape[0]
    rates = requested_scale_counts.shape[0]
    output = torch.empty(
        rates,
        documents,
        channels,
        maximum_edge,
        maximum_edge,
        dtype=torch.float32,
        device=values.device,
    )
    sparse_haar_prefix_device_view_out(
        values,
        valid_counts,
        ordinals,
        logical_row_count,
        scale_document_offsets,
        document_scale_counts,
        coefficient_layout_geometry,
        requested_scale_counts,
        output,
        cells_per_brick,
        scalar_order == "cell_major_component_minor",
    )
    return SparseHaarDeviceView(
        values=output,
        image_sizes=coefficient_layout_geometry[:, :2],
        scale_counts=requested_scale_counts,
    )


__all__ = [
    "SparseHaarDeviceView",
    "sparse_haar_prefix_device_view",
    "sparse_haar_prefix_device_view_from_rows",
    "sparse_haar_prefix_device_view_out",
]
