"""Raster source functional: device surfaces to four child moments.

This module owns raster reads and nothing downstream of them. It does not
form Haar coefficients, threshold support, construct a zero tree, or sample a
route. One work row names one Morton coefficient brick; the kernel publishes
the four quadrant moments consumed by the shared Haar functional.
"""

from __future__ import annotations

from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8
import torch
from torch import Tensor

from quack.cache import jit_cache
from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.dsl import cute_op

from .sparse_morton_cute import inverse_compact_rectangular_morton


_THREADS = 256
_SUBWARP = 16
_SUBWARP_SHUFFLE = (
    (cute.arch.WARP_SIZE - _SUBWARP) << 8 | (cute.arch.WARP_SIZE - 1)
)


class RasterChildMomentWorkspace(NamedTuple):
    """Caller-owned moment carrier bounded by the requested brick relation."""

    brick_capacity: int
    cells_per_brick: int
    channels: int
    child_sums: torch.Tensor
    normalization_spans: torch.Tensor
    document_square_sums: torch.Tensor
    document_rms: torch.Tensor


def allocate_raster_child_moment_workspace(
    reference: torch.Tensor,
    *,
    brick_capacity: int,
    cells_per_brick: int,
    channels: int,
    document_capacity: int,
) -> RasterChildMomentWorkspace:
    device = reference.device
    return RasterChildMomentWorkspace(
        brick_capacity=brick_capacity,
        cells_per_brick=cells_per_brick,
        channels=channels,
        child_sums=torch.empty(
            brick_capacity,
            cells_per_brick,
            4,
            channels,
            dtype=torch.float32,
            device=device,
        ),
        normalization_spans=torch.empty(
            brick_capacity,
            cells_per_brick,
            dtype=torch.float32,
            device=device,
        ),
        document_square_sums=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
        document_rms=torch.empty(
            document_capacity, dtype=torch.float32, device=device
        ),
    )


class RasterDocumentRMS:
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
            Float32, cute.make_layout((_THREADS,)), byte_alignment=16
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
                value = (
                    Float32(cute.make_tensor(pointer, cute.make_layout(1))[0])
                    * input_scale
                )
                partial = partial + value * value
                index = index + Int64(_THREADS)
        reduction[thread] = partial
        cute.arch.sync_threads()
        stride = Int32(_THREADS // 2)
        while stride > 0:
            if thread < stride:
                reduction[thread] = Float32(reduction[thread]) + Float32(
                    reduction[thread + stride]
                )
            cute.arch.sync_threads()
            stride = stride >> Int32(1)
        if thread == 0 and document < active:
            square_sum = Float32(reduction[0])
            document_square_sums[document] = square_sum
            denominator = cutlass.max(scalar_count, Int64(1))
            document_rms[document] = cute.math.sqrt(
                square_sum / Float32(denominator), approx=False
            )


class RasterChildMoments:
    """Read each requested brick and publish its four RGB child moments."""

    def __init__(
        self,
        brick_capacity: int,
        document_capacity: int,
        cells_per_brick: int,
        channels: int,
    ) -> None:
        self.brick_capacity = brick_capacity
        self.document_capacity = document_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels

    @cute.jit
    def __call__(
        self,
        raster_pointers: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_ids: cute.Tensor,
        work_local_units: cute.Tensor,
        child_sums: cute.Tensor,
        normalization_spans: cute.Tensor,
        input_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            raster_pointers,
            image_sizes,
            levels,
            active_document_count,
            active_scale_count,
            work_group_ids,
            work_local_units,
            child_sums,
            normalization_spans,
            input_scale,
        ).launch(
            grid=[self.brick_capacity, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        raster_pointers: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_ids: cute.Tensor,
        work_local_units: cute.Tensor,
        child_sums: cute.Tensor,
        normalization_spans: cute.Tensor,
        input_scale: Float32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        work, _, _ = cute.arch.block_idx()
        thread = Int32(thread)
        work = Int64(work)
        cell = thread // Int32(_SUBWARP)
        lane = thread - cell * Int32(_SUBWARP)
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
        local_cell = (
            Int64(work_local_units[work]) * Int64(self.cells_per_brick)
            + Int64(cell)
        )
        cell_live = document_live and local_cell < plane_cells
        coefficient_row = Int64(0)
        coefficient_column = Int64(0)
        if cell_live:
            coefficient_row, coefficient_column = (
                inverse_compact_rectangular_morton(
                    local_cell, plane_height, plane_width
                )
            )
        half = span >> Int64(1)
        top = coefficient_row * span
        left = coefficient_column * span
        p00 = Float32(0.0)
        p01 = Float32(0.0)
        p02 = Float32(0.0)
        p10 = Float32(0.0)
        p11 = Float32(0.0)
        p12 = Float32(0.0)
        p20 = Float32(0.0)
        p21 = Float32(0.0)
        p22 = Float32(0.0)
        p30 = Float32(0.0)
        p31 = Float32(0.0)
        p32 = Float32(0.0)
        pixel = Int64(lane)
        support = span * span
        while cell_live and pixel < support:
            local_row = pixel // span
            local_column = pixel - local_row * span
            image_row = top + local_row
            image_column = left + local_column
            inside = image_row < height and image_column < width
            red = Float32(0.0)
            green = Float32(0.0)
            blue = Float32(0.0)
            if inside:
                source = (
                    (image_row * width + image_column)
                    * Int64(self.channels)
                )
                base = Int64(raster_pointers[document]) + source
                red_pointer = cute.make_ptr(
                    Uint8, base, cute.AddressSpace.gmem, assumed_align=1
                )
                green_pointer = cute.make_ptr(
                    Uint8, base + 1, cute.AddressSpace.gmem, assumed_align=1
                )
                blue_pointer = cute.make_ptr(
                    Uint8, base + 2, cute.AddressSpace.gmem, assumed_align=1
                )
                red = Float32(cute.make_tensor(red_pointer, cute.make_layout(1))[0]) * input_scale
                green = Float32(cute.make_tensor(green_pointer, cute.make_layout(1))[0]) * input_scale
                blue = Float32(cute.make_tensor(blue_pointer, cute.make_layout(1))[0]) * input_scale
            lower = local_row >= half
            right = local_column >= half
            if not lower and not right:
                p00, p01, p02 = p00 + red, p01 + green, p02 + blue
            elif not lower and right:
                p10, p11, p12 = p10 + red, p11 + green, p12 + blue
            elif lower and not right:
                p20, p21, p22 = p20 + red, p21 + green, p22 + blue
            else:
                p30, p31, p32 = p30 + red, p31 + green, p32 + blue
            pixel = pixel + Int64(_SUBWARP)
        for log_stride in cutlass.range_constexpr(3, -1, -1):
            stride = 1 << log_stride
            q00 = cute.arch.shuffle_sync_down(
                p00, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q01 = cute.arch.shuffle_sync_down(
                p01, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q02 = cute.arch.shuffle_sync_down(
                p02, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q10 = cute.arch.shuffle_sync_down(
                p10, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q11 = cute.arch.shuffle_sync_down(
                p11, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q12 = cute.arch.shuffle_sync_down(
                p12, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q20 = cute.arch.shuffle_sync_down(
                p20, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q21 = cute.arch.shuffle_sync_down(
                p21, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q22 = cute.arch.shuffle_sync_down(
                p22, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q30 = cute.arch.shuffle_sync_down(
                p30, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q31 = cute.arch.shuffle_sync_down(
                p31, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            q32 = cute.arch.shuffle_sync_down(
                p32, offset=stride, mask_and_clamp=_SUBWARP_SHUFFLE
            )
            if lane < stride:
                p00, p01, p02 = p00 + q00, p01 + q01, p02 + q02
                p10, p11, p12 = p10 + q10, p11 + q11, p12 + q12
                p20, p21, p22 = p20 + q20, p21 + q21, p22 + q22
                p30, p31, p32 = p30 + q30, p31 + q31, p32 + q32
        if lane == 0:
            normalization_spans[work, cell] = Float32(span if cell_live else Int64(1))
            child_sums[work, cell, 0, 0] = p00 if cell_live else Float32(0.0)
            child_sums[work, cell, 0, 1] = p01 if cell_live else Float32(0.0)
            child_sums[work, cell, 0, 2] = p02 if cell_live else Float32(0.0)
            child_sums[work, cell, 1, 0] = p10 if cell_live else Float32(0.0)
            child_sums[work, cell, 1, 1] = p11 if cell_live else Float32(0.0)
            child_sums[work, cell, 1, 2] = p12 if cell_live else Float32(0.0)
            child_sums[work, cell, 2, 0] = p20 if cell_live else Float32(0.0)
            child_sums[work, cell, 2, 1] = p21 if cell_live else Float32(0.0)
            child_sums[work, cell, 2, 2] = p22 if cell_live else Float32(0.0)
            child_sums[work, cell, 3, 0] = p30 if cell_live else Float32(0.0)
            child_sums[work, cell, 3, 1] = p31 if cell_live else Float32(0.0)
            child_sums[work, cell, 3, 2] = p32 if cell_live else Float32(0.0)


@jit_cache
def _compile_raster_document_rms(document_capacity: int, channels: int):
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
def _compile_raster_child_moments(
    document_capacity: int,
    brick_capacity: int,
    cells_per_brick: int,
    channels: int,
):
    pointers = fake_tensor(Int64, (document_capacity,))
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    scalar = fake_tensor(Int64, (1,))
    relation = fake_tensor(Int64, (brick_capacity,))
    moments = fake_tensor(Float32, (brick_capacity, cells_per_brick, 4, channels))
    spans = fake_tensor(Float32, (brick_capacity, cells_per_brick))
    return cute.compile(
        RasterChildMoments(brick_capacity, document_capacity, cells_per_brick, channels),
        pointers,
        sizes,
        levels,
        scalar,
        scalar,
        relation,
        relation,
        moments,
        spans,
        Float32(1.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cute_op(
    "attn_demo::raster_document_rms_from_surfaces_out",
    mutates_args=("document_square_sums", "document_rms"),
    device_types="cuda",
)
def raster_document_rms_from_surfaces_out(
    raster_pointers: Tensor,
    image_sizes: Tensor,
    active_document_count: Tensor,
    document_square_sums: Tensor,
    document_rms: Tensor,
    input_scale: float,
    channels: int,
) -> None:
    _compile_raster_document_rms(image_sizes.shape[0], channels)(
        raster_pointers,
        image_sizes,
        active_document_count.reshape(1),
        document_square_sums,
        document_rms,
        input_scale,
    )


@cute_op(
    "attn_demo::raster_child_moments_out",
    mutates_args=("child_sums", "normalization_spans"),
    device_types="cuda",
)
def raster_child_moments_out(
    raster_pointers: Tensor,
    image_sizes: Tensor,
    levels: Tensor,
    active_document_count: Tensor,
    active_scale_count: Tensor,
    work_group_ids: Tensor,
    work_local_units: Tensor,
    child_sums: Tensor,
    normalization_spans: Tensor,
    input_scale: float,
    channels: int,
) -> None:
    _compile_raster_child_moments(
        image_sizes.shape[0],
        work_group_ids.shape[0],
        child_sums.shape[1],
        channels,
    )(
        raster_pointers,
        image_sizes,
        levels,
        active_document_count.reshape(1),
        active_scale_count.reshape(1),
        work_group_ids,
        work_local_units,
        child_sums,
        normalization_spans,
        input_scale,
    )


__all__ = [
    "RasterChildMomentWorkspace",
    "allocate_raster_child_moment_workspace",
    "raster_child_moments_out",
    "raster_document_rms_from_surfaces_out",
]
