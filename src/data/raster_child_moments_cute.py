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
_MOMENTS = 12


class RasterChildMomentWorkspace(NamedTuple):
    """Caller-owned moment carrier bounded by the requested brick relation."""

    brick_capacity: int
    cells_per_brick: int
    channels: int
    child_sums: torch.Tensor
    normalization_spans: torch.Tensor
    pixel_sums: torch.Tensor
    pixel_square_sums: torch.Tensor
    document_square_sums: torch.Tensor
    document_rms: torch.Tensor
    status: torch.Tensor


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
        pixel_sums=torch.empty(
            brick_capacity,
            cells_per_brick,
            channels,
            dtype=torch.float32,
            device=device,
        ),
        pixel_square_sums=torch.empty(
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
        status=torch.zeros((), dtype=torch.int32, device=device),
    )


class RasterDocumentRMSFromMoments:
    def __init__(
        self,
        document_capacity: int,
        cells_per_brick: int,
        channels: int,
    ) -> None:
        self.document_capacity = document_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels

    @cute.jit
    def __call__(
        self,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_offsets: cute.Tensor,
        pixel_square_sums: cute.Tensor,
        document_square_sums: cute.Tensor,
        document_rms: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            image_sizes,
            levels,
            active_document_count,
            active_scale_count,
            work_group_offsets,
            pixel_square_sums,
            document_square_sums,
            document_rms,
        ).launch(
            grid=[self.document_capacity, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_offsets: cute.Tensor,
        pixel_square_sums: cute.Tensor,
        document_square_sums: cute.Tensor,
        document_rms: cute.Tensor,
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
            level = Int64(levels[document])
            terminal_scale = cutlass.min(
                Int64(active_scale_count[0]) - Int64(1), level
            )
            exponent = (
                level
                if terminal_scale <= 1
                else level - terminal_scale + Int64(1)
            )
            span = Int64(1) << cutlass.max(exponent, Int64(0))
            height = Int64(image_sizes[document, 0])
            width = Int64(image_sizes[document, 1])
            plane_height = (height + span - Int64(1)) // span
            plane_width = (width + span - Int64(1)) // span
            plane_cells = plane_height * plane_width
            scalar_count = (
                height
                * width
                * Int64(self.channels)
            )
            cell = Int64(thread)
            group = (
                terminal_scale * Int64(self.document_capacity) + document
            )
            group_begin = Int64(work_group_offsets[group])
            while cell < plane_cells:
                brick = cell // Int64(self.cells_per_brick)
                local = cell - brick * Int64(self.cells_per_brick)
                partial = partial + Float32(
                    pixel_square_sums[group_begin + brick, local]
                )
                cell = cell + Int64(_THREADS)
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


class RasterSubwarpFinestPyramidMoments:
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
        work_group_offsets: cute.Tensor,
        child_sums: cute.Tensor,
        normalization_spans: cute.Tensor,
        pixel_sums: cute.Tensor,
        pixel_square_sums: cute.Tensor,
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
            work_group_offsets,
            child_sums,
            normalization_spans,
            pixel_sums,
            pixel_square_sums,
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
        work_group_offsets: cute.Tensor,
        child_sums: cute.Tensor,
        normalization_spans: cute.Tensor,
        pixel_sums: cute.Tensor,
        pixel_square_sums: cute.Tensor,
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
        terminal_scale = cutlass.min(
            Int64(active_scale_count[0]) - Int64(1), level
        )
        document_live = document_live and scale == terminal_scale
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
        smem = cutlass.utils.SmemAllocator()
        coordinates = smem.allocate_tensor(
            Int64,
            cute.make_layout((self.cells_per_brick * 2,)),
            byte_alignment=16,
        )
        partial = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.cells_per_brick * (_MOMENTS + 1) * _SUBWARP,)),
            byte_alignment=16,
        )
        if lane == 0:
            coordinate_row = Int64(0)
            coordinate_column = Int64(0)
            if cell_live:
                coordinate_row, coordinate_column = (
                    inverse_compact_rectangular_morton(
                        local_cell, plane_height, plane_width
                    )
                )
            coordinates[cell * Int32(2)] = coordinate_row
            coordinates[cell * Int32(2) + Int32(1)] = coordinate_column
        cute.arch.sync_threads()
        coefficient_row = Int64(coordinates[cell * Int32(2)])
        coefficient_column = Int64(
            coordinates[cell * Int32(2) + Int32(1)]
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
        square_sum = Float32(0.0)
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
                square_sum = square_sum + red * red + green * green + blue * blue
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
        component_base = Int32(
            cell * Int32(_MOMENTS + 1) * Int32(_SUBWARP)
        )
        partial[component_base + lane] = p00
        partial[component_base + Int32(_SUBWARP) + lane] = p01
        partial[component_base + Int32(2 * _SUBWARP) + lane] = p02
        partial[component_base + Int32(3 * _SUBWARP) + lane] = p10
        partial[component_base + Int32(4 * _SUBWARP) + lane] = p11
        partial[component_base + Int32(5 * _SUBWARP) + lane] = p12
        partial[component_base + Int32(6 * _SUBWARP) + lane] = p20
        partial[component_base + Int32(7 * _SUBWARP) + lane] = p21
        partial[component_base + Int32(8 * _SUBWARP) + lane] = p22
        partial[component_base + Int32(9 * _SUBWARP) + lane] = p30
        partial[component_base + Int32(10 * _SUBWARP) + lane] = p31
        partial[component_base + Int32(11 * _SUBWARP) + lane] = p32
        partial[component_base + Int32(12 * _SUBWARP) + lane] = square_sum
        cute.arch.sync_threads()
        stride = Int32(_SUBWARP // 2)
        while stride > 0:
            if lane < stride:
                for component in cutlass.range_constexpr(_MOMENTS + 1):
                    index = component_base + Int32(component * _SUBWARP) + lane
                    partial[index] = Float32(partial[index]) + Float32(partial[index + stride])
            cute.arch.sync_threads()
            stride = stride >> Int32(1)
        if lane == 0:
            normalization_spans[work, cell] = Float32(span if cell_live else Int64(1))
            if cell_live:
                row_major = coefficient_row * plane_width + coefficient_column
                target_brick = row_major // Int64(self.cells_per_brick)
                target_cell = row_major - target_brick * Int64(
                    self.cells_per_brick
                )
                target_work = Int64(work_group_offsets[group]) + target_brick
                pixel_square_sums[target_work, target_cell] = Float32(
                    partial[component_base + Int32(12 * _SUBWARP)]
                )
                for channel in cutlass.range_constexpr(3):
                    pixel_sums[target_work, target_cell, channel] = (
                        Float32(
                            partial[
                                component_base + Int32(channel * _SUBWARP)
                            ]
                        )
                        + Float32(
                            partial[
                                component_base
                                + Int32((3 + channel) * _SUBWARP)
                            ]
                        )
                        + Float32(
                            partial[
                                component_base
                                + Int32((6 + channel) * _SUBWARP)
                            ]
                        )
                        + Float32(
                            partial[
                                component_base
                                + Int32((9 + channel) * _SUBWARP)
                            ]
                        )
                    )
            for quadrant in cutlass.range_constexpr(4):
                for channel in cutlass.range_constexpr(3):
                    component = quadrant * 3 + channel
                    child_sums[work, cell, quadrant, channel] = (
                        Float32(partial[component_base + Int32(component * _SUBWARP)])
                        if cell_live
                        else Float32(0.0)
                    )


class RasterSubwarpAffineHierarchyMoments:
    """Reduce the finest raster moments into every coarser scale in parallel."""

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
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_ids: cute.Tensor,
        work_local_units: cute.Tensor,
        work_group_offsets: cute.Tensor,
        pixel_sums: cute.Tensor,
        child_sums: cute.Tensor,
        normalization_spans: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            image_sizes,
            levels,
            active_document_count,
            active_scale_count,
            work_group_ids,
            work_local_units,
            work_group_offsets,
            pixel_sums,
            child_sums,
            normalization_spans,
        ).launch(
            grid=[self.brick_capacity, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_ids: cute.Tensor,
        work_local_units: cute.Tensor,
        work_group_offsets: cute.Tensor,
        pixel_sums: cute.Tensor,
        child_sums: cute.Tensor,
        normalization_spans: cute.Tensor,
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
        document_live = document < Int64(active_document_count[0])
        level = Int64(0)
        height = Int64(1)
        width = Int64(1)
        if document_live:
            level = Int64(levels[document])
            height = Int64(image_sizes[document, 0])
            width = Int64(image_sizes[document, 1])
        terminal_scale = cutlass.min(
            Int64(active_scale_count[0]) - Int64(1), level
        )
        document_live = (
            document_live and scale >= Int64(1) and scale < terminal_scale
        )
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
        smem = cutlass.utils.SmemAllocator()
        coordinates = smem.allocate_tensor(
            Int64,
            cute.make_layout((self.cells_per_brick * 2,)),
            byte_alignment=16,
        )
        partial = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.cells_per_brick * _MOMENTS * _SUBWARP,)),
            byte_alignment=16,
        )
        if lane == 0:
            coordinate_row = Int64(0)
            coordinate_column = Int64(0)
            if cell_live:
                coordinate_row, coordinate_column = (
                    inverse_compact_rectangular_morton(
                        local_cell, plane_height, plane_width
                    )
                )
            coordinates[cell * Int32(2)] = coordinate_row
            coordinates[cell * Int32(2) + Int32(1)] = coordinate_column
        cute.arch.sync_threads()
        coefficient_row = Int64(coordinates[cell * Int32(2)])
        coefficient_column = Int64(
            coordinates[cell * Int32(2) + Int32(1)]
        )

        fine_exponent = (
            level
            if terminal_scale <= 1
            else level - terminal_scale + Int64(1)
        )
        fine_span = Int64(1) << cutlass.max(fine_exponent, Int64(0))
        fine_height = (height + fine_span - Int64(1)) // fine_span
        fine_width = (width + fine_span - Int64(1)) // fine_span
        factor = Int64(1) << cutlass.max(
            terminal_scale - scale - Int64(1), Int64(0)
        )
        per_quadrant = factor * factor
        descendant_count = Int64(4) * per_quadrant
        sums = [Float32(0.0) for _ in range(_MOMENTS)]
        descendant = Int64(lane)
        fine_group = (
            terminal_scale * Int64(self.document_capacity) + document
        )
        fine_group_begin = Int64(0)
        if cell_live:
            fine_group_begin = Int64(work_group_offsets[fine_group])
        while cell_live and descendant < descendant_count:
            quadrant = descendant // per_quadrant
            within = descendant - quadrant * per_quadrant
            local_row = within // factor
            local_column = within - local_row * factor
            quadrant_row = quadrant // Int64(2)
            quadrant_column = quadrant - quadrant_row * Int64(2)
            fine_row = (
                coefficient_row * Int64(2) * factor
                + quadrant_row * factor
                + local_row
            )
            fine_column = (
                coefficient_column * Int64(2) * factor
                + quadrant_column * factor
                + local_column
            )
            if fine_row < fine_height and fine_column < fine_width:
                fine_linear = fine_row * fine_width + fine_column
                fine_brick = fine_linear // Int64(self.cells_per_brick)
                fine_cell = fine_linear - fine_brick * Int64(
                    self.cells_per_brick
                )
                fine_work = fine_group_begin + fine_brick
                for channel in cutlass.range_constexpr(3):
                    total = Float32(
                        pixel_sums[fine_work, fine_cell, channel]
                    )
                    component = quadrant * Int64(3) + Int64(channel)
                    for candidate in cutlass.range_constexpr(_MOMENTS):
                        if component == Int64(candidate):
                            sums[candidate] = sums[candidate] + total
            descendant = descendant + Int64(_SUBWARP)

        component_base = Int32(
            cell * Int32(_MOMENTS) * Int32(_SUBWARP)
        )
        for component in cutlass.range_constexpr(_MOMENTS):
            partial[
                component_base + Int32(component * _SUBWARP) + lane
            ] = sums[component]
        cute.arch.sync_threads()
        stride = Int32(_SUBWARP // 2)
        while stride > 0:
            if lane < stride:
                for component in cutlass.range_constexpr(_MOMENTS):
                    index = (
                        component_base
                        + Int32(component * _SUBWARP)
                        + lane
                    )
                    partial[index] = Float32(partial[index]) + Float32(
                        partial[index + stride]
                    )
            cute.arch.sync_threads()
            stride = stride >> Int32(1)
        if lane == 0 and document_live:
            normalization_spans[work, cell] = Float32(
                span if cell_live else Int64(1)
            )
            for quadrant in cutlass.range_constexpr(4):
                for channel in cutlass.range_constexpr(3):
                    component = quadrant * 3 + channel
                    child_sums[work, cell, quadrant, channel] = (
                        Float32(
                            partial[
                                component_base
                                + Int32(component * _SUBWARP)
                            ]
                        )
                        if cell_live
                        else Float32(0.0)
                    )


@jit_cache
def _compile_raster_document_rms_from_moments(
    document_capacity: int,
    group_capacity: int,
    brick_capacity: int,
    cells_per_brick: int,
    channels: int,
):
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    scalar = fake_tensor(Int64, (1,))
    offsets = fake_tensor(Int64, (group_capacity + 1,))
    square_sums = fake_tensor(Float32, (brick_capacity, cells_per_brick))
    documents_f32 = fake_tensor(Float32, (document_capacity,))
    return cute.compile(
        RasterDocumentRMSFromMoments(
            document_capacity, cells_per_brick, channels
        ),
        sizes,
        levels,
        scalar,
        scalar,
        offsets,
        square_sums,
        documents_f32,
        documents_f32,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@jit_cache
def _compile_raster_subwarp_finest_pyramid_moments(
    document_capacity: int,
    group_capacity: int,
    brick_capacity: int,
    cells_per_brick: int,
    channels: int,
):
    pointers = fake_tensor(Int64, (document_capacity,))
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    scalar = fake_tensor(Int64, (1,))
    relation = fake_tensor(Int64, (brick_capacity,))
    offsets = fake_tensor(Int64, (group_capacity + 1,))
    moments = fake_tensor(Float32, (brick_capacity, cells_per_brick, 4, channels))
    spans = fake_tensor(Float32, (brick_capacity, cells_per_brick))
    pixel_sums = fake_tensor(
        Float32, (brick_capacity, cells_per_brick, channels)
    )
    square_sums = fake_tensor(Float32, (brick_capacity, cells_per_brick))
    return cute.compile(
        RasterSubwarpFinestPyramidMoments(
            brick_capacity,
            document_capacity,
            cells_per_brick,
            channels,
        ),
        pointers,
        sizes,
        levels,
        scalar,
        scalar,
        relation,
        relation,
        offsets,
        moments,
        spans,
        pixel_sums,
        square_sums,
        Float32(1.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@jit_cache
def _compile_raster_subwarp_affine_hierarchy_moments(
    document_capacity: int,
    group_capacity: int,
    brick_capacity: int,
    cells_per_brick: int,
    channels: int,
):
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    scalar = fake_tensor(Int64, (1,))
    relation = fake_tensor(Int64, (brick_capacity,))
    offsets = fake_tensor(Int64, (group_capacity + 1,))
    moments = fake_tensor(
        Float32, (brick_capacity, cells_per_brick, 4, channels)
    )
    pixel_sums = fake_tensor(
        Float32, (brick_capacity, cells_per_brick, channels)
    )
    spans = fake_tensor(Float32, (brick_capacity, cells_per_brick))
    return cute.compile(
        RasterSubwarpAffineHierarchyMoments(
            brick_capacity,
            document_capacity,
            cells_per_brick,
            channels,
        ),
        sizes,
        levels,
        scalar,
        scalar,
        relation,
        relation,
        offsets,
        pixel_sums,
        moments,
        spans,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cute_op(
    "attn_demo::raster_document_rms_from_moments_out",
    mutates_args=("document_square_sums", "document_rms"),
    device_types="cuda",
)
def raster_document_rms_from_moments_out(
    image_sizes: Tensor,
    levels: Tensor,
    active_document_count: Tensor,
    active_scale_count: Tensor,
    work_group_offsets: Tensor,
    pixel_square_sums: Tensor,
    document_square_sums: Tensor,
    document_rms: Tensor,
    cells_per_brick: int,
    channels: int,
) -> None:
    _compile_raster_document_rms_from_moments(
        image_sizes.shape[0],
        work_group_offsets.shape[0] - 1,
        pixel_square_sums.shape[0],
        cells_per_brick,
        channels,
    )(
        image_sizes,
        levels,
        active_document_count.reshape(1),
        active_scale_count.reshape(1),
        work_group_offsets,
        pixel_square_sums,
        document_square_sums,
        document_rms,
    )


@cute_op(
    "attn_demo::raster_child_moments_out",
    mutates_args=(
        "child_sums",
        "normalization_spans",
        "pixel_sums",
        "pixel_square_sums",
    ),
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
    work_group_offsets: Tensor,
    child_sums: Tensor,
    normalization_spans: Tensor,
    pixel_sums: Tensor,
    pixel_square_sums: Tensor,
    input_scale: float,
    channels: int,
) -> None:
    _compile_raster_subwarp_finest_pyramid_moments(
        image_sizes.shape[0],
        work_group_offsets.shape[0] - 1,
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
        work_group_offsets,
        child_sums,
        normalization_spans,
        pixel_sums,
        pixel_square_sums,
        input_scale,
    )
    _compile_raster_subwarp_affine_hierarchy_moments(
        image_sizes.shape[0],
        work_group_offsets.shape[0] - 1,
        work_group_ids.shape[0],
        child_sums.shape[1],
        channels,
    )(
        image_sizes,
        levels,
        active_document_count.reshape(1),
        active_scale_count.reshape(1),
        work_group_ids,
        work_local_units,
        work_group_offsets,
        pixel_sums,
        child_sums,
        normalization_spans,
    )


__all__ = [
    "RasterChildMomentWorkspace",
    "allocate_raster_child_moment_workspace",
    "raster_child_moments_out",
    "raster_document_rms_from_moments_out",
]
