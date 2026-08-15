"""CuTe producers from raster or packed Haar storage into sparse candidates.

The kernels in this module stop at the common sparse-Haar candidate boundary.
They do not construct ZTC topology, sample epsilon, or bind model rows.  Those
operations are owned by :mod:`src.data.analytic_sparse_haar_triton` for every
source.

Raster input is one ragged, concatenated tensor plus O(documents) offsets.  A
scale/document cell-prefix tensor is the only hierarchy schedule.  Every cell
is analyzed independently and in parallel; image depth is never a host loop or
kernel specialization.  The first pass publishes only brick keys containing a
coefficient above the analysis floor.  After the ordinary keyed radix reduce,
the second pass fills every cell of each retained brick, including values below
the floor.  No dense coefficient plane or coefficient-sized support mask is
ever materialized.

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


_THREADS = 256
_FINE_CELLS_PER_CTA = 128
_FINE_SUPPORT_LIMIT = 64
_SEARCH_STEPS = 48
_MORTON_BITS = 31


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


@cute.jit
def _inverse_compact_rectangular_morton(
    rank: Int64,
    height: Int64,
    width: Int64,
):
    """Map one compact Morton rank to its rectangular row and column."""

    row = Int64(0)
    column = Int64(0)
    local_height = height
    local_width = width
    remaining = rank
    for step in cutlass.range(_MORTON_BITS, unroll_full=True):
        bit = Int64(_MORTON_BITS - 1 - step)
        half = Int64(1) << bit
        upper = cutlass.min(cutlass.max(local_height, Int64(0)), half)
        lower = cutlass.min(
            cutlass.max(local_height - half, Int64(0)), half
        )
        left = cutlass.min(cutlass.max(local_width, Int64(0)), half)
        right = cutlass.min(
            cutlass.max(local_width - half, Int64(0)), half
        )
        upper_left = upper * left
        upper_right = upper * right
        lower_left = lower * left
        choose_right = remaining >= upper_left
        after_left = remaining - upper_left
        choose_lower_left = choose_right and after_left >= upper_right
        after_upper = after_left - upper_right
        choose_lower_right = (
            choose_lower_left and after_upper >= lower_left
        )
        down = choose_lower_left
        rightward = choose_right and not choose_lower_left
        rightward = rightward or choose_lower_right
        remaining = (
            remaining
            if not choose_right
            else (
                after_left
                if not choose_lower_left
                else (
                    after_upper
                    if not choose_lower_right
                    else after_upper - lower_left
                )
            )
        )
        row = row + (half if down else Int64(0))
        column = column + (half if rightward else Int64(0))
        local_height = lower if down else upper
        local_width = right if rightward else left
    return row, column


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
    raster_values: cute.Tensor,
    raster_offsets: cute.Tensor,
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
        source = (
            Int64(raster_offsets[document])
            + (image_row * width + image_column) * channels
            + channel
        )
        sample = Float32(0.0)
        if inside:
            sample = Float32(raster_values[source]) * input_scale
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
    raster_values: cute.Tensor,
    raster_offsets: cute.Tensor,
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
            source = (
                Int64(raster_offsets[document])
                + (image_row * width + image_column) * channels
                + channel
            )
            sample = Float32(raster_values[source]) * input_scale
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
        raster_values: cute.Tensor,
        raster_offsets: cute.Tensor,
        image_sizes: cute.Tensor,
        active_document_count: cute.Tensor,
        document_square_sums: cute.Tensor,
        document_rms: cute.Tensor,
        input_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            raster_values,
            raster_offsets,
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
        raster_values: cute.Tensor,
        raster_offsets: cute.Tensor,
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
            base = Int64(raster_offsets[document])
            while index < scalar_count:
                value = Float32(raster_values[base + index]) * input_scale
                partial = partial + value * value
                index = index + Int64(_THREADS)
        square_sum = _cta_sum(partial, reduction, thread)
        if thread == 0 and document < active:
            document_square_sums[document] = square_sum
            denominator = cutlass.max(scalar_count, Int64(1))
            document_rms[document] = cute.math.sqrt(
                square_sum / Float32(denominator), approx=False
            )


class RasterWorkGroupCounts:
    """Form every scale/document work count in one device launch."""

    def __init__(
        self,
        group_capacity: int,
        document_capacity: int,
        cells_per_brick: int,
    ) -> None:
        self.group_capacity = group_capacity
        self.document_capacity = document_capacity
        self.cells_per_brick = cells_per_brick
        self.blocks = (group_capacity + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        active_document_count: cute.Tensor,
        active_scale_count: cute.Tensor,
        work_group_counts: cute.Tensor,
        active_group_control: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(
            image_sizes,
            levels,
            active_document_count,
            active_scale_count,
            work_group_counts,
            active_group_control,
        ).launch(
            grid=[self.blocks, 1, 1],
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
        work_group_counts: cute.Tensor,
        active_group_control: cute.Tensor,
    ):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        group = Int64(block * _THREADS + thread)
        documents = Int64(self.document_capacity)
        scales = Int64(active_scale_count[0])
        if group < self.group_capacity:
            scale = group // documents
            document = group - scale * documents
            active = (
                document < Int64(active_document_count[0])
                and scale < scales
                and scale <= Int64(levels[document])
            )
            units = Int64(0)
            if active:
                level = Int64(levels[document])
                exponent = level if scale <= 1 else level - scale + Int64(1)
                span = Int64(1) << cutlass.max(exponent, Int64(0))
                height = Int64(image_sizes[document, 0])
                width = Int64(image_sizes[document, 1])
                cells = (
                    (height + span - Int64(1)) // span
                    * ((width + span - Int64(1)) // span)
                )
                if span * span <= Int64(_FINE_SUPPORT_LIMIT):
                    units = (
                        cells + Int64(_FINE_CELLS_PER_CTA - 1)
                    ) // Int64(_FINE_CELLS_PER_CTA)
                else:
                    units = (
                        cells + Int64(self.cells_per_brick - 1)
                    ) // Int64(self.cells_per_brick)
            work_group_counts[group] = units
        if group == 0:
            active_group_control[0] = Int64(self.group_capacity)
            active_group_control[1] = documents


class RasterHaarPass:
    """Analyze all scale/document cells in one scale-parallel launch."""

    def __init__(
        self,
        work_capacity: int,
        group_capacity: int,
        row_capacity: int,
        cells_per_brick: int,
        channels: int,
        row_width: int,
        write_values: bool,
    ) -> None:
        self.work_capacity = work_capacity
        self.group_capacity = group_capacity
        self.row_capacity = row_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels
        self.row_width = row_width
        self.write_values = write_values

    @cute.jit
    def __call__(
        self,
        raster_values: cute.Tensor,
        raster_offsets: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        analysis_relative_epsilon: cute.Tensor,
        document_rms: cute.Tensor,
        work_group_offsets: cute.Tensor,
        active_group_count: cute.Tensor,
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
            raster_values,
            raster_offsets,
            image_sizes,
            levels,
            analysis_relative_epsilon,
            document_rms,
            work_group_offsets,
            active_group_count,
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
        raster_values: cute.Tensor,
        raster_offsets: cute.Tensor,
        image_sizes: cute.Tensor,
        levels: cute.Tensor,
        analysis_relative_epsilon: cute.Tensor,
        document_rms: cute.Tensor,
        work_group_offsets: cute.Tensor,
        active_group_count: cute.Tensor,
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
        groups = Int64(active_group_count[0])
        terminal = Int64(0)
        if groups > 0:
            terminal = Int64(work_group_offsets[groups])
        live = work < terminal
        group = Int64(0)
        if live:
            group = _find_group(work, groups, work_group_offsets)
        documents = Int64(active_group_count[1])
        scale = group // documents
        document = group - scale * documents
        level = Int64(0)
        height = Int64(1)
        width = Int64(1)
        local_unit = Int64(0)
        if live:
            level = Int64(levels[document])
            height = Int64(image_sizes[document, 0])
            width = Int64(image_sizes[document, 1])
            local_unit = work - Int64(work_group_offsets[group])
        exponent = level if scale <= 1 else level - scale + Int64(1)
        span = Int64(1) << cutlass.max(exponent, Int64(0))
        plane_height = (height + span - Int64(1)) // span
        plane_width = (width + span - Int64(1)) // span
        plane_cells = plane_height * plane_width
        fine = span * span <= Int64(_FINE_SUPPORT_LIMIT)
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
                    _inverse_compact_rectangular_morton(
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
                        raster_values,
                        raster_offsets,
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
                        _inverse_compact_rectangular_morton(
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
                            raster_values,
                            raster_offsets,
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
    ) -> None:
        self.row_capacity = row_capacity
        self.group_capacity = group_capacity
        self.document_capacity = document_capacity
        self.output_capacity = output_capacity
        self.cells_per_brick = cells_per_brick
        self.channels = channels
        self.row_width = row_width
        self.morton_input = morton_input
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
                component_cell = column % Int64(self.cells_per_brick)
                component = column // Int64(self.cells_per_brick)
                morton_cell = (
                    ordinal * Int64(self.cells_per_brick) + component_cell
                )
                valid_components = Int64(
                    self.channels if scale == 0 else 3 * self.channels
                )
                valid = morton_cell < plane_cells and component < valid_components
                value = Float32(0.0)
                if valid:
                    source_row = work
                    source_cell = component_cell
                    if not self.morton_input:
                        source_y, source_x = _inverse_compact_rectangular_morton(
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
                    source_column = (
                        component * Int64(self.cells_per_brick) + source_cell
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
                        component_cell = column % Int64(self.cells_per_brick)
                        component = column // Int64(self.cells_per_brick)
                        morton_cell = (
                            ordinal * Int64(self.cells_per_brick)
                            + component_cell
                        )
                        valid_components = Int64(
                            self.channels if scale == 0 else 3 * self.channels
                        )
                        valid = (
                            morton_cell < plane_cells
                            and component < valid_components
                        )
                        value = Float32(0.0)
                        if valid:
                            source_row = work
                            source_cell = component_cell
                            if not self.morton_input:
                                source_y, source_x = (
                                    _inverse_compact_rectangular_morton(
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
def _compile_raster_document_rms(
    input_dtype,
    raster_capacity: int,
    document_capacity: int,
    channels: int,
):
    raster = fake_tensor(input_dtype, (raster_capacity,))
    offsets = fake_tensor(Int64, (document_capacity + 1,))
    sizes = fake_tensor(Int64, (document_capacity, 2))
    scalar = fake_tensor(Int64, (1,))
    documents_f32 = fake_tensor(Float32, (document_capacity,))
    return cute.compile(
        RasterDocumentRMS(document_capacity, channels),
        raster,
        offsets,
        sizes,
        scalar,
        documents_f32,
        documents_f32,
        Float32(1.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@jit_cache
def _compile_raster_work_group_counts(
    group_capacity: int,
    document_capacity: int,
    cells_per_brick: int,
):
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    scalar = fake_tensor(Int64, (1,))
    counts = fake_tensor(Int64, (group_capacity,))
    control = fake_tensor(Int64, (2,))
    return cute.compile(
        RasterWorkGroupCounts(
            group_capacity, document_capacity, cells_per_brick
        ),
        sizes,
        levels,
        scalar,
        scalar,
        counts,
        control,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@jit_cache
def _compile_raster_haar_pass(
    input_dtype,
    output_dtype,
    raster_capacity: int,
    document_capacity: int,
    group_capacity: int,
    work_capacity: int,
    row_capacity: int,
    cells_per_brick: int,
    channels: int,
    row_width: int,
    write_values: bool,
):
    raster = fake_tensor(input_dtype, (raster_capacity,))
    offsets = fake_tensor(Int64, (document_capacity + 1,))
    sizes = fake_tensor(Int64, (document_capacity, 2))
    levels = fake_tensor(Int64, (document_capacity,))
    documents_f32 = fake_tensor(Float32, (document_capacity,))
    groups = fake_tensor(Int64, (group_capacity + 1,))
    group_control = fake_tensor(Int64, (2,))
    rows_i64 = fake_tensor(Int64, (row_capacity,))
    rows = fake_tensor(output_dtype, (row_capacity, row_width))
    scalar_i64 = fake_tensor(Int64, (1,))
    scalar_i32 = fake_tensor(Int32, (1,))
    return cute.compile(
        RasterHaarPass(
            work_capacity,
            group_capacity,
            row_capacity,
            cells_per_brick,
            channels,
            row_width,
            write_values,
        ),
        raster,
        offsets,
        sizes,
        levels,
        documents_f32,
        documents_f32,
        groups,
        group_control,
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
    "attn_demo::raster_work_group_counts_out",
    mutates_args=("work_group_counts", "active_group_control"),
    device_types="cuda",
)
def raster_work_group_counts_out(
    image_sizes: Tensor,
    levels: Tensor,
    active_document_count: Tensor,
    active_scale_count: Tensor,
    work_group_counts: Tensor,
    active_group_control: Tensor,
    cells_per_brick: int,
) -> None:
    flat_counts = work_group_counts.reshape(-1)
    _compile_raster_work_group_counts(
        flat_counts.shape[0], image_sizes.shape[0], cells_per_brick
    )(
        image_sizes,
        levels,
        active_document_count.reshape(1),
        active_scale_count.reshape(1),
        flat_counts,
        active_group_control,
    )


@cute_op(
    "attn_demo::raster_document_rms_out",
    mutates_args=("document_square_sums", "document_rms"),
    device_types="cuda",
)
def raster_document_rms_out(
    raster_values: Tensor,
    raster_offsets: Tensor,
    image_sizes: Tensor,
    active_document_count: Tensor,
    document_square_sums: Tensor,
    document_rms: Tensor,
    input_scale: float,
    channels: int,
) -> None:
    compiled = _compile_raster_document_rms(
        _cute_dtype(raster_values.dtype),
        raster_values.shape[0],
        image_sizes.shape[0],
        channels,
    )
    compiled(
        raster_values,
        raster_offsets,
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
    raster_values: Tensor,
    raster_offsets: Tensor,
    image_sizes: Tensor,
    levels: Tensor,
    analysis_relative_epsilon: Tensor,
    document_rms: Tensor,
    work_group_offsets: Tensor,
    active_group_control: Tensor,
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
) -> None:
    row_width = output_values.shape[1]
    compiled = _compile_raster_haar_pass(
        _cute_dtype(raster_values.dtype),
        _cute_dtype(output_values.dtype),
        raster_values.shape[0],
        image_sizes.shape[0],
        work_group_offsets.shape[0] - 1,
        max(
            1,
            raster_values.shape[0] // channels // _FINE_SUPPORT_LIMIT
            + work_group_offsets.shape[0] - 1,
        ),
        output_values.shape[0],
        cells_per_brick,
        channels,
        row_width,
        False,
    )
    required_work_capacity.zero_()
    output_count.zero_()
    compiled(
        raster_values,
        raster_offsets,
        image_sizes,
        levels,
        analysis_relative_epsilon,
        document_rms,
        work_group_offsets,
        active_group_control,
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
    raster_values: Tensor,
    raster_offsets: Tensor,
    image_sizes: Tensor,
    levels: Tensor,
    analysis_relative_epsilon: Tensor,
    document_rms: Tensor,
    work_group_offsets: Tensor,
    active_group_control: Tensor,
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
) -> None:
    compiled = _compile_raster_haar_pass(
        _cute_dtype(raster_values.dtype),
        _cute_dtype(output_values.dtype),
        raster_values.shape[0],
        image_sizes.shape[0],
        work_group_offsets.shape[0] - 1,
        max(
            1,
            raster_values.shape[0] // channels // _FINE_SUPPORT_LIMIT
            + work_group_offsets.shape[0] - 1,
        ),
        output_values.shape[0],
        cells_per_brick,
        channels,
        output_values.shape[1],
        True,
    )
    compiled(
        raster_values,
        raster_offsets,
        image_sizes,
        levels,
        analysis_relative_epsilon,
        document_rms,
        work_group_offsets,
        active_group_control,
        output_scale_ids,
        output_document_ids,
        output_ordinals,
        output_values,
        output_count.reshape(1),
        required_work_capacity.reshape(1),
        status.reshape(1),
        input_scale,
    )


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
    "raster_document_rms_out",
    "raster_haar_retained_values_out",
    "raster_haar_significant_keys_out",
    "raster_work_group_counts_out",
]
