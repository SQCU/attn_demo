"""Bounded-memory Haar analysis into sparse multi-LOD coefficient rows."""

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
import math
from pathlib import Path

import torch

from .coefficients import CoefficientLayout
from .sparse_multilod import (
    SparseCoefficientRows,
    SparseMultiLODDocument,
)
from .sparse_coefficient_store import (
    SparseCoefficientStoreWriter,
)


SampleRegion = Callable[[int, int, int, int], torch.Tensor]
ConstantRegion = Callable[[int, int, int], torch.Tensor | None]
SparseScaleRowSink = Callable[[int, SparseCoefficientRows], None]


def _bounded_extent(limit: int, start: int, span: int) -> int:
    return min(max(limit - start, 0), span)


def rectangular_morton_rank(
    row: int,
    column: int,
    height: int,
    width: int,
) -> int:
    """Return one compact rectangular Morton rank without a plane tensor."""

    rank = 0
    for bit in reversed(range((max(height, width) - 1).bit_length())):
        half = 1 << bit
        parent_shift = bit + 1
        row_base = (row >> parent_shift) << parent_shift
        column_base = (column >> parent_shift) << parent_shift
        upper_rows = _bounded_extent(height, row_base, half)
        lower_rows = _bounded_extent(height, row_base + half, half)
        left_columns = _bounded_extent(width, column_base, half)
        right_columns = _bounded_extent(width, column_base + half, half)
        child = (((row >> bit) & 1) << 1) | ((column >> bit) & 1)
        if child > 0:
            rank += upper_rows * left_columns
        if child > 1:
            rank += upper_rows * right_columns
        if child > 2:
            rank += lower_rows * left_columns
    return rank


def _rectangular_morton_coordinates(
    height: int,
    width: int,
):
    """Yield compact Morton order without storing the coordinate plane."""

    extent = 1 << (max(height, width) - 1).bit_length()

    def visit(top: int, left: int, size: int):
        if top >= height or left >= width:
            return
        if size == 1:
            yield top, left
            return
        half = size // 2
        for row_offset, column_offset in (
            (0, 0),
            (0, half),
            (half, 0),
            (half, half),
        ):
            yield from visit(
                top + row_offset,
                left + column_offset,
                half,
            )

    yield from visit(0, 0, extent)


def _haar_combine(
    upper_left: torch.Tensor,
    upper_right: torch.Tensor,
    lower_left: torch.Tensor,
    lower_right: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply one orthonormal two-dimensional Haar node."""

    half = 0.5
    return (
        (upper_left + upper_right + lower_left + lower_right) * half,
        (upper_left - upper_right + lower_left - lower_right) * half,
        (upper_left + upper_right - lower_left - lower_right) * half,
        (upper_left - upper_right - lower_left + lower_right) * half,
    )


class _DetailRowCollector:
    """Retain only significant rows or ancestors of retained child rows."""

    def __init__(
        self,
        *,
        height: int,
        width: int,
        channels: int,
        cells_per_row: int,
        absolute_epsilon: float,
        scale: int,
        child: "_DetailRowCollector | None",
        reference: torch.Tensor,
        row_sink: SparseScaleRowSink | None,
        maximum_buffered_rows: int,
        maximum_pending_parent_masks: int,
        track_direct_rows: bool,
    ) -> None:
        self.height = height
        self.width = width
        self.channels = channels
        self.cells_per_row = cells_per_row
        self.absolute_epsilon = absolute_epsilon
        self.scale = scale
        self.child = child
        self.reference = reference
        self.row_sink = row_sink
        self.maximum_buffered_rows = maximum_buffered_rows
        self.maximum_pending_parent_masks = maximum_pending_parent_masks
        self.capacity = -(-(height * width) // cells_per_row)
        self.current_ordinal: int | None = None
        self.current_valid_cells = 0
        self.current_values: torch.Tensor | None = None
        self.next_rank = 0
        # Rows remain tensor chunks from analysis through publication.  The
        # previous implementation exploded each chunk through tolist/unbind,
        # creating one Python object per retained row before rebuilding the
        # same tensors at the next boundary.
        self.values: list[torch.Tensor] = []
        self.ordinals: list[torch.Tensor] = []
        self.valid_counts: list[torch.Tensor] = []
        self.significant: list[torch.Tensor] = []
        self.successor_masks: list[torch.Tensor] = []
        self.buffered_row_count = 0
        self.pending_parent_ordinals: list[torch.Tensor] = []
        self.pending_parent_masks: list[torch.Tensor] = []
        self.pending_parent_count = 0
        self.full_squared_sum = reference.new_zeros((), dtype=torch.float32)
        self.full_valid_scalar_count = 0
        self.direct_row_ordinals: list[torch.Tensor] | None = (
            [] if track_direct_rows else None
        )

    def _record_parents(self, ordinals: torch.Tensor) -> None:
        """Retain a tensorized Morton traversal frontier, never row objects."""

        if not ordinals.numel():
            return
        if self.direct_row_ordinals is not None:
            self.direct_row_ordinals.append(ordinals)
        if self.scale == 1:
            return
        parent_ordinals = ordinals.bitwise_right_shift(2)
        child_slots = ordinals.bitwise_and(3)
        unique_parents, inverse = torch.unique_consecutive(
            parent_ordinals,
            return_inverse=True,
        )
        masks = torch.zeros(
            unique_parents.shape[0],
            dtype=torch.int64,
            device=ordinals.device,
        ).index_add_(
            0,
            inverse,
            torch.ones_like(child_slots) << child_slots,
        ).to(torch.uint8)
        self.pending_parent_ordinals.append(unique_parents)
        self.pending_parent_masks.append(masks)
        self.pending_parent_count += unique_parents.shape[0]
        if self.pending_parent_count > self.maximum_pending_parent_masks:
            raise MemoryError(
                "sparse Haar parent-link traversal frontier exceeded its "
                f"explicit bound of {self.maximum_pending_parent_masks} rows"
            )

    def take_parent_masks(self, first: int, count: int) -> torch.Tensor:
        """Consume child links for one monotonically visited parent range."""

        result = torch.zeros(
            count,
            dtype=torch.uint8,
            device=self.reference.device,
        )
        if not self.pending_parent_ordinals:
            return result
        ordinals = torch.cat(tuple(self.pending_parent_ordinals))
        masks = torch.cat(tuple(self.pending_parent_masks)).to(torch.int64)
        unique, inverse = torch.unique_consecutive(
            ordinals,
            return_inverse=True,
        )
        merged = torch.zeros(
            unique.shape[0],
            dtype=torch.int64,
            device=unique.device,
        ).index_add_(0, inverse, masks)
        selected = unique.ge(first) & unique.lt(first + count)
        result.index_copy_(
            0,
            unique[selected].sub(first),
            merged[selected].to(torch.uint8),
        )
        retained = unique.ge(first + count)
        retained_ordinals = unique[retained]
        self.pending_parent_ordinals = [retained_ordinals]
        self.pending_parent_masks = [merged[retained].to(torch.uint8)]
        self.pending_parent_count = retained_ordinals.shape[0]
        return result

    def consume_direct_row(self, ordinal: int) -> torch.Tensor:
        """Consume one scale-one link into its approximation brick."""

        if not self.direct_row_ordinals:
            return torch.zeros((), dtype=torch.bool, device=self.reference.device)
        ordinals = torch.cat(tuple(self.direct_row_ordinals))
        matched = ordinals.eq(ordinal).any()
        retained = ordinals.gt(ordinal)
        self.direct_row_ordinals = [ordinals[retained]]
        return matched

    def add(
        self,
        row: int,
        column: int,
        details: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        del row, column
        self.full_squared_sum.add_(sum(
            value.float().square().sum() for value in details
        ))
        self.full_valid_scalar_count += sum(
            value.numel() for value in details
        )
        rank = self.next_rank
        self.next_rank += 1
        ordinal, cell = divmod(rank, self.cells_per_row)
        if self.current_ordinal != ordinal:
            self.flush()
            self.current_ordinal = ordinal
            self.current_valid_cells = 0
            self.current_values = self.reference.new_zeros(
                3,
                self.channels,
                self.cells_per_row,
            )
        for orientation, value in enumerate(details):
            self.current_values[orientation, :, cell] = value
        self.current_valid_cells = max(self.current_valid_cells, cell + 1)
        if cell + 1 == self.cells_per_row:
            self.flush()

    def add_many(self, details: torch.Tensor) -> None:
        """Append a Morton-ordered bounded tile without scalar cell dispatch."""

        self.full_squared_sum.add_(details.float().square().sum())
        self.full_valid_scalar_count += details.numel()

        offset = 0
        count = details.shape[0]
        while offset < count and self.next_rank % self.cells_per_row:
            ordinal, cell = divmod(self.next_rank, self.cells_per_row)
            copied = min(self.cells_per_row - cell, count - offset)
            self.current_values[:, :, cell : cell + copied].copy_(
                details[offset : offset + copied].permute(1, 2, 0)
            )
            offset += copied
            self.next_rank += copied
            self.current_valid_cells = max(
                self.current_valid_cells,
                cell + copied,
            )
            if cell + copied == self.cells_per_row:
                self.flush()

        complete_rows = (count - offset) // self.cells_per_row
        if complete_rows:
            scalar_count = complete_rows * self.cells_per_row
            values = (
                details[offset : offset + scalar_count]
                .reshape(
                    complete_rows,
                    self.cells_per_row,
                    3,
                    self.channels,
                )
                .permute(0, 2, 3, 1)
                .contiguous()
            )
            first_ordinal = self.next_rank // self.cells_per_row
            successor_masks = (
                torch.zeros(
                    complete_rows,
                    dtype=torch.uint8,
                    device=details.device,
                )
                if self.child is None
                else self.child.take_parent_masks(
                    first_ordinal,
                    complete_rows,
                )
            )
            significant = values.abs().amax(dim=(1, 2, 3)).gt(
                self.absolute_epsilon
            )
            selected = (significant | successor_masks.ne(0)).nonzero().flatten()
            if selected.numel():
                selected_ordinals = selected + first_ordinal
                self._append_complete_rows(
                    values.index_select(0, selected),
                    selected_ordinals,
                    significant.index_select(0, selected),
                    successor_masks.index_select(0, selected),
                )
            offset += scalar_count
            self.next_rank += scalar_count

        while offset < count:
            ordinal, cell = divmod(self.next_rank, self.cells_per_row)
            if self.current_ordinal != ordinal:
                self.flush()
                self.current_ordinal = ordinal
                self.current_valid_cells = 0
                self.current_values = self.reference.new_zeros(
                    3,
                    self.channels,
                    self.cells_per_row,
                )
            copied = min(self.cells_per_row - cell, count - offset)
            self.current_values[:, :, cell : cell + copied].copy_(
                details[offset : offset + copied].permute(1, 2, 0)
            )
            offset += copied
            self.next_rank += copied
            self.current_valid_cells = max(
                self.current_valid_cells,
                cell + copied,
            )
            if cell + copied == self.cells_per_row:
                self.flush()

    def _append_complete_rows(
        self,
        values: torch.Tensor,
        ordinals: torch.Tensor,
        significant: torch.Tensor,
        successor_masks: torch.Tensor,
    ) -> None:
        """Append already filtered complete rows with work proportional to K."""

        position = 0
        row_count = values.shape[0]
        while position < row_count:
            available = (
                row_count - position
                if self.row_sink is None
                else self.maximum_buffered_rows - self.buffered_row_count
            )
            if available == 0:
                self._emit_page()
                continue
            stop = min(row_count, position + available)
            row_values = values[position:stop]
            row_ordinals = ordinals[position:stop]
            count = stop - position
            self.values.append(row_values.reshape(count, -1))
            self.ordinals.append(row_ordinals)
            self.valid_counts.append(torch.full(
                (count,),
                self.cells_per_row * self.channels * 3,
                dtype=torch.int32,
                device=values.device,
            ))
            self.significant.append(significant[position:stop])
            self.successor_masks.append(successor_masks[position:stop])
            self.buffered_row_count += count
            self._record_parents(row_ordinals)
            position = stop
            if (
                self.row_sink is not None
                and self.buffered_row_count == self.maximum_buffered_rows
            ):
                self._emit_page()

    def _child_mask(self, ordinal: int) -> int:
        if self.child is None:
            return 0
        return int(self.child.take_parent_masks(ordinal, 1)[0])

    def _rows(self) -> SparseCoefficientRows:
        width = 3 * self.channels * self.cells_per_row
        return SparseCoefficientRows(
            values=(
                torch.cat(tuple(self.values))
                if self.values
                else self.reference.new_empty(0, width)
            ),
            ordinals=(
                torch.cat(tuple(self.ordinals))
                if self.ordinals
                else torch.empty(
                    0, dtype=torch.int64, device=self.reference.device
                )
            ),
            valid_counts=(
                torch.cat(tuple(self.valid_counts))
                if self.valid_counts
                else torch.empty(
                    0, dtype=torch.int32, device=self.reference.device
                )
            ),
            significant=(
                torch.cat(tuple(self.significant))
                if self.significant
                else torch.empty(
                    0, dtype=torch.bool, device=self.reference.device
                )
            ),
            successor_masks=(
                torch.cat(tuple(self.successor_masks))
                if self.successor_masks
                else torch.empty(
                    0, dtype=torch.uint8, device=self.reference.device
                )
            ),
            capacity=self.capacity,
        )

    def _emit_page(self) -> None:
        self.row_sink(self.scale, self._rows())
        self.values.clear()
        self.ordinals.clear()
        self.valid_counts.clear()
        self.significant.clear()
        self.successor_masks.clear()
        self.buffered_row_count = 0

    def flush(self) -> None:
        if self.current_ordinal is None:
            return
        successor_mask = self._child_mask(self.current_ordinal)
        significant = self.current_values.abs().amax().gt(
            self.absolute_epsilon
        )
        if bool(significant) or successor_mask:
            self.values.append(self.current_values.reshape(1, -1))
            ordinal = torch.tensor(
                (self.current_ordinal,),
                dtype=torch.int64,
                device=self.reference.device,
            )
            self.ordinals.append(ordinal)
            self.valid_counts.append(torch.tensor(
                (self.current_valid_cells * self.channels * 3,),
                dtype=torch.int32,
                device=self.reference.device,
            ))
            self.significant.append(significant.reshape(1))
            self.successor_masks.append(torch.tensor(
                (successor_mask,),
                dtype=torch.uint8,
                device=self.reference.device,
            ))
            self.buffered_row_count += 1
            self._record_parents(ordinal)
            if (
                self.row_sink is not None
                and self.buffered_row_count >= self.maximum_buffered_rows
            ):
                self._emit_page()
        self.current_ordinal = None
        self.current_valid_cells = 0
        self.current_values = None

    def finish(self) -> SparseCoefficientRows:
        self.flush()
        if self.row_sink is None:
            return self._rows()
        if self.buffered_row_count:
            self._emit_page()
        width = 3 * self.channels * self.cells_per_row
        return SparseCoefficientRows(
            values=self.reference.new_empty(0, width),
            ordinals=torch.empty(
                0,
                dtype=torch.int64,
                device=self.reference.device,
            ),
            valid_counts=torch.empty(
                0,
                dtype=torch.int32,
                device=self.reference.device,
            ),
            significant=torch.empty(
                0,
                dtype=torch.bool,
                device=self.reference.device,
            ),
            successor_masks=torch.empty(
                0,
                dtype=torch.uint8,
                device=self.reference.device,
            ),
            capacity=self.capacity,
        )


def _analyze_tensor_node(
    pixels: torch.Tensor,
    *,
    scale: int,
    node_row: int,
    node_column: int,
    collectors: tuple[_DetailRowCollector | None, ...],
) -> torch.Tensor:
    del node_row, node_column
    return _analyze_tensor_nodes(
        pixels.unsqueeze(0),
        scale=scale,
        collectors=collectors,
    )[0]


def _analyze_tensor_nodes(
    pixels: torch.Tensor,
    *,
    scale: int,
    collectors: tuple[_DetailRowCollector | None, ...],
) -> torch.Tensor:
    """Analyze Morton-ordered equal-size roots in one bounded tensor batch."""

    current = pixels
    while current.shape[1] > 1:
        upper_left = current[:, 0::2, 0::2]
        upper_right = current[:, 0::2, 1::2]
        lower_left = current[:, 1::2, 0::2]
        lower_right = current[:, 1::2, 1::2]
        approximation, *details = _haar_combine(
            upper_left,
            upper_right,
            lower_left,
            lower_right,
        )
        grid = approximation.shape[1]
        collector_scale = scale + (grid - 1).bit_length()
        collector = collectors[collector_scale]
        flat_indices = _morton_square_flat_indices(
            grid,
            current.device,
        )
        collector.add_many(
            torch.stack(details, dim=3)
            .reshape(current.shape[0], grid * grid, 3, current.shape[-1])
            .index_select(1, flat_indices)
            .reshape(current.shape[0] * grid * grid, 3, current.shape[-1])
        )
        current = approximation
    return current[:, 0, 0]


@lru_cache(maxsize=None)
def _morton_square_coordinates(size: int) -> tuple[tuple[int, int], ...]:
    return tuple(
        sorted(
            (
                (row, column)
                for row in range(size)
                for column in range(size)
            ),
            key=lambda coordinate: rectangular_morton_rank(
                coordinate[0],
                coordinate[1],
                size,
                size,
            ),
        )
    )


_MORTON_FLAT_INDEX_CACHE: dict[
    tuple[int, str, int | None], torch.Tensor
] = {}


def _morton_square_flat_indices(
    size: int,
    device: torch.device,
) -> torch.Tensor:
    """Cache one tile-bounded Morton permutation on its execution device."""

    key = (size, device.type, device.index)
    indices = _MORTON_FLAT_INDEX_CACHE.get(key)
    if indices is None:
        indices = torch.tensor(
            tuple(
                row * size + column
                for row, column in _morton_square_coordinates(size)
            ),
            dtype=torch.int64,
            device=device,
        )
        _MORTON_FLAT_INDEX_CACHE[key] = indices
    return indices


def _analyze_source_node(
    sample_region: SampleRegion,
    constant_region: ConstantRegion | None,
    *,
    top: int,
    left: int,
    size: int,
    scale: int,
    node_row: int,
    node_column: int,
    collectors: tuple[_DetailRowCollector | None, ...],
    maximum_sample_buffer_pixels: int,
) -> torch.Tensor:
    if constant_region is not None:
        constant = constant_region(top, left, size)
        if constant is not None:
            return constant * size
    if size * size <= maximum_sample_buffer_pixels:
        return _analyze_tensor_node(
            sample_region(top, left, size, size),
            scale=scale,
            node_row=node_row,
            node_column=node_column,
            collectors=collectors,
        )
    half = size // 2
    children = (
        _analyze_source_node(
            sample_region,
            constant_region,
            top=top + row * half,
            left=left + column * half,
            size=half,
            scale=scale + 1,
            node_row=node_row * 2 + row,
            node_column=node_column * 2 + column,
            collectors=collectors,
            maximum_sample_buffer_pixels=maximum_sample_buffer_pixels,
        )
        for row, column in ((0, 0), (0, 1), (1, 0), (1, 1))
    )
    approximation, *details = _haar_combine(*tuple(children))
    collectors[scale].add(
        node_row,
        node_column,
        tuple(details),
    )
    return approximation


def _relink_in_memory_scales(
    scales: tuple[SparseCoefficientRows, ...],
) -> tuple[SparseCoefficientRows, ...]:
    linked = list(scales)
    linked[-1] = replace(
        linked[-1],
        successor_masks=torch.zeros_like(linked[-1].successor_masks),
    )
    for parent_scale in reversed(range(len(linked) - 1)):
        parent = linked[parent_scale]
        children = linked[parent_scale + 1].ordinals
        if parent_scale == 0:
            parent_ordinals = children
            bits = torch.ones_like(children)
        else:
            parent_ordinals = children.bitwise_right_shift(2)
            slots = children.bitwise_and(3)
            bits = torch.ones_like(slots) << slots
        positions = torch.searchsorted(parent.ordinals, parent_ordinals)
        matched = positions.lt(parent.row_count)
        clamped = positions.clamp(max=max(parent.row_count - 1, 0))
        matched &= parent.ordinals.index_select(0, clamped).eq(parent_ordinals)
        masks = torch.zeros(
            parent.row_count,
            dtype=torch.int64,
            device=parent.ordinals.device,
        ).index_add(0, clamped[matched], bits[matched])
        linked[parent_scale] = replace(
            parent,
            successor_masks=masks.to(torch.uint8),
        )
    return tuple(linked)


def streaming_field_rms(
    sample_region: SampleRegion,
    *,
    height: int,
    width: int,
    maximum_sample_buffer_pixels: int,
) -> torch.Tensor:
    """Measure field RMS with a bounded raster input buffer."""

    if maximum_sample_buffer_pixels <= 0:
        raise ValueError("sample buffer pixel budget must be positive")
    tile_side = max(1, math.isqrt(maximum_sample_buffer_pixels))
    square_sum = None
    scalar_count = 0
    for top in range(0, height, tile_side):
        tile_height = min(tile_side, height - top)
        for left in range(0, width, tile_side):
            tile_width = min(tile_side, width - left)
            values = sample_region(top, left, tile_height, tile_width)
            value = values.float().square().sum()
            square_sum = value if square_sum is None else square_sum + value
            scalar_count += values.numel()
    return (square_sum / scalar_count).sqrt()


def _analyze_batched_source_roots(
    sample_region: SampleRegion,
    *,
    coarse_height: int,
    coarse_width: int,
    block_size: int,
    collectors: tuple[_DetailRowCollector | None, ...],
    maximum_sample_buffer_pixels: int,
) :
    """Analyze multiple complete transform roots per bounded source request."""

    maximum_blocks_per_side = max(
        1,
        math.isqrt(maximum_sample_buffer_pixels) // block_size,
    )
    tile_blocks = 1 << (maximum_blocks_per_side.bit_length() - 1)
    tile_rows = -(-coarse_height // tile_blocks)
    tile_columns = -(-coarse_width // tile_blocks)
    for tile_row, tile_column in _rectangular_morton_coordinates(
        tile_rows,
        tile_columns,
    ):
        root_top = tile_row * tile_blocks
        root_left = tile_column * tile_blocks
        root_height = min(tile_blocks, coarse_height - root_top)
        root_width = min(tile_blocks, coarse_width - root_left)
        pixels = sample_region(
            root_top * block_size,
            root_left * block_size,
            root_height * block_size,
            root_width * block_size,
        )
        spatial_blocks = (
            pixels.view(
                root_height,
                block_size,
                root_width,
                block_size,
                pixels.shape[-1],
            )
            .permute(0, 2, 1, 3, 4)
            .reshape(
                root_height * root_width,
                block_size,
                block_size,
                pixels.shape[-1],
            )
        )
        local_coordinates = tuple(
            _rectangular_morton_coordinates(root_height, root_width)
        )
        spatial_indices = torch.tensor(
            tuple(
                row * root_width + column
                for row, column in local_coordinates
            ),
            dtype=torch.int64,
            device=pixels.device,
        )
        values = _analyze_tensor_nodes(
            spatial_blocks.index_select(0, spatial_indices),
            scale=1,
            collectors=collectors,
        )
        yield from (
            (
                root_top + row,
                root_left + column,
                value,
            )
            for (row, column), value in zip(
                local_coordinates,
                values,
                strict=True,
            )
        )


def analyze_sparse_haar_multilod(
    sample_region: SampleRegion,
    *,
    layout: CoefficientLayout,
    relative_epsilon: float,
    cells_per_row: int,
    maximum_sample_buffer_pixels: int,
    source_parameters: object = None,
    document_rms: torch.Tensor | None = None,
    constant_region: ConstantRegion | None = None,
    row_sink: SparseScaleRowSink | None = None,
    maximum_buffered_rows: int = 256,
) -> SparseMultiLODDocument:
    """Analyze one field without a dense coefficient or validity tensor.

    The source is revisited as needed. At most
    ``maximum_sample_buffer_pixels`` raster values are resident, while retained
    coefficient storage is proportional to the ancestor-closed epsilon tree.
    A procedural ``constant_region`` oracle can skip an arbitrarily large
    constant subtree without visiting its leaves.
    """

    if maximum_sample_buffer_pixels <= 0 or maximum_buffered_rows <= 0:
        raise ValueError("sparse raster tile and row-page budgets must be positive")
    if layout.height <= 0 or layout.width <= 0:
        raise ValueError("sparse raster dimensions must be positive")
    divisor = 1 << layout.levels
    if layout.height % divisor or layout.width % divisor:
        raise ValueError("sparse Haar geometry must be divisible by its depth")

    rms = (
        streaming_field_rms(
            sample_region,
            height=layout.height,
            width=layout.width,
            maximum_sample_buffer_pixels=maximum_sample_buffer_pixels,
        )
        if document_rms is None
        else document_rms
    )
    reference = sample_region(0, 0, 1, 1)[0, 0]
    block_size = 1 << layout.levels
    coarse_height = layout.height // block_size
    coarse_width = layout.width // block_size
    collectors: list[_DetailRowCollector | None] = [None] * (
        layout.levels + 1
    )
    child = None
    for scale in reversed(range(1, layout.levels + 1)):
        scale_height = coarse_height << (scale - 1)
        scale_width = coarse_width << (scale - 1)
        collector = _DetailRowCollector(
            height=scale_height,
            width=scale_width,
            channels=layout.channels,
            cells_per_row=cells_per_row,
            absolute_epsilon=float(rms) * relative_epsilon,
            scale=scale,
            child=child,
            reference=reference,
            row_sink=row_sink,
            maximum_buffered_rows=maximum_buffered_rows,
            maximum_pending_parent_masks=max(
                maximum_buffered_rows,
                -(-maximum_sample_buffer_pixels // cells_per_row),
            ),
            track_direct_rows=row_sink is None and scale == 1,
        )
        collectors[scale] = collector
        child = collector

    if (
        constant_region is None
        and block_size * block_size <= maximum_sample_buffer_pixels
    ):
        approximation_cells = _analyze_batched_source_roots(
            sample_region,
            coarse_height=coarse_height,
            coarse_width=coarse_width,
            block_size=block_size,
            collectors=tuple(collectors),
            maximum_sample_buffer_pixels=maximum_sample_buffer_pixels,
        )
    else:
        approximation_cells = (
            (
                row,
                column,
                _analyze_source_node(
                    sample_region,
                    constant_region,
                    top=row * block_size,
                    left=column * block_size,
                    size=block_size,
                    scale=1,
                    node_row=row,
                    node_column=column,
                    collectors=tuple(collectors),
                    maximum_sample_buffer_pixels=(
                        maximum_sample_buffer_pixels
                    ),
                ),
            )
            for row, column in _rectangular_morton_coordinates(
                coarse_height,
                coarse_width,
            )
        )

    approximation_values = []
    approximation_ordinals = []
    approximation_valid_counts = []
    approximation_successors: list[torch.Tensor] = []
    current_ordinal = None
    current_values = None
    current_valid_cells = 0
    root_detail_collector = collectors[1]
    approximation_squared_sum = reference.new_zeros((), dtype=torch.float32)
    approximation_scalar_count = 0
    approximation_capacity = -(
        -(coarse_height * coarse_width) // cells_per_row
    )

    def emit_approximation_page() -> None:
        if row_sink is None or not approximation_values:
            return
        count = len(approximation_values)
        row_sink(0, SparseCoefficientRows(
            values=torch.stack(tuple(approximation_values)),
            ordinals=torch.tensor(
                approximation_ordinals,
                dtype=torch.int64,
                device=reference.device,
            ),
            valid_counts=torch.tensor(
                approximation_valid_counts,
                dtype=torch.int32,
                device=reference.device,
            ),
            significant=torch.ones(
                count,
                dtype=torch.bool,
                device=reference.device,
            ),
            # Store finalization derives these links from adjacent sparse
            # scale pages; no tree-sized link state is retained in memory.
            successor_masks=torch.zeros(
                count,
                dtype=torch.uint8,
                device=reference.device,
            ),
            capacity=approximation_capacity,
        ))
        approximation_values.clear()
        approximation_ordinals.clear()
        approximation_valid_counts.clear()
        approximation_successors.clear()

    def flush_approximation() -> None:
        nonlocal current_ordinal, current_values, current_valid_cells
        nonlocal approximation_squared_sum, approximation_scalar_count
        if current_ordinal is None:
            return
        valid_width = current_valid_cells * layout.channels
        approximation_squared_sum.add_(
            current_values[:, :current_valid_cells].float().square().sum()
        )
        approximation_scalar_count += valid_width
        approximation_values.append(current_values.reshape(-1))
        approximation_ordinals.append(current_ordinal)
        approximation_valid_counts.append(valid_width)
        approximation_successors.append(
            (
                root_detail_collector.consume_direct_row(current_ordinal)
                if root_detail_collector.direct_row_ordinals is not None
                else torch.zeros(
                    (), dtype=torch.bool, device=reference.device
                )
            ).to(torch.uint8).reshape(1)
        )
        if (
            row_sink is not None
            and len(approximation_values) >= maximum_buffered_rows
        ):
            emit_approximation_page()
        current_ordinal = None
        current_values = None
        current_valid_cells = 0

    for row, column, value in approximation_cells:
        rank = rectangular_morton_rank(
            row,
            column,
            coarse_height,
            coarse_width,
        )
        ordinal, cell = divmod(rank, cells_per_row)
        if current_ordinal != ordinal:
            flush_approximation()
            current_ordinal = ordinal
            current_values = reference.new_zeros(
                layout.channels,
                cells_per_row,
            )
        current_values[:, cell] = value
        current_valid_cells = max(current_valid_cells, cell + 1)
        if cell + 1 == cells_per_row:
            flush_approximation()
    flush_approximation()

    # ``approximation_cells`` is deliberately lazy so the coarse grid is
    # never retained as a Python list.  Its iteration above performs the
    # detail analysis; collectors can only be finalized afterwards.
    detail_rows: list[SparseCoefficientRows | None] = [None] * (
        layout.levels + 1
    )
    for scale in reversed(range(1, layout.levels + 1)):
        detail_rows[scale] = collectors[scale].finish()

    if row_sink is not None:
        emit_approximation_page()

    approximation = SparseCoefficientRows(
        values=(
            torch.stack(tuple(approximation_values))
            if approximation_values
            else reference.new_empty(0, layout.channels * cells_per_row)
        ),
        ordinals=torch.tensor(
            approximation_ordinals,
            dtype=torch.int64,
            device=reference.device,
        ),
        valid_counts=torch.tensor(
            approximation_valid_counts,
            dtype=torch.int32,
            device=reference.device,
        ),
        significant=torch.ones(
            len(approximation_ordinals),
            dtype=torch.bool,
            device=reference.device,
        ),
        successor_masks=(
            torch.cat(tuple(approximation_successors))
            if approximation_successors
            else torch.empty(
                0, dtype=torch.uint8, device=reference.device
            )
        ),
        capacity=approximation_capacity,
    )
    scales = (approximation, *tuple(detail_rows[1:]))
    retained_scales = (
        scales
        if row_sink is not None
        else _relink_in_memory_scales(scales)
    )
    squared_sums = torch.cat((
        approximation_squared_sum[None],
        torch.stack(tuple(
            collectors[scale].full_squared_sum
            for scale in range(1, layout.levels + 1)
        )),
    ))
    valid_counts = torch.cat((
        torch.tensor(
            (approximation_scalar_count,),
            dtype=torch.int64,
            device=reference.device,
        ),
        torch.tensor(
            tuple(
                collectors[scale].full_valid_scalar_count
                for scale in range(1, layout.levels + 1)
            ),
            dtype=torch.int64,
            device=reference.device,
        ),
    ))
    return SparseMultiLODDocument(
        layout=layout,
        scales=retained_scales,
        ground_truth_scale_squared_sums=squared_sums,
        ground_truth_scale_valid_counts=valid_counts,
        document_rms=rms,
        relative_epsilon=relative_epsilon,
        source_parameters=source_parameters,
    )


def analyze_sparse_haar_multilod_to_store(
    sample_region: SampleRegion,
    destination: Path,
    *,
    layout: CoefficientLayout,
    relative_epsilon: float,
    cells_per_row: int,
    maximum_sample_buffer_pixels: int,
    maximum_buffered_rows: int,
    source_parameters: object = None,
    document_rms: torch.Tensor | None = None,
    constant_region: ConstantRegion | None = None,
) -> Path:
    """Coefficientify to indexed pages with storage bounded by one sparse page."""

    rms = (
        streaming_field_rms(
            sample_region,
            height=layout.height,
            width=layout.width,
            maximum_sample_buffer_pixels=maximum_sample_buffer_pixels,
        )
        if document_rms is None
        else document_rms
    )
    writer = SparseCoefficientStoreWriter(
        destination,
        layout=layout,
        document_rms=float(rms),
        relative_epsilon=relative_epsilon,
        source_parameters=source_parameters,
        maximum_page_rows=maximum_buffered_rows,
    )
    document = analyze_sparse_haar_multilod(
        sample_region,
        layout=layout,
        relative_epsilon=relative_epsilon,
        cells_per_row=cells_per_row,
        maximum_sample_buffer_pixels=maximum_sample_buffer_pixels,
        source_parameters=source_parameters,
        document_rms=rms,
        constant_region=constant_region,
        row_sink=writer.append_scale_rows,
        maximum_buffered_rows=maximum_buffered_rows,
    )
    writer.append_scale_rows(0, document.scales[0])
    for scale, rows in enumerate(document.scales[1:], start=1):
        writer.append_scale_rows(scale, rows)
    writer.set_scale_statistics(
        document.ground_truth_scale_squared_sums,
        document.ground_truth_scale_valid_counts,
    )
    return writer.finalize()


__all__ = [
    "ConstantRegion",
    "SampleRegion",
    "analyze_sparse_haar_multilod",
    "analyze_sparse_haar_multilod_to_store",
    "rectangular_morton_rank",
    "streaming_field_rms",
]
