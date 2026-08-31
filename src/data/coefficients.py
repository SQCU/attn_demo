"""Typed storage for packed coarse-to-fine Morton coefficient documents."""

import math
from typing import NamedTuple

import torch

from src.data.cdf97 import PackedSubbands


# ── Dataset-format-v1 archival cell order (quarantined) ─────────────────
#
# CONSOLIDATION (2026-08-28): these private functions are the byte layout of
# the pre-existing packed-brick dataset artifacts
# (data/dragon_fields_haar_multiaspect_262144 and siblings). They are the
# absorbed remains of the deleted fixed-2-D `src/data/morton.py` and exist
# ONLY so already-published artifact bytes keep their meaning. They are not
# an ordering: nothing may import them, and the model-side refinement /
# serialization order is exclusively `src.data.header.plane_morton_order`
# (the declared-schedule order — identical to this layout on square
# power-of-two planes, intentionally not consulted for storage). A future
# artifact rebuild under the schedule order retires this block with the old
# dataset identity.


def _format_v1_bounded_extent(
    limit: int,
    start: torch.Tensor,
    span: int,
) -> torch.Tensor:
    return (limit - start).clamp(min=0, max=span)


def _format_v1_rectangular_ranks(
    height: int,
    width: int,
    level_count: int,
    device: torch.device | str | None,
) -> torch.Tensor:
    point_count = height * width
    plane_indices = torch.arange(
        point_count,
        dtype=torch.int64,
        device=device,
    )
    rows = torch.div(plane_indices, width, rounding_mode="floor")
    columns = plane_indices.remainder(width)
    ranks = torch.zeros_like(plane_indices)
    for bit in reversed(range(level_count)):
        half = 1 << bit
        parent_shift = bit + 1
        row_base = (rows >> parent_shift) << parent_shift
        column_base = (columns >> parent_shift) << parent_shift
        upper_rows = _format_v1_bounded_extent(height, row_base, half)
        lower_rows = _format_v1_bounded_extent(height, row_base + half, half)
        left_columns = _format_v1_bounded_extent(width, column_base, half)
        right_columns = _format_v1_bounded_extent(
            width,
            column_base + half,
            half,
        )
        child = (((rows >> bit) & 1) << 1) | ((columns >> bit) & 1)
        ranks = ranks + upper_rows * left_columns * (child > 0).to(torch.int64)
        ranks = ranks + upper_rows * right_columns * (child > 1).to(torch.int64)
        ranks = ranks + lower_rows * left_columns * (child > 2).to(torch.int64)
    return ranks


def _format_v1_plane_order(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inverse = _format_v1_rectangular_ranks(
        height,
        width,
        (max(height, width) - 1).bit_length(),
        device,
    )
    plane_indices = torch.arange(
        inverse.shape[0],
        dtype=torch.int64,
        device=inverse.device,
    )
    order = torch.empty_like(inverse)
    order.scatter_(0, inverse, plane_indices)
    return order, inverse


def _format_v1_complete_4x4_tile_inverse(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    return _format_v1_rectangular_ranks(
        height // 4,
        width // 4,
        (torch.iinfo(torch.int64).bits - 1) // 2,
        device,
    )


class CoefficientLayout(NamedTuple):
    """Public geometry required to interpret one coefficient document.

    ``height`` and ``width`` describe the sampled continuous field and the
    critically sampled coefficient count. They do not type ``bricks`` as a
    raster: the physical axis is Morton rank in a packed Mallat plane.
    Every brick is cell-major: cells are contiguous and each cell retains its
    complete channel vector.
    """

    height: int
    width: int
    channels: int
    levels: int
    cells_per_brick: int
    transform: str

    @property
    def coefficient_count(self) -> int:
        return self.height * self.width

    @property
    def brick_count(self) -> int:
        return -(-self.coefficient_count // self.cells_per_brick)

    @property
    def brick_width(self) -> int:
        return self.channels * self.cells_per_brick


class CoefficientSubbands(NamedTuple):
    """One dense separable coefficient hierarchy in coarse-to-fine order."""

    levels: int
    shape: tuple[int, int]
    approx: torch.Tensor
    details: tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ...,
    ]
    normalized: bool


def _coefficient_level_shapes(
    height: int,
    width: int,
    levels: int,
) -> tuple[tuple[int, int], ...]:
    """Shapes entering each separable level, ordered fine to coarse."""

    shapes = []
    for _ in range(levels):
        shapes.append((height, width))
        height, width = (height + 1) // 2, (width + 1) // 2
    return tuple(shapes)


def coefficient_band_slices(
    height: int,
    width: int,
    levels: int,
) -> dict[object, tuple[slice, slice]]:
    """Map coarse-first coefficient-band names to dense Mallat slices."""

    shapes = _coefficient_level_shapes(height, width, levels)
    slices: dict[object, tuple[slice, slice]] = {}
    for level in range(levels):
        fine_height, fine_width = shapes[levels - 1 - level]
        coarse_height = (fine_height + 1) // 2
        coarse_width = (fine_width + 1) // 2
        slices[("lh", level)] = (
            slice(0, coarse_height),
            slice(coarse_width, fine_width),
        )
        slices[("hl", level)] = (
            slice(coarse_height, fine_height),
            slice(0, coarse_width),
        )
        slices[("hh", level)] = (
            slice(coarse_height, fine_height),
            slice(coarse_width, fine_width),
        )
    coarsest_height, coarsest_width = shapes[-1]
    slices["approx"] = (
        slice(0, (coarsest_height + 1) // 2),
        slice(0, (coarsest_width + 1) // 2),
    )
    return slices


def _coefficient_subbands_to_mallat(
    bands: CoefficientSubbands,
) -> torch.Tensor:
    """Pack one coarse-first subband hierarchy into its dense Mallat plane."""

    plane = bands.approx
    for lh, hl, hh in bands.details:
        plane = torch.cat(
            (
                torch.cat((plane, lh), dim=-1),
                torch.cat((hl, hh), dim=-1),
            ),
            dim=-2,
        )
    return plane


def _coefficient_subbands_from_mallat(
    plane: torch.Tensor,
    levels: int = 1,
    normalized: bool = True,
    shape: tuple[int, int] | None = None,
) -> CoefficientSubbands:
    """Recover the coarse-first subband view of one dense Mallat plane."""

    height, width = (
        (int(plane.size(-2)), int(plane.size(-1)))
        if shape is None
        else shape
    )
    slices = coefficient_band_slices(height, width, levels)
    details = tuple(
        tuple(
            plane[
                ...,
                slices[(name, level)][0],
                slices[(name, level)][1],
            ]
            for name in ("lh", "hl", "hh")
        )
        for level in range(levels)
    )
    approximation_rows, approximation_columns = slices["approx"]
    return CoefficientSubbands(
        levels=levels,
        shape=(height, width),
        approx=plane[..., approximation_rows, approximation_columns],
        details=details,
        normalized=normalized,
    )


class CoefficientDocument(NamedTuple):
    """One model-ready coefficient document."""

    bricks: torch.Tensor
    layout: CoefficientLayout
    source_parameters: object


class CoefficientGeometry(NamedTuple):
    """Public framing required to decode packed coefficient documents.

    The geometry contains no sampled field values and no source parameters.
    It is therefore the complete non-token input admitted at the decoder
    boundary.
    """

    document_offsets: torch.Tensor
    document_block_counts: tuple[int, ...]
    layouts: tuple[CoefficientLayout, ...]
    layout_coordinates: torch.Tensor

    @property
    def document_count(self) -> int:
        return len(self.layouts)

    @property
    def brick_count(self) -> int:
        return sum(self.document_block_counts)

    def materialize(self, bricks: torch.Tensor) -> "CoefficientBatch":
        return CoefficientBatch(
            bricks=bricks,
            geometry=self,
            source_parameters=(None,) * self.document_count,
        )


class CoefficientBatch(NamedTuple):
    """A heterogeneous training pack with no padded document axis.

    ``bricks`` is one pack-high-water scalar slab for full or prefix Morton
    coefficient documents.  Each document occupies only its compact
    cell-major ``layout.brick_width`` prefix; the remaining columns are
    storage and never alter document geometry or token count.
    ``document_offsets`` names their half-open spans exactly as ``cu_seqlens``
    does for packed attention.  Resolution and aspect ratio therefore change
    only an individual span's length; they never determine which documents may
    share an optimization batch.

    ``layouts`` declares the original field while ``document_block_counts``
    declares how much of its Morton stream is present. Local Morton rank is
    ``brick_index - document_offsets[document]``. It is
    deliberately not stored as a second per-brick tensor.
    """

    bricks: torch.Tensor
    geometry: CoefficientGeometry
    source_parameters: tuple[object, ...]

    @property
    def document_count(self) -> int:
        return self.geometry.document_count

    @property
    def document_offsets(self) -> torch.Tensor:
        return self.geometry.document_offsets

    @property
    def layouts(self) -> tuple[CoefficientLayout, ...]:
        return self.geometry.layouts

    @property
    def layout_coordinates(self) -> torch.Tensor:
        return self.geometry.layout_coordinates

    def document(self, index: int) -> CoefficientDocument:
        start = sum(self.geometry.document_block_counts[:index])
        layout = self.layouts[index]
        stop = start + self.geometry.document_block_counts[index]
        return CoefficientDocument(
            bricks=self.bricks[start:stop, : layout.brick_width],
            layout=layout,
            source_parameters=self.source_parameters[index],
        )

    def slice(self, start: int, stop: int) -> "CoefficientBatch":
        return pack_documents(
            tuple(self.document(index) for index in range(start, stop))
        )


class EncoderCoefficientStream(NamedTuple):
    """Causal Morton prefixes explored by the encoder.

    ``document_offsets`` delimit only prefix rows presented to the encoder.
    Complete decoder geometry remains outside this type. Increasing a field's
    declared resolution therefore changes only shared layout coordinates after
    the configured context maximum has been reached.
    """

    bricks: torch.Tensor
    document_offsets: torch.Tensor
    layout_coordinates: torch.Tensor
    explored_block_counts: tuple[int, ...]

    @property
    def document_count(self) -> int:
        return len(self.explored_block_counts)


class EncoderCoefficientExecution(NamedTuple):
    """Fixed flat storage for one packed ragged encoder context.

    Live Morton-prefix rows remain gaplessly concatenated at the beginning of
    ``bricks``. ``document_offsets`` delimit those live rows exactly. The
    remaining global suffix is zero execution storage and belongs to no
    document; document membership and legality are defined only by attention
    mask geometry derived from the offsets.
    """

    bricks: torch.Tensor
    document_offsets: torch.Tensor
    layout_coordinates: torch.Tensor

    @property
    def document_count(self) -> int:
        return self.document_offsets.shape[0] - 1


def coefficient_geometry(
    layouts: tuple[CoefficientLayout, ...],
    *,
    device: torch.device | str,
    document_block_counts: tuple[int, ...] | None = None,
) -> CoefficientGeometry:
    """Build public geometry for full or Morton-prefix documents."""

    counts = (
        tuple(layout.brick_count for layout in layouts)
        if document_block_counts is None
        else document_block_counts
    )
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    return CoefficientGeometry(
        document_offsets=torch.tensor(
            offsets,
            dtype=torch.int32,
            device=device,
        ),
        document_block_counts=counts,
        layouts=layouts,
        layout_coordinates=torch.tensor(
            tuple(
                (
                    math.log2(layout.height),
                    math.log2(layout.width),
                    math.log2(layout.channels),
                    float(layout.levels),
                    math.log2(layout.cells_per_brick),
                )
                for layout in layouts
            ),
            dtype=torch.float32,
            device=device,
        ),
    )


def pack_documents(
    documents: tuple[CoefficientDocument, ...],
) -> CoefficientBatch:
    """Concatenate unrelated document lengths into one packed training unit."""

    device = documents[0].bricks.device
    layouts = tuple(document.layout for document in documents)
    counts = tuple(document.bricks.shape[0] for document in documents)
    maximum_width = max(layout.brick_width for layout in layouts)
    total_rows = sum(counts)
    bricks = documents[0].bricks.new_zeros(total_rows, maximum_width)
    row_start = 0
    for document, count, layout in zip(documents, counts, layouts):
        bricks[
            row_start : row_start + count,
            : layout.brick_width,
        ].copy_(document.bricks[:, : layout.brick_width])
        row_start += count
    return CoefficientBatch(
        bricks=bricks,
        geometry=coefficient_geometry(
            layouts,
            device=device,
            document_block_counts=counts,
        ),
        source_parameters=tuple(
            document.source_parameters for document in documents
        ),
    )


def pack_bricks(
    bricks: torch.Tensor,
    layouts: tuple[CoefficientLayout, ...],
    source_parameters: tuple[object, ...],
) -> CoefficientBatch:
    """Frame an already packed heterogeneous coefficient sequence."""

    maximum_width = max(layout.brick_width for layout in layouts)
    compact_rows = []
    row_start = 0
    for layout in layouts:
        row_stop = row_start + layout.brick_count
        compact_rows.append(
            CoefficientDocument(
                bricks=bricks[row_start:row_stop, : layout.brick_width],
                layout=layout,
                source_parameters=source_parameters[len(compact_rows)],
            )
        )
        row_start = row_stop
    packed = pack_documents(tuple(compact_rows))
    return CoefficientBatch(
        bricks=packed.bricks[:, :maximum_width],
        geometry=packed.geometry,
        source_parameters=packed.source_parameters,
    )


def pack_packed_subbands(
    bands: PackedSubbands,
    layouts: tuple[CoefficientLayout, ...],
) -> torch.Tensor:
    """Assemble flat Mallat planes and permute only complete Morton tiles."""

    sources = [bands.approx.values]
    sources.extend(
        plane.values
        for detail in bands.details
        for plane in detail
    )
    device = bands.approx.values.device
    band_names: tuple[object, ...] = (
        "approx",
        *(
            (name, level)
            for level in range(bands.levels)
            for name in ("lh", "hl", "hh")
        ),
    )
    source_offsets = [0 for _ in sources]
    packed_documents = []
    for document, layout in enumerate(layouts):
        plane = bands.approx.values.new_empty(
            layout.coefficient_count,
            layout.channels,
        )
        for band, band_name in enumerate(band_names):
            slices = coefficient_band_slices(
                layout.height,
                layout.width,
                layout.levels,
            )[band_name]
            row_count = slices[0].stop - slices[0].start
            column_count = slices[1].stop - slices[1].start
            count = row_count * column_count
            source = sources[band][
                source_offsets[band] : source_offsets[band] + count
            ]
            source_offsets[band] += count
            destination = torch.as_strided(
                plane,
                size=(row_count, column_count, layout.channels),
                stride=(
                    layout.width * layout.channels,
                    layout.channels,
                    1,
                ),
                storage_offset=(
                    (
                        slices[0].start * layout.width
                        + slices[1].start
                    )
                    * layout.channels
                ),
            )
            destination.copy_(
                source.view(
                    row_count,
                    column_count,
                    layout.channels,
                )
            )

        tile_height = layout.height // 4
        tile_width = layout.width // 4
        morton_local_tiles = (
            plane.view(
                tile_height,
                2,
                2,
                tile_width,
                2,
                2,
                layout.channels,
            )
            .permute(0, 3, 1, 4, 2, 5, 6)
            .reshape(-1, 16, layout.channels)
        )
        morton_tiles = torch.empty_like(morton_local_tiles)
        morton_tiles.index_copy_(
            0,
            _format_v1_complete_4x4_tile_inverse(
                layout.height,
                layout.width,
                device,
            ),
            morton_local_tiles,
        )
        packed_documents.append(
            _pack_morton_tile_scalars(morton_tiles, layout)
        )
    maximum_width = max(layout.brick_width for layout in layouts)
    total_rows = sum(values.shape[0] for values in packed_documents)
    packed = bands.approx.values.new_zeros(total_rows, maximum_width)
    row_start = 0
    for values, layout in zip(packed_documents, layouts):
        row_stop = row_start + values.shape[0]
        packed[row_start:row_stop, : layout.brick_width].copy_(values)
        row_start = row_stop
    return packed


def pack_encoder_morton_prefixes(
    coefficients: CoefficientBatch,
    maximum_blocks: int,
    context_fraction: float = 1.0,
) -> EncoderCoefficientStream:
    """Pack a bounded fraction of leading Morton blocks per document.

    Selection is value-blind and strictly prefix-causal. No suffix block is
    embedded, routed, padded, or materialized in the encoder stream.
    """

    prefixes = []
    explored_counts = []
    stream_offsets = [0]
    source_offset = 0
    for document in range(coefficients.document_count):
        available_count = coefficients.geometry.document_block_counts[
            document
        ]
        explored_count = min(
            maximum_blocks,
            max(1, math.ceil(available_count * context_fraction)),
        )
        prefixes.append(
            coefficients.bricks[
                source_offset : source_offset + explored_count
            ]
        )
        explored_counts.append(explored_count)
        stream_offsets.append(stream_offsets[-1] + explored_count)
        source_offset += available_count
    return EncoderCoefficientStream(
        bricks=torch.cat(tuple(prefixes)),
        document_offsets=torch.tensor(
            stream_offsets,
            dtype=torch.int32,
            device=coefficients.bricks.device,
        ),
        layout_coordinates=coefficients.layout_coordinates,
        explored_block_counts=tuple(explored_counts),
    )


def pack_coefficient_morton_prefixes(
    coefficients: CoefficientBatch,
    maximum_blocks: int,
    context_fraction: float = 1.0,
) -> CoefficientBatch:
    """Type the value-blind streamed Morton prefixes as reconstruction truth."""

    stream = pack_encoder_morton_prefixes(
        coefficients,
        maximum_blocks,
        context_fraction,
    )
    return CoefficientBatch(
        bricks=stream.bricks,
        geometry=coefficient_geometry(
            coefficients.layouts,
            device=coefficients.bricks.device,
            document_block_counts=stream.explored_block_counts,
        ),
        source_parameters=coefficients.source_parameters,
    )


def pack_coefficient_prefix_counts(
    coefficients: CoefficientBatch,
    block_counts: tuple[int, ...],
) -> CoefficientBatch:
    """Select caller-declared leading Morton block counts without resampling."""

    return pack_documents(
        tuple(
            CoefficientDocument(
                bricks=coefficients.document(index).bricks[: int(count)],
                layout=coefficients.layouts[index],
                source_parameters=coefficients.source_parameters[index],
            )
            for index, count in enumerate(block_counts)
        )
    )


def encoder_coefficient_execution(
    coefficients: CoefficientBatch,
    maximum_blocks: int,
    execution_capacity: int,
    context_fraction: float = 1.0,
) -> EncoderCoefficientExecution:
    """Place one gapless ragged Morton prefix in fixed global storage."""

    stream = pack_encoder_morton_prefixes(
        coefficients,
        maximum_blocks,
        context_fraction,
    )
    suffix = stream.bricks.new_zeros(
        execution_capacity - stream.bricks.shape[0],
        stream.bricks.shape[1],
    )
    return EncoderCoefficientExecution(
        bricks=torch.cat((stream.bricks, suffix)),
        document_offsets=stream.document_offsets,
        layout_coordinates=stream.layout_coordinates,
    )


def encoder_coefficient_training(
    coefficients: CoefficientBatch,
    maximum_blocks: int,
    execution_capacity: int,
    context_fraction: float = 1.0,
) -> tuple[CoefficientBatch, EncoderCoefficientExecution]:
    """Use the same streamed Morton document as input and reconstruction truth."""

    target = pack_coefficient_morton_prefixes(
        coefficients,
        maximum_blocks,
        context_fraction,
    )
    stream = pack_encoder_morton_prefixes(target, maximum_blocks)
    suffix = stream.bricks.new_zeros(
        execution_capacity - stream.bricks.shape[0],
        stream.bricks.shape[1],
    )
    execution = EncoderCoefficientExecution(
        bricks=torch.cat((stream.bricks, suffix)),
        document_offsets=stream.document_offsets,
        layout_coordinates=stream.layout_coordinates,
    )
    return target, execution


def pack_subbands(
    bands: CoefficientSubbands,
    layout: CoefficientLayout,
) -> torch.Tensor:
    """Pack CDF 9/7 subbands into Morton-ranked coefficient bricks."""

    plane = _coefficient_subbands_to_mallat(bands)
    lead = plane.shape[:-3]
    order, _ = _format_v1_plane_order(
        layout.height,
        layout.width,
        plane.device,
    )
    sequence = plane.reshape(
        *lead,
        layout.channels,
        layout.coefficient_count,
    )[..., order]
    padded_count = layout.brick_count * layout.cells_per_brick
    padding = padded_count - layout.coefficient_count
    if padding:
        sequence = torch.cat(
            (
                sequence,
                sequence.new_zeros(*lead, layout.channels, padding),
            ),
            dim=-1,
        )
    cells = sequence.reshape(
        *lead,
        layout.channels,
        layout.brick_count,
        layout.cells_per_brick,
    ).movedim(-3, -1)
    return _pack_brick_scalars(cells, layout)


def unpack_subbands(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> CoefficientSubbands:
    """Recover the basis-neutral subband view without synthesizing a field."""

    lead = bricks.shape[:-2]
    _, inverse = _format_v1_plane_order(
        layout.height,
        layout.width,
        bricks.device,
    )
    cells = _unpack_brick_scalars(bricks, layout)
    sequence = cells.movedim(-1, -3).reshape(
        *lead,
        layout.channels,
        layout.brick_count * layout.cells_per_brick,
    )
    plane = sequence[..., : layout.coefficient_count][..., inverse].reshape(
        *lead,
        layout.channels,
        layout.height,
        layout.width,
    )
    return _coefficient_subbands_from_mallat(
        plane,
        layout.levels,
        shape=(layout.height, layout.width),
    )


def _pack_morton_tile_scalars(
    cells: torch.Tensor,
    layout: CoefficientLayout,
) -> torch.Tensor:
    """Flatten one cell-major `[brick, cell, channel]` tensor."""

    return cells.reshape(-1, layout.brick_width)


def _pack_brick_scalars(
    cells: torch.Tensor,
    layout: CoefficientLayout,
) -> torch.Tensor:
    """Flatten packed cell-major `[brick, cell, channel]` values."""

    return cells.reshape(
        *cells.shape[:-3],
        layout.brick_count,
        layout.brick_width,
    )


def _unpack_brick_scalars(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> torch.Tensor:
    """Recover packed cell-major `[brick, cell, channel]` values."""

    lead = bricks.shape[:-2]
    return bricks.reshape(
        *lead,
        layout.brick_count,
        layout.cells_per_brick,
        layout.channels,
    )
