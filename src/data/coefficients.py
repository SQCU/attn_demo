"""Source-side storage for the archived packed Haar coefficient format."""

from typing import NamedTuple

import torch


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


def _format_v1_plane_inverse(
    height: int,
    width: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Recover archived cell rank for every dense Mallat-plane position."""

    return _format_v1_rectangular_ranks(
        height,
        width,
        (max(height, width) - 1).bit_length(),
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
    """One document in the source-owned packed-brick archive format."""

    bricks: torch.Tensor
    layout: CoefficientLayout
    source_parameters: object


class CoefficientGeometry(NamedTuple):
    """Source-side framing required to decode packed archive documents."""

    document_offsets: torch.Tensor
    document_block_counts: tuple[int, ...]
    layouts: tuple[CoefficientLayout, ...]

    @property
    def document_count(self) -> int:
        return len(self.layouts)

    @property
    def brick_count(self) -> int:
        return sum(self.document_block_counts)


class CoefficientBatch(NamedTuple):
    """A heterogeneous source archive pack with no padded document axis.

    ``bricks`` is one pack-high-water scalar slab of archived Haar coefficient
    documents. Each document occupies only its compact
    cell-major ``layout.brick_width`` prefix; the remaining columns are
    physical source storage and never alter document geometry.

    ``layouts`` declares the original field while ``document_block_counts``
    declares the archived brick span. This carrier is unpacked and lowered to
    ``PackedBasisRows`` before model execution; it is not a model API.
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

    def document(self, index: int) -> CoefficientDocument:
        start = sum(self.geometry.document_block_counts[:index])
        layout = self.layouts[index]
        stop = start + self.geometry.document_block_counts[index]
        return CoefficientDocument(
            bricks=self.bricks[start:stop, : layout.brick_width],
            layout=layout,
            source_parameters=self.source_parameters[index],
        )


def unpack_subbands(
    bricks: torch.Tensor,
    layout: CoefficientLayout,
) -> CoefficientSubbands:
    """Recover the basis-neutral subband view without synthesizing a field."""

    lead = bricks.shape[:-2]
    inverse = _format_v1_plane_inverse(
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
