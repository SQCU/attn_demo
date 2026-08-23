"""Scale-major Morton patch preparation for the continuous spectral tokenizer.

The source coefficient hierarchy remains authoritative.  The historical grid
mode retains the paper's equal-position patchification.  Morton-chunk mode
instead fixes vector width and lets every document contribute its own ragged
number of scale-local positions, which removes the equal-area requirement and
makes coarse-token cost an experimental quantity.
"""

from collections.abc import Sequence
from functools import lru_cache
import math
from typing import NamedTuple

import torch

from .coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientLayout,
    pack_documents,
    pack_subbands,
    unpack_subbands,
)
from .morton import plane_order
import wavelets


class SpectralPatchFraming(NamedTuple):
    """Public geometry for one packed scale-major token sequence."""

    document_offsets: torch.Tensor
    positions: torch.Tensor
    scale_sequence_indices: tuple[torch.Tensor, ...]
    scale_patch_grids: tuple[tuple[tuple[int, int], ...], ...]
    layouts: tuple[CoefficientLayout, ...]
    source_parameters: tuple[object, ...]
    tokens_per_scale: tuple[int, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]
    scale_valid_counts: tuple[torch.Tensor, ...]
    scale_storage_widths: tuple[int, ...]
    scale_document_ids: tuple[torch.Tensor, ...]
    scale_ids: tuple[torch.Tensor, ...]
    coefficient_layout_geometry: torch.Tensor
    source_to_sequence: torch.Tensor
    scale_offsets: torch.Tensor
    logical_row_count: torch.Tensor
    physical_row_width: int
    cells_per_patch: tuple[int, ...]
    patchification: str

    @property
    def scale_valid_coefficients(self) -> tuple[torch.Tensor, ...]:
        """Compatibility spelling for compact cell-major scalar terminals."""

        return self.scale_valid_counts

    @property
    def scale_validity(self) -> tuple[torch.Tensor, ...]:
        """Materialize prefix support only at a consumer boundary."""

        return tuple(
            torch.arange(width, device=counts.device)[None, :]
            < counts[:, None]
            for width, counts in zip(
                self.scale_storage_widths,
                self.scale_valid_counts,
            )
        )


class SpectralDecoderGeometry(NamedTuple):
    """Coefficient output geometry reconstructed from literal metadata.

    Unlike :class:`SpectralPatchFraming`, this type contains neither source
    provenance nor reconstruction-target validity. It is the geometry a
    bitstream-only decoder can derive after exact metadata RVQ decoding.
    ``positions`` are gapless public sequence ordinals rather than maximum-
    capacity Morton addresses.
    """

    document_offsets: torch.Tensor
    positions: torch.Tensor
    scale_sequence_indices: tuple[torch.Tensor, ...]
    scale_patch_grids: tuple[tuple[tuple[int, int], ...], ...]
    layouts: tuple[CoefficientLayout, ...]
    tokens_per_scale: tuple[int, ...]
    scale_document_offsets: tuple[torch.Tensor, ...]
    scale_valid_counts: tuple[torch.Tensor, ...]
    scale_document_ids: tuple[torch.Tensor, ...]
    scale_ids: tuple[torch.Tensor, ...]
    coefficient_layout_geometry: torch.Tensor
    source_to_sequence: torch.Tensor
    scale_offsets: torch.Tensor
    logical_row_count: torch.Tensor
    scale_storage_widths: tuple[int, ...]
    physical_row_width: int
    cells_per_patch: tuple[int, ...]
    patchification: str


class PackedSpectralPatches(NamedTuple):
    """Scale-separated raw patches plus their common sequence framing."""

    scale_values: tuple[torch.Tensor, ...]
    framing: SpectralPatchFraming

    @property
    def patch_dimensions(self) -> tuple[int, ...]:
        return tuple(values.shape[-1] for values in self.scale_values)

    @property
    def token_count(self) -> int:
        return int(self.framing.document_offsets[-1])


def coefficient_layout_geometry(
    layouts: tuple[CoefficientLayout, ...],
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Emit literal per-document geometry used by channel-lane operators."""

    return torch.tensor(
        tuple(
            (
                layout.height,
                layout.width,
                layout.levels,
                layout.cells_per_brick,
                layout.channels,
            )
            for layout in layouts
        ),
        dtype=torch.int64,
        device=device,
    )


def _pack_high_water_scale_rows(
    rows: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Use one scale-local scalar capacity without changing compact prefixes."""

    width = max(values.shape[-1] for values in rows)
    total = sum(values.shape[0] for values in rows)
    packed = rows[0].new_zeros(total, width)
    start = 0
    for values in rows:
        stop = start + values.shape[0]
        packed[start:stop, : values.shape[-1]].copy_(values)
        start = stop
    return packed


def _scale_document_ids(
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Expand packed scale-document offsets into one row owner per token."""

    return torch.repeat_interleave(
        torch.arange(
            offsets.shape[0] - 1,
            dtype=torch.int64,
            device=offsets.device,
        ),
        offsets.diff().to(torch.int64),
    )


def spectral_token_grid(
    height: int,
    width: int,
    tokens_per_scale: int,
) -> tuple[int, int]:
    candidates = tuple(
        (rows, tokens_per_scale // rows)
        for rows in range(1, tokens_per_scale + 1)
        if (
            tokens_per_scale % rows == 0
            and height % rows == 0
            and width % (tokens_per_scale // rows) == 0
        )
    )
    target_aspect = width / height
    return min(
        candidates,
        key=lambda grid: abs(
            math.log((grid[1] / grid[0]) / target_aspect)
        ),
    )


def coefficient_scale_shapes(
    layout: CoefficientLayout,
) -> tuple[tuple[int, int], ...]:
    """Return approximation/detail plane shapes in serialization order."""

    slices = wavelets.band_slices(
        layout.height,
        layout.width,
        layout.levels,
    )
    return (
        _slice_shape(slices["approx"]),
        *(
            _slice_shape(slices[("lh", level)])
            for level in range(layout.levels)
        ),
    )


def spectral_patch_row_counts(
    layout: CoefficientLayout,
    *,
    tokens_per_scale: tuple[int, ...],
    cells_per_patch: tuple[int, ...] | None,
) -> tuple[int, ...]:
    """Derive each ragged scale span from layout and patch serialization."""

    if cells_per_patch is None:
        return tokens_per_scale
    return tuple(
        -(-(height * width) // patch_cells)
        for (height, width), patch_cells in zip(
            coefficient_scale_shapes(layout),
            cells_per_patch,
        )
    )


def spectral_patch_grids(
    layout: CoefficientLayout,
    *,
    tokens_per_scale: tuple[int, ...],
    cells_per_patch: tuple[int, ...] | None,
) -> tuple[tuple[int, int], ...]:
    """Derive grid geometry; Morton chunks deliberately have no dense grid."""

    if cells_per_patch is not None:
        return ((0, 0),) * (layout.levels + 1)
    return tuple(
        spectral_token_grid(height, width, tokens)
        for (height, width), tokens in zip(
            coefficient_scale_shapes(layout),
            tokens_per_scale,
        )
    )


def _patch_plane(
    plane: torch.Tensor,
    token_grid: tuple[int, int],
) -> torch.Tensor:
    channels, height, width = plane.shape
    token_rows, token_columns = token_grid
    patch_height = height // token_rows
    patch_width = width // token_columns
    row_major = (
        plane.reshape(
            channels,
            token_rows,
            patch_height,
            token_columns,
            patch_width,
        )
        .permute(1, 3, 0, 2, 4)
        .reshape(token_rows * token_columns, -1)
    )
    order, _ = plane_order(
        token_rows,
        token_columns,
        plane.device,
    )
    patches = row_major.index_select(0, order)
    return patches.reshape(
        patches.shape[0],
        channels,
        patch_height,
        patch_width,
    ).permute(0, 2, 3, 1).reshape(patches.shape[0], -1)


def _patch_planes(
    planes: tuple[torch.Tensor, ...],
    token_grid: tuple[int, int],
) -> torch.Tensor:
    """Emit approximation `[cell, channel]` or detail `[cell, orientation, channel]`."""

    patches = tuple(
        _patch_plane(plane, token_grid)
        for plane in planes
    )
    channels = planes[0].shape[0]
    patch_cells = patches[0].shape[-1] // channels
    return torch.stack(
        tuple(
            values.reshape(values.shape[0], patch_cells, channels)
            for values in patches
        ),
        dim=2,
    ).reshape(patches[0].shape[0], -1)


def _unpatch_plane(
    patches: torch.Tensor,
    shape: tuple[int, int],
    channels: int,
    token_grid: tuple[int, int],
) -> torch.Tensor:
    height, width = shape
    token_rows, token_columns = token_grid
    patch_height = height // token_rows
    patch_width = width // token_columns
    patches = patches.reshape(
        patches.shape[0],
        patch_height,
        patch_width,
        channels,
    ).permute(0, 3, 1, 2).reshape(patches.shape[0], -1)
    _, inverse = plane_order(
        token_rows,
        token_columns,
        patches.device,
    )
    row_major = patches.index_select(0, inverse)
    return (
        row_major.reshape(
            token_rows,
            token_columns,
            channels,
            patch_height,
            patch_width,
        )
        .permute(2, 0, 3, 1, 4)
        .reshape(channels, height, width)
    )


def _detail_patch_orientation(
    patches: torch.Tensor,
    orientation: int,
    channels: int,
) -> torch.Tensor:
    """Select one detail orientation while retaining cell-major order."""

    patch_cells = patches.shape[-1] // (3 * channels)
    return patches.reshape(
        patches.shape[0],
        patch_cells,
        3,
        channels,
    )[:, :, orientation, :].reshape(patches.shape[0], -1)


def prepare_spectral_patches(
    coefficients: CoefficientBatch,
    *,
    tokens_per_scale: int | Sequence[int],
    cells_per_patch: Sequence[int] | None = None,
) -> PackedSpectralPatches:
    """Patchify every coefficient scale with equal Morton-ordered positions."""

    if cells_per_patch is not None:
        return prepare_spectral_morton_chunks(
            coefficients,
            maximum_tokens_per_scale=tokens_per_scale,
            cells_per_patch=cells_per_patch,
        )

    scale_count = coefficients.layouts[0].levels + 1
    scale_token_counts = (
        (int(tokens_per_scale),) * scale_count
        if isinstance(tokens_per_scale, int)
        else tuple(int(value) for value in tokens_per_scale)
    )
    scale_offsets = tuple(
        sum(scale_token_counts[:scale]) for scale in range(scale_count)
    )
    sequence_length = sum(scale_token_counts)
    values_by_scale: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    grids_by_scale: list[list[tuple[int, int]]] = [
        [] for _ in range(scale_count)
    ]
    sequence_indices_by_scale: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    scale_document_offsets = [[0] for _ in range(scale_count)]
    scale_valid_counts: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    document_offsets = [0]

    for document_index in range(coefficients.document_count):
        document = coefficients.document(document_index)
        bands = unpack_subbands(document.bricks, document.layout)
        scale_planes = ((bands.approx,), *bands.details)
        document_start = document_offsets[-1]
        for scale, planes in enumerate(scale_planes):
            height, width = planes[0].shape[-2:]
            token_grid = spectral_token_grid(
                height,
                width,
                scale_token_counts[scale],
            )
            values_by_scale[scale].append(
                _patch_planes(
                    tuple(planes),
                    token_grid,
                )
            )
            grids_by_scale[scale].append(token_grid)
            sequence_indices_by_scale[scale].append(
                torch.arange(
                    document_start + scale_offsets[scale],
                    document_start
                    + scale_offsets[scale]
                    + scale_token_counts[scale],
                    dtype=torch.int64,
                    device=coefficients.bricks.device,
                )
            )
            scale_document_offsets[scale].append(
                scale_document_offsets[scale][-1]
                + scale_token_counts[scale]
            )
            scale_valid_counts[scale].append(
                torch.full(
                    (scale_token_counts[scale],),
                    values_by_scale[scale][-1].shape[-1],
                    dtype=torch.int32,
                    device=coefficients.bricks.device,
                )
            )
        document_offsets.append(
            document_start + sequence_length
        )

    offsets = torch.tensor(
        document_offsets,
        dtype=torch.int32,
        device=coefficients.bricks.device,
    )
    positions = torch.cat(
        tuple(
            torch.arange(
                sequence_length,
                dtype=torch.int64,
                device=coefficients.bricks.device,
            )
            for _ in range(coefficients.document_count)
        )
    )
    packed_scale_values = tuple(
        _pack_high_water_scale_rows(scale_values)
        for scale_values in values_by_scale
    )
    packed_scale_offsets = tuple(
        torch.tensor(
            offsets,
            dtype=torch.int32,
            device=coefficients.bricks.device,
        )
        for offsets in scale_document_offsets
    )
    packed_valid_counts = tuple(
        torch.cat(tuple(counts))
        for counts in scale_valid_counts
    )
    packed_sequence_indices = tuple(
        torch.cat(tuple(indices))
        for indices in sequence_indices_by_scale
    )
    source_scale_offsets = torch.tensor(
        [
            0,
            *(
                sum(values.shape[0] for values in packed_scale_values[: scale + 1])
                for scale in range(scale_count)
            ),
        ],
        dtype=torch.int64,
        device=coefficients.bricks.device,
    )
    return PackedSpectralPatches(
        scale_values=packed_scale_values,
        framing=SpectralPatchFraming(
            document_offsets=offsets,
            positions=positions,
            scale_sequence_indices=packed_sequence_indices,
            scale_patch_grids=tuple(
                tuple(grids) for grids in grids_by_scale
            ),
            layouts=coefficients.layouts,
            source_parameters=coefficients.source_parameters,
            tokens_per_scale=scale_token_counts,
            scale_document_offsets=packed_scale_offsets,
            scale_valid_counts=packed_valid_counts,
            scale_storage_widths=tuple(
                values.shape[-1] for values in packed_scale_values
            ),
            scale_document_ids=tuple(
                _scale_document_ids(offsets)
                for offsets in packed_scale_offsets
            ),
            scale_ids=tuple(
                torch.full(
                    (values.shape[0],),
                    scale,
                    dtype=torch.int64,
                    device=values.device,
                )
                for scale, values in enumerate(packed_scale_values)
            ),
            coefficient_layout_geometry=coefficient_layout_geometry(
                coefficients.layouts,
                device=coefficients.bricks.device,
            ),
            source_to_sequence=torch.cat(packed_sequence_indices),
            scale_offsets=source_scale_offsets,
            logical_row_count=source_scale_offsets[-1],
            physical_row_width=max(
                values.shape[-1] for values in packed_scale_values
            ),
            cells_per_patch=(0,) * scale_count,
            patchification="rectangular_grid",
        ),
    )


def _chunk_planes(
    planes: tuple[torch.Tensor, ...],
    cells_per_patch: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    channels = planes[0].shape[0]
    cell_counts = tuple(
        int(plane.shape[-2] * plane.shape[-1]) for plane in planes
    )
    token_count = max(
        -(-cell_count // cells_per_patch)
        for cell_count in cell_counts
    )
    padded_cells = token_count * cells_per_patch
    chunks = []
    validity = []
    valid_coefficients = torch.zeros(
        token_count,
        dtype=torch.int32,
        device=planes[0].device,
    )
    token_starts = torch.arange(
        token_count,
        dtype=torch.int32,
        device=planes[0].device,
    ) * cells_per_patch
    for plane, cell_count in zip(planes, cell_counts):
        height, width = plane.shape[-2:]
        order, _ = plane_order(height, width, plane.device)
        sequence = plane.reshape(channels, cell_count).index_select(
            -1,
            order,
        )
        padding = padded_cells - cell_count
        if padding:
            sequence = torch.cat(
                (
                    sequence,
                    sequence.new_zeros(channels, padding),
                ),
                dim=-1,
            )
        chunks.append(
            sequence.reshape(
                channels,
                token_count,
                cells_per_patch,
            )
            .movedim(1, 0)
            .reshape(token_count, channels * cells_per_patch)
        )
        valid_cells = (
            cell_count - token_starts
        ).clamp(min=0, max=cells_per_patch)
        valid_coefficients = valid_coefficients + valid_cells * channels
        cell_ordinals = torch.arange(
            cells_per_patch,
            dtype=torch.int32,
            device=planes[0].device,
        )
        validity.append(
            (
                cell_ordinals[None, :] < valid_cells[:, None]
            )[:, None, :]
            .expand(token_count, channels, cells_per_patch)
            .reshape(token_count, channels * cells_per_patch)
        )
    orientations = len(planes)
    return (
        torch.stack(
            tuple(
                values.reshape(token_count, channels, cells_per_patch)
                for values in chunks
            ),
            dim=3,
        ).permute(0, 2, 3, 1).reshape(token_count, -1),
        valid_coefficients,
        torch.stack(
            tuple(
                values.reshape(token_count, channels, cells_per_patch)
                for values in validity
            ),
            dim=3,
        ).permute(0, 2, 3, 1).reshape(
            token_count,
            cells_per_patch * orientations * channels,
        ),
    )


def _empty_morton_scale_rows(
    coefficients: CoefficientBatch,
    scale: int,
    cells_per_patch: tuple[int, ...],
) -> torch.Tensor:
    """Type an absent ragged scale without allocating a document row."""

    orientations = 1 if scale == 0 else 3
    return coefficients.bricks.new_empty(
        (
            0,
            max(layout.channels for layout in coefficients.layouts)
            * cells_per_patch[scale]
            * orientations,
        )
    )


def prepare_spectral_morton_chunks_reference(
    coefficients: CoefficientBatch,
    *,
    maximum_tokens_per_scale: int | Sequence[int],
    cells_per_patch: Sequence[int],
) -> PackedSpectralPatches:
    """Pack fixed-width Morton chunks into ragged scale-major documents.

    Patch vector width is a model property while the number of patch rows is a
    document property.  Resolution and aspect ratio therefore vary without a
    padded batch axis or a shape-conditioned parameter matrix.
    """

    maximum_counts = (
        (int(maximum_tokens_per_scale),)
        * max(layout.levels + 1 for layout in coefficients.layouts)
        if isinstance(maximum_tokens_per_scale, int)
        else tuple(int(value) for value in maximum_tokens_per_scale)
    )
    scale_count = len(maximum_counts)
    chunk_cells = tuple(int(value) for value in cells_per_patch)
    maximum_scale_offsets = tuple(
        sum(maximum_counts[:scale]) for scale in range(scale_count)
    )
    values_by_scale: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    valid_by_scale: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    validity_by_scale: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    indices_by_scale: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    scale_offsets = [[0] for _ in range(scale_count)]
    positions = []
    document_offsets = [0]

    for document_index in range(coefficients.document_count):
        document = coefficients.document(document_index)
        bands = unpack_subbands(document.bricks, document.layout)
        scale_planes = ((bands.approx,), *bands.details)
        document_positions = []
        document_start = document_offsets[-1]
        local_start = 0
        for scale, planes in enumerate(scale_planes):
            chunks, valid, validity = _chunk_planes(
                tuple(planes),
                chunk_cells[scale],
            )
            count = chunks.shape[0]
            values_by_scale[scale].append(chunks)
            valid_by_scale[scale].append(valid)
            validity_by_scale[scale].append(validity)
            indices_by_scale[scale].append(
                torch.arange(
                    document_start + local_start,
                    document_start + local_start + count,
                    dtype=torch.int64,
                    device=coefficients.bricks.device,
                )
            )
            document_positions.append(
                torch.arange(
                    maximum_scale_offsets[scale],
                    maximum_scale_offsets[scale] + count,
                    dtype=torch.int64,
                    device=coefficients.bricks.device,
                )
            )
            scale_offsets[scale].append(
                scale_offsets[scale][-1] + count
            )
            local_start += count
        for scale in range(len(scale_planes), scale_count):
            scale_offsets[scale].append(scale_offsets[scale][-1])
        positions.append(torch.cat(tuple(document_positions)))
        document_offsets.append(document_start + local_start)

    live_positions = torch.cat(tuple(positions))
    active_scale_count = max(
        layout.levels + 1 for layout in coefficients.layouts
    )
    execution_capacity = coefficients.document_count * sum(
        maximum_counts[:active_scale_count]
    )
    execution_positions = torch.cat(
        (
            live_positions,
            live_positions.new_zeros(
                execution_capacity - live_positions.shape[0]
            ),
        )
    )
    packed_scale_values = tuple(
        (
            _pack_high_water_scale_rows(values)
            if values
            else _empty_morton_scale_rows(
                coefficients,
                scale,
                chunk_cells,
            )
        )
        for scale, values in enumerate(values_by_scale)
    )
    packed_scale_offsets = tuple(
        torch.tensor(
            offsets,
            dtype=torch.int32,
            device=coefficients.bricks.device,
        )
        for offsets in scale_offsets
    )
    packed_valid_counts = tuple(
        (
            torch.cat(tuple(valid))
            if valid
            else torch.empty(
                0,
                dtype=torch.int32,
                device=coefficients.bricks.device,
            )
        )
        for valid in valid_by_scale
    )
    packed_sequence_indices = tuple(
        (
            torch.cat(tuple(indices))
            if indices
            else torch.empty(
                0,
                dtype=torch.int64,
                device=coefficients.bricks.device,
            )
        )
        for indices in indices_by_scale
    )
    source_scale_offsets = torch.tensor(
        [
            0,
            *(
                sum(values.shape[0] for values in packed_scale_values[: scale + 1])
                for scale in range(scale_count)
            ),
        ],
        dtype=torch.int64,
        device=coefficients.bricks.device,
    )
    return PackedSpectralPatches(
        scale_values=packed_scale_values,
        framing=SpectralPatchFraming(
            document_offsets=torch.tensor(
                document_offsets,
                dtype=torch.int32,
                device=coefficients.bricks.device,
            ),
            positions=execution_positions,
            scale_sequence_indices=packed_sequence_indices,
            scale_patch_grids=tuple(
                tuple((0, 0) for _ in range(coefficients.document_count))
                for _ in range(scale_count)
            ),
            layouts=coefficients.layouts,
            source_parameters=coefficients.source_parameters,
            tokens_per_scale=maximum_counts,
            scale_document_offsets=packed_scale_offsets,
            scale_valid_counts=packed_valid_counts,
            scale_storage_widths=tuple(
                values.shape[-1] for values in packed_scale_values
            ),
            scale_document_ids=tuple(
                _scale_document_ids(offsets)
                for offsets in packed_scale_offsets
            ),
            scale_ids=tuple(
                torch.full(
                    (values.shape[0],),
                    scale,
                    dtype=torch.int64,
                    device=values.device,
                )
                for scale, values in enumerate(packed_scale_values)
            ),
            coefficient_layout_geometry=coefficient_layout_geometry(
                coefficients.layouts,
                device=coefficients.bricks.device,
            ),
            source_to_sequence=torch.cat(packed_sequence_indices),
            scale_offsets=source_scale_offsets,
            logical_row_count=source_scale_offsets[-1],
            physical_row_width=max(
                values.shape[-1] for values in packed_scale_values
            ),
            cells_per_patch=chunk_cells,
            patchification="morton_chunks",
        ),
    )


@lru_cache(maxsize=128)
def _spectral_morton_chunk_plan(
    height: int,
    width: int,
    channels: int,
    levels: int,
    cells_per_brick: int,
    transform: str,
    cells_per_patch: tuple[int, ...],
    device_type: str,
    device_index: int | None,
) -> tuple[
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
]:
    """Construct an exact gather plan for one coefficient document layout."""

    device = torch.device(device_type, device_index)
    layout = CoefficientLayout(
        height=height,
        width=width,
        channels=channels,
        levels=levels,
        cells_per_brick=cells_per_brick,
        transform=transform,
    )
    scalar_count = layout.brick_count * layout.brick_width
    ordinal_bricks = torch.arange(
        1,
        scalar_count + 1,
        dtype=torch.int64,
        device=device,
    ).view(layout.brick_count, layout.brick_width)
    bands = unpack_subbands(ordinal_bricks, layout)
    scale_planes = ((bands.approx,), *bands.details)
    plans = []
    valid_counts = []
    validity = []
    for planes, patch_cells in zip(scale_planes, cells_per_patch):
        chunks, valid, mask = _chunk_planes(
            tuple(planes),
            patch_cells,
        )
        plans.append(chunks.to(torch.int64))
        valid_counts.append(valid)
        validity.append(mask)
    return tuple(plans), tuple(valid_counts), tuple(validity)


def prepare_spectral_morton_chunks(
    coefficients: CoefficientBatch,
    *,
    maximum_tokens_per_scale: int | Sequence[int],
    cells_per_patch: Sequence[int],
) -> PackedSpectralPatches:
    """Gather scale-major Morton rows directly from packed coefficient spans."""

    maximum_counts = (
        (int(maximum_tokens_per_scale),)
        * max(layout.levels + 1 for layout in coefficients.layouts)
        if isinstance(maximum_tokens_per_scale, int)
        else tuple(int(value) for value in maximum_tokens_per_scale)
    )
    scale_count = len(maximum_counts)
    chunk_cells = tuple(int(value) for value in cells_per_patch)
    maximum_scale_offsets = tuple(
        sum(maximum_counts[:scale]) for scale in range(scale_count)
    )
    values_by_scale: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    valid_by_scale: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    validity_by_scale: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    indices_by_scale: list[list[torch.Tensor]] = [
        [] for _ in range(scale_count)
    ]
    scale_offsets = [[0] for _ in range(scale_count)]
    positions = []
    document_offsets = [0]
    device = coefficients.bricks.device

    for document_index in range(coefficients.document_count):
        document = coefficients.document(document_index)
        layout = document.layout
        plans, valid_counts, validity = _spectral_morton_chunk_plan(
            layout.height,
            layout.width,
            layout.channels,
            layout.levels,
            layout.cells_per_brick,
            layout.transform,
            chunk_cells,
            device.type,
            device.index,
        )
        flat = document.bricks.reshape(-1)
        padded_flat = torch.cat((flat.new_zeros(1), flat))
        document_positions = []
        document_start = document_offsets[-1]
        local_start = 0
        for scale, plan in enumerate(plans):
            chunks = padded_flat.index_select(0, plan.reshape(-1)).reshape(
                plan.shape
            )
            count = chunks.shape[0]
            values_by_scale[scale].append(chunks)
            valid_by_scale[scale].append(valid_counts[scale])
            validity_by_scale[scale].append(validity[scale])
            indices_by_scale[scale].append(
                torch.arange(
                    document_start + local_start,
                    document_start + local_start + count,
                    dtype=torch.int64,
                    device=device,
                )
            )
            document_positions.append(
                torch.arange(
                    maximum_scale_offsets[scale],
                    maximum_scale_offsets[scale] + count,
                    dtype=torch.int64,
                    device=device,
                )
            )
            scale_offsets[scale].append(scale_offsets[scale][-1] + count)
            local_start += count
        for scale in range(len(plans), scale_count):
            scale_offsets[scale].append(scale_offsets[scale][-1])
        positions.append(torch.cat(tuple(document_positions)))
        document_offsets.append(document_start + local_start)

    live_positions = torch.cat(tuple(positions))
    active_scale_count = max(
        layout.levels + 1 for layout in coefficients.layouts
    )
    execution_capacity = coefficients.document_count * sum(
        maximum_counts[:active_scale_count]
    )
    execution_positions = torch.cat(
        (
            live_positions,
            live_positions.new_zeros(
                execution_capacity - live_positions.shape[0]
            ),
        )
    )
    packed_scale_values = tuple(
        (
            _pack_high_water_scale_rows(values)
            if values
            else _empty_morton_scale_rows(
                coefficients,
                scale,
                chunk_cells,
            )
        )
        for scale, values in enumerate(values_by_scale)
    )
    packed_scale_offsets = tuple(
        torch.tensor(offsets, dtype=torch.int32, device=device)
        for offsets in scale_offsets
    )
    packed_valid_counts = tuple(
        (
            torch.cat(tuple(valid))
            if valid
            else torch.empty(0, dtype=torch.int32, device=device)
        )
        for valid in valid_by_scale
    )
    packed_sequence_indices = tuple(
        (
            torch.cat(tuple(indices))
            if indices
            else torch.empty(0, dtype=torch.int64, device=device)
        )
        for indices in indices_by_scale
    )
    source_scale_offsets = torch.tensor(
        [
            0,
            *(
                sum(values.shape[0] for values in packed_scale_values[: scale + 1])
                for scale in range(scale_count)
            ),
        ],
        dtype=torch.int64,
        device=device,
    )
    return PackedSpectralPatches(
        scale_values=packed_scale_values,
        framing=SpectralPatchFraming(
            document_offsets=torch.tensor(
                document_offsets,
                dtype=torch.int32,
                device=device,
            ),
            positions=execution_positions,
            scale_sequence_indices=packed_sequence_indices,
            scale_patch_grids=tuple(
                tuple((0, 0) for _ in range(coefficients.document_count))
                for _ in range(scale_count)
            ),
            layouts=coefficients.layouts,
            source_parameters=coefficients.source_parameters,
            tokens_per_scale=maximum_counts,
            scale_document_offsets=packed_scale_offsets,
            scale_valid_counts=packed_valid_counts,
            scale_storage_widths=tuple(
                values.shape[-1] for values in packed_scale_values
            ),
            scale_document_ids=tuple(
                _scale_document_ids(offsets)
                for offsets in packed_scale_offsets
            ),
            scale_ids=tuple(
                torch.full(
                    (values.shape[0],),
                    scale,
                    dtype=torch.int64,
                    device=values.device,
                )
                for scale, values in enumerate(packed_scale_values)
            ),
            coefficient_layout_geometry=coefficient_layout_geometry(
                coefficients.layouts,
                device=device,
            ),
            source_to_sequence=torch.cat(packed_sequence_indices),
            scale_offsets=source_scale_offsets,
            logical_row_count=source_scale_offsets[-1],
            physical_row_width=max(
                values.shape[-1] for values in packed_scale_values
            ),
            cells_per_patch=chunk_cells,
            patchification="morton_chunks",
        ),
    )


def _reconstruct_rectangular_spectral_patches(
    scale_values: tuple[torch.Tensor, ...],
    framing: SpectralPatchFraming | SpectralDecoderGeometry,
) -> CoefficientBatch:
    """Unpatch decoder rows into the original coefficient hierarchy."""

    documents = []
    scale_token_counts = framing.tokens_per_scale
    for document_index, layout in enumerate(framing.layouts):
        approximation_tokens = scale_token_counts[0]
        scale_start = document_index * approximation_tokens
        approximation_shape = (
            layout.height // (2**layout.levels),
            layout.width // (2**layout.levels),
        )
        approximation_patches = scale_values[0][
            scale_start : scale_start + approximation_tokens,
            : (
                approximation_shape[0]
                // framing.scale_patch_grids[0][document_index][0]
                * (
                    approximation_shape[1]
                    // framing.scale_patch_grids[0][document_index][1]
                )
                * layout.channels
            ),
        ]
        approximation = _unpatch_plane(
            approximation_patches,
            approximation_shape,
            layout.channels,
            framing.scale_patch_grids[0][document_index],
        )

        details = []
        for scale in range(1, layout.levels + 1):
            scale_tokens = scale_token_counts[scale]
            scale_start = document_index * scale_tokens
            detail_shape = (
                layout.height // (2 ** (layout.levels - scale + 1)),
                layout.width // (2 ** (layout.levels - scale + 1)),
            )
            detail_patches = scale_values[scale][
                scale_start : scale_start + scale_tokens,
                : (
                    detail_shape[0]
                    // framing.scale_patch_grids[scale][document_index][0]
                    * (
                        detail_shape[1]
                        // framing.scale_patch_grids[scale][document_index][1]
                    )
                    * 3
                    * layout.channels
                ),
            ]
            details.append(
                tuple(
                    _unpatch_plane(
                        _detail_patch_orientation(
                            detail_patches,
                            orientation,
                            layout.channels,
                        ),
                        detail_shape,
                        layout.channels,
                        framing.scale_patch_grids[scale][document_index],
                    )
                    for orientation in range(3)
                )
            )
        bands = wavelets.Subbands(
            levels=layout.levels,
            shape=(layout.height, layout.width),
            approx=approximation,
            details=tuple(details),
            normalized=True,
        )
        documents.append(
            CoefficientDocument(
                bricks=pack_subbands(bands, layout),
                layout=layout,
                source_parameters=(
                    framing.source_parameters[document_index]
                    if isinstance(framing, SpectralPatchFraming)
                    else None
                ),
            )
        )
    return pack_documents(tuple(documents))


def _unchunk_plane(
    patches: torch.Tensor,
    shape: tuple[int, int],
    channels: int,
    cells_per_patch: int,
) -> torch.Tensor:
    height, width = shape
    patches = patches.reshape(
        patches.shape[0],
        cells_per_patch,
        channels,
    ).permute(0, 2, 1).reshape(patches.shape[0], -1)
    cell_count = height * width
    sequence = (
        patches.reshape(patches.shape[0], channels, cells_per_patch)
        .movedim(0, 1)
        .reshape(channels, patches.shape[0] * cells_per_patch)[:, :cell_count]
    )
    sequence = torch.nn.functional.pad(
        sequence,
        (0, max(0, cell_count - sequence.shape[-1])),
    )
    _, inverse = plane_order(height, width, patches.device)
    return sequence.index_select(-1, inverse).reshape(
        channels,
        height,
        width,
    )


def _slice_shape(slices: tuple[slice, slice]) -> tuple[int, int]:
    return (
        int(slices[0].stop - slices[0].start),
        int(slices[1].stop - slices[1].start),
    )


def _reconstruct_spectral_morton_chunks(
    scale_values: tuple[torch.Tensor, ...],
    framing: SpectralPatchFraming | SpectralDecoderGeometry,
) -> CoefficientBatch:
    documents = []
    for document_index, layout in enumerate(framing.layouts):
        slices = wavelets.band_slices(
            layout.height,
            layout.width,
            layout.levels,
        )
        scale_bands = []
        for scale, values in enumerate(
            scale_values[: layout.levels + 1]
        ):
            start = int(
                framing.scale_document_offsets[scale][document_index]
            )
            stop = int(
                framing.scale_document_offsets[scale][document_index + 1]
            )
            patch_cells = framing.cells_per_patch[scale]
            patches = values[
                start:stop,
                : patch_cells * (1 if scale == 0 else 3) * layout.channels,
            ]
            if scale == 0:
                shape = _slice_shape(slices["approx"])
                scale_bands.append(
                    (
                        _unchunk_plane(
                            patches,
                            shape,
                            layout.channels,
                            patch_cells,
                        ),
                    )
                )
            else:
                level = scale - 1
                scale_bands.append(
                    tuple(
                        _unchunk_plane(
                            _detail_patch_orientation(
                                patches,
                                orientation,
                                layout.channels,
                            ),
                            _slice_shape(slices[(name, level)]),
                            layout.channels,
                            patch_cells,
                        )
                        for orientation, name in enumerate(
                            ("lh", "hl", "hh")
                        )
                    )
                )
        bands = wavelets.Subbands(
            levels=layout.levels,
            shape=(layout.height, layout.width),
            approx=scale_bands[0][0],
            details=tuple(scale_bands[1:]),
            normalized=True,
        )
        documents.append(
            CoefficientDocument(
                bricks=pack_subbands(bands, layout),
                layout=layout,
                source_parameters=(
                    framing.source_parameters[document_index]
                    if isinstance(framing, SpectralPatchFraming)
                    else None
                ),
            )
        )
    return pack_documents(tuple(documents))


def reconstruct_spectral_patches(
    scale_values: tuple[torch.Tensor, ...],
    framing: SpectralPatchFraming | SpectralDecoderGeometry,
) -> CoefficientBatch:
    """Invert the configured rectangular-grid or ragged-chunk patchifier."""

    return (
        _reconstruct_spectral_morton_chunks(scale_values, framing)
        if framing.patchification == "morton_chunks"
        else _reconstruct_rectangular_spectral_patches(
            scale_values,
            framing,
        )
    )


__all__ = [
    "coefficient_scale_shapes",
    "PackedSpectralPatches",
    "SpectralDecoderGeometry",
    "SpectralPatchFraming",
    "prepare_spectral_patches",
    "prepare_spectral_morton_chunks",
    "prepare_spectral_morton_chunks_reference",
    "reconstruct_spectral_patches",
    "spectral_patch_grids",
    "spectral_patch_row_counts",
    "spectral_token_grid",
]
