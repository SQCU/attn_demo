"""Scale-major Morton patch preparation for the continuous spectral tokenizer.

The source coefficient hierarchy remains authoritative. This module performs
the paper's patchification: every scale contributes the same number of spatial
positions, corresponding horizontal/vertical/diagonal detail patches are
concatenated, and positions inside each scale are serialized in Morton order.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math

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


@dataclass(frozen=True)
class SpectralPatchFraming:
    """Public geometry for one packed scale-major token sequence."""

    document_offsets: torch.Tensor
    positions: torch.Tensor
    scale_sequence_indices: tuple[torch.Tensor, ...]
    scale_patch_grids: tuple[tuple[tuple[int, int], ...], ...]
    layouts: tuple[CoefficientLayout, ...]
    source_parameters: tuple[object, ...]
    tokens_per_scale: tuple[int, ...]


@dataclass(frozen=True)
class PackedSpectralPatches:
    """Scale-separated raw patches plus their common sequence framing."""

    scale_values: tuple[torch.Tensor, ...]
    framing: SpectralPatchFraming

    @property
    def patch_dimensions(self) -> tuple[int, ...]:
        return tuple(values.shape[-1] for values in self.scale_values)

    @property
    def token_count(self) -> int:
        return int(self.framing.document_offsets[-1])


def _token_grid(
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
    return row_major.index_select(0, order)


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


def prepare_spectral_patches(
    coefficients: CoefficientBatch,
    *,
    tokens_per_scale: int | Sequence[int],
) -> PackedSpectralPatches:
    """Patchify every coefficient scale with equal Morton-ordered positions."""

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
    document_offsets = [0]

    for document_index in range(coefficients.document_count):
        document = coefficients.document(document_index)
        bands = unpack_subbands(document.bricks, document.layout)
        scale_planes = ((bands.approx,), *bands.details)
        document_start = document_offsets[-1]
        for scale, planes in enumerate(scale_planes):
            height, width = planes[0].shape[-2:]
            token_grid = _token_grid(
                height,
                width,
                scale_token_counts[scale],
            )
            values_by_scale[scale].append(
                torch.cat(
                    tuple(
                        _patch_plane(plane, token_grid)
                        for plane in planes
                    ),
                    dim=-1,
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
    return PackedSpectralPatches(
        scale_values=tuple(
            torch.cat(tuple(scale_values))
            for scale_values in values_by_scale
        ),
        framing=SpectralPatchFraming(
            document_offsets=offsets,
            positions=positions,
            scale_sequence_indices=tuple(
                torch.cat(tuple(indices))
                for indices in sequence_indices_by_scale
            ),
            scale_patch_grids=tuple(
                tuple(grids) for grids in grids_by_scale
            ),
            layouts=coefficients.layouts,
            source_parameters=coefficients.source_parameters,
            tokens_per_scale=scale_token_counts,
        ),
    )


def reconstruct_spectral_patches(
    scale_values: tuple[torch.Tensor, ...],
    framing: SpectralPatchFraming,
) -> CoefficientBatch:
    """Unpatch decoder rows into the original coefficient hierarchy."""

    documents = []
    scale_token_counts = framing.tokens_per_scale
    for document_index, layout in enumerate(framing.layouts):
        approximation_tokens = scale_token_counts[0]
        scale_start = document_index * approximation_tokens
        approximation_patches = scale_values[0][
            scale_start : scale_start + approximation_tokens
        ]
        approximation_shape = (
            layout.height // (2**layout.levels),
            layout.width // (2**layout.levels),
        )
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
            detail_patches = scale_values[scale][
                scale_start : scale_start + scale_tokens
            ]
            orientation_width = detail_patches.shape[-1] // 3
            detail_shape = (
                layout.height // (2 ** (layout.levels - scale + 1)),
                layout.width // (2 ** (layout.levels - scale + 1)),
            )
            details.append(
                tuple(
                    _unpatch_plane(
                        detail_patches[
                            :,
                            orientation * orientation_width
                            : (orientation + 1) * orientation_width,
                        ],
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
                source_parameters=framing.source_parameters[document_index],
            )
        )
    return pack_documents(tuple(documents))


__all__ = [
    "PackedSpectralPatches",
    "SpectralPatchFraming",
    "prepare_spectral_patches",
    "reconstruct_spectral_patches",
]
