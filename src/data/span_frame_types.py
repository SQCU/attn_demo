"""Shared contract for the causal span-frame grammar.

This module freezes the types, header layout, table classes, and shared
transforms that the span-frame data-preparation modules build against,
per `docs/causal-span-frame-grammar.md`.  Everything here is source or
export side; nothing touches the model graph.  Bidirectional mixing is
permitted only inside parse/export blocks whose root span is at most
500ms (FORCED: user directive of 2026-08-20).

Times are integer microseconds (FORCED: exact time representation).
Content is single-channel in this build (FORCED: pilot stalk width).
"""

import math
from typing import NamedTuple

import torch

# FORCED: declared stable modality ordinals; identical content must
# always serialize identically.
MODALITY_IMAGE = 0
MODALITY_AUDIO = 1
MODALITY_VIDEO = 2

# FORCED: embedding-table classes per the grammar's statistics argument.
TABLE_METADATA = 0
TABLE_SPATIAL_APPROXIMATION = 1
TABLE_SPATIAL_DETAIL = 2
TABLE_TEMPORAL_DETAIL = 3
TABLE_AUDIO_APPROXIMATION = 4
TABLE_AUDIO_DETAIL = 5

# FORCED: ten-word integer span header layout.
HEADER_WORDS = 10
HEADER_MODALITY = 0
HEADER_PTS_MICROSECONDS = 1
HEADER_DURATION_MICROSECONDS = 2
HEADER_EXTENT_0 = 3
HEADER_EXTENT_1 = 4
HEADER_DEPTH = 5
HEADER_RATE = 6  # sample rate for audio; fps numerator for video.
HEADER_TEMPORAL_SCALE = 7  # 0 = temporal approximation / not applicable.
HEADER_TEMPORAL_ORDINAL = 8
HEADER_TABLE_CLASS = 9

# FORCED: user directive, root-cell cap on parse/export mixing.
MAX_ROOT_SPAN_MICROSECONDS = 500_000

# FORCED: orthonormal Haar normalization, matching src.data.haar.
ORTHONORMAL_SCALE = 1.0 / math.sqrt(2.0)


class SpanFrame(NamedTuple):
    """One contiguous [header][support][rows] frame of the causal stream.

    ``support`` holds one sorted int64 row-major cell-ordinal tensor per
    scale, ordered coarsest scale first, matching serialization order.
    ``rows`` holds the retained coefficient bricks concatenated in the
    same order, shape [total_retained, brick_width].  ``approximation``
    carries the always-retained approximation band for frames that own
    one, flattened row-major, shape [cells, 1]; empty tensor otherwise.
    """

    header: torch.Tensor
    support: tuple[torch.Tensor, ...]
    rows: torch.Tensor
    approximation: torch.Tensor


class Document(NamedTuple):
    """Canonically ordered span-frames of one presentation."""

    span_frames: tuple[SpanFrame, ...]


class SpanPack(NamedTuple):
    """Ragged concatenation of documents with document offsets."""

    span_frames: tuple[SpanFrame, ...]
    document_offsets: torch.Tensor


def make_header(
    modality: int,
    pts_microseconds: int,
    duration_microseconds: int,
    extent_0: int,
    extent_1: int,
    depth: int,
    rate: int,
    temporal_scale: int,
    temporal_ordinal: int,
    table_class: int,
) -> torch.Tensor:
    return torch.tensor(
        [
            modality,
            pts_microseconds,
            duration_microseconds,
            extent_0,
            extent_1,
            depth,
            rate,
            temporal_scale,
            temporal_ordinal,
            table_class,
        ],
        dtype=torch.int64,
    )


def haar2_level(field: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """One separable orthonormal Haar split of a [H, W] field."""

    low_rows = (field[0::2, :] + field[1::2, :]) * ORTHONORMAL_SCALE
    high_rows = (field[0::2, :] - field[1::2, :]) * ORTHONORMAL_SCALE
    ll = (low_rows[:, 0::2] + low_rows[:, 1::2]) * ORTHONORMAL_SCALE
    lh = (low_rows[:, 0::2] - low_rows[:, 1::2]) * ORTHONORMAL_SCALE
    hl = (high_rows[:, 0::2] + high_rows[:, 1::2]) * ORTHONORMAL_SCALE
    hh = (high_rows[:, 0::2] - high_rows[:, 1::2]) * ORTHONORMAL_SCALE
    return ll, lh, hl, hh


def haar2_level_inverse(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
) -> torch.Tensor:
    height, width = ll.shape
    low_rows = torch.empty(height, width * 2, dtype=ll.dtype)
    high_rows = torch.empty(height, width * 2, dtype=ll.dtype)
    low_rows[:, 0::2] = (ll + lh) * ORTHONORMAL_SCALE
    low_rows[:, 1::2] = (ll - lh) * ORTHONORMAL_SCALE
    high_rows[:, 0::2] = (hl + hh) * ORTHONORMAL_SCALE
    high_rows[:, 1::2] = (hl - hh) * ORTHONORMAL_SCALE
    field = torch.empty(height * 2, width * 2, dtype=ll.dtype)
    field[0::2, :] = (low_rows + high_rows) * ORTHONORMAL_SCALE
    field[1::2, :] = (low_rows - high_rows) * ORTHONORMAL_SCALE
    return field


def haar2_analyze(frame: torch.Tensor, levels: int):
    """Full 2-D analysis; details list index 0 is the FINEST scale."""

    details = []
    current = frame
    for _ in range(levels):
        ll, lh, hl, hh = haar2_level(current)
        details.append((lh, hl, hh))
        current = ll
    return current, details


def haar2_synthesize(approximation: torch.Tensor, details) -> torch.Tensor:
    current = approximation
    for lh, hl, hh in reversed(details):
        current = haar2_level_inverse(current, lh, hl, hh)
    return current


def descendant_maxima_2d(details) -> list[torch.Tensor]:
    """Descendant-closed max magnitude per cell, finest first."""

    maxima: list[torch.Tensor] = []
    running: torch.Tensor | None = None
    for lh, hl, hh in details:
        magnitude = torch.maximum(
            torch.maximum(lh.abs(), hl.abs()),
            hh.abs(),
        )
        if running is not None:
            height = running.shape[0] // 2
            width = running.shape[1] // 2
            pooled = running.view(height, 2, width, 2).amax(dim=(1, 3))
            magnitude = torch.maximum(magnitude, pooled)
        running = magnitude
        maxima.append(magnitude)
    return maxima


def keep_masks_2d(maxima, rms: float, epsilon: float) -> list[torch.Tensor]:
    threshold = rms * epsilon
    return [level > threshold for level in maxima]


def sparse_rows_from_details(details, masks):
    """Serialize masked 2-D details as (support, rows), coarsest first.

    ``details`` and ``masks`` arrive finest-first from analysis and are
    reversed here so serialization order is coarse-to-fine.
    """

    support: list[torch.Tensor] = []
    row_blocks: list[torch.Tensor] = []
    for (lh, hl, hh), mask in zip(reversed(details), reversed(masks)):
        ordinals = mask.reshape(-1).nonzero(as_tuple=False).reshape(-1)
        support.append(ordinals)
        stacked = torch.stack(
            (lh.reshape(-1), hl.reshape(-1), hh.reshape(-1)),
            dim=-1,
        )
        row_blocks.append(stacked[ordinals])
    rows = (
        torch.cat(row_blocks, dim=0)
        if row_blocks
        else torch.empty(0, 3, dtype=torch.float64)
    )
    return tuple(support), rows


def details_from_sparse_rows(
    support,
    rows: torch.Tensor,
    finest_height: int,
    finest_width: int,
    levels: int,
    dtype: torch.dtype = torch.float64,
):
    """Scatter (support, rows) back to dense detail grids, finest first.

    Grids may be rectangular; ordinals are row-major within each scale's
    (height, width) grid, coarsest scale first in ``support``.
    """

    details = []
    cursor = 0
    shapes = [
        (finest_height >> (levels - 1 - j), finest_width >> (levels - 1 - j))
        for j in range(levels)
    ]
    for scale_index, ordinals in enumerate(support):
        height, width = shapes[scale_index]
        block = rows[cursor : cursor + ordinals.shape[0]]
        cursor += ordinals.shape[0]
        planes = []
        for channel in range(3):
            flat = torch.zeros(height * width, dtype=dtype)
            flat[ordinals] = block[:, channel]
            planes.append(flat.reshape(height, width))
        details.append(tuple(planes))
    return list(reversed(details))
