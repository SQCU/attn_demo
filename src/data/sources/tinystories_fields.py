"""Coefficient-native TinyStories page archive source.

The historical page builder emits sparse Morton-ordered CDF 9/7 coefficients
for independently drawn page shapes, typography, contrast, and backgrounds.
This source is the training boundary for those artifacts: it never loads a
raster image and reconstructs only fixed-width coefficient bricks on the
requested accelerator.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from glob import glob
from pathlib import Path
import re

import numpy as np
import torch

from src.data.coefficients import (
    CoefficientDocument,
    CoefficientLayout,
    pack_documents,
    pack_subbands,
    unpack_subbands,
)
import wavelets


STORY_SEPARATOR = "<|endoftext|>"
MINIMUM_STORY_CHARACTERS = 20


@dataclass(frozen=True)
class TinyStoriesFieldParameters:
    """Reference semantics accompanying one coefficient document."""

    story_index: int
    rendition: int
    text: str
    archive_part: str
    archive_row: int


@dataclass(frozen=True)
class _ArchiveRecord:
    part: int
    row: int
    story_index: int
    rendition: int
    channels: int
    height: int
    width: int
    levels: int


@dataclass(frozen=True)
class TinyStoriesFieldSource:
    parts: tuple[Path, ...]
    records: tuple[_ArchiveRecord, ...]
    stories: tuple[str, ...]
    cells_per_brick: int
    levels: int
    device: torch.device
    dtype: torch.dtype
    load_part: object


def _sanitize(text: str) -> str:
    text = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
    )
    printable = "".join(
        character if 32 <= ord(character) < 127 else " "
        for character in text
    )
    return re.sub(r"\s+", " ", printable).strip()


def _read_stories(path: Path, count: int) -> tuple[str, ...]:
    stories = []
    remainder = ""
    with path.open(encoding="utf-8", errors="replace") as stream:
        while len(stories) < count:
            block = stream.read(1 << 22)
            if not block:
                break
            remainder += block
            while len(stories) < count:
                boundary = remainder.find(STORY_SEPARATOR)
                if boundary < 0:
                    break
                candidate = _sanitize(remainder[:boundary])
                remainder = remainder[
                    boundary + len(STORY_SEPARATOR) :
                ]
                if len(candidate) >= MINIMUM_STORY_CHARACTERS:
                    stories.append(candidate)
    if len(stories) < count:
        candidate = _sanitize(remainder)
        if len(candidate) >= MINIMUM_STORY_CHARACTERS:
            stories.append(candidate)
    return tuple(stories)


def open_source(
    *,
    config: object,
    device: torch.device,
) -> TinyStoriesFieldSource:
    values = config if isinstance(config, Mapping) else vars(config)
    parts = tuple(
        Path(path).resolve()
        for path in sorted(glob(str(values["parts_glob"])))
    )
    records = []
    largest_story = 0
    for part_index, path in enumerate(parts):
        with np.load(path, allow_pickle=False) as archive:
            stories = archive["story"]
            renditions = archive["rendition"]
            shapes = archive["pshape"]
            for row in range(stories.shape[0]):
                story_index = int(stories[row])
                largest_story = max(largest_story, story_index)
                channels, height, width, levels = (
                    int(value) for value in shapes[row]
                )
                records.append(
                    _ArchiveRecord(
                        part=part_index,
                        row=row,
                        story_index=story_index,
                        rendition=int(renditions[row]),
                        channels=channels,
                        height=height,
                        width=width,
                        levels=levels,
                    )
                )

    cached_parts = int(values.get("cached_parts", 8))

    @lru_cache(maxsize=cached_parts)
    def load_part(part_index: int) -> dict[str, np.ndarray]:
        with np.load(parts[part_index], allow_pickle=False) as archive:
            return {
                "coef_idx": archive["coef_idx"],
                "coef_val": archive["coef_val"],
                "coef_off": archive["coef_off"],
            }

    return TinyStoriesFieldSource(
        parts=parts,
        records=tuple(records),
        stories=_read_stories(
            Path(str(values["corpus_path"])).resolve(),
            largest_story + 1,
        ),
        cells_per_brick=int(values["cells_per_brick"]),
        levels=int(values["levels"]),
        device=device,
        dtype=getattr(torch, str(values.get("dtype", "float32"))),
        load_part=load_part,
    )


def _document(
    source: TinyStoriesFieldSource,
    record: _ArchiveRecord,
) -> CoefficientDocument:
    archive = source.load_part(record.part)
    start = int(archive["coef_off"][record.row])
    stop = int(archive["coef_off"][record.row + 1])
    old_indices = torch.from_numpy(
        archive["coef_idx"][start:stop].astype(np.int64, copy=False)
    ).to(source.device, non_blocking=source.device.type == "cuda")
    values = torch.from_numpy(
        archive["coef_val"][start:stop]
    ).to(
        device=source.device,
        dtype=source.dtype,
        non_blocking=source.device.type == "cuda",
    )
    archive_layout = CoefficientLayout(
        height=record.height,
        width=record.width,
        channels=record.channels,
        levels=record.levels,
        cells_per_brick=source.cells_per_brick,
        transform="cdf97",
    )
    positions = torch.div(
        old_indices,
        record.channels,
        rounding_mode="floor",
    )
    channels = old_indices.remainder(record.channels)
    bricks = values.new_zeros(
        archive_layout.brick_count,
        archive_layout.brick_width,
    )
    brick_rows = torch.div(
        positions,
        archive_layout.cells_per_brick,
        rounding_mode="floor",
    )
    brick_columns = (
        channels * archive_layout.cells_per_brick
        + positions.remainder(archive_layout.cells_per_brick)
    )
    bricks[brick_rows, brick_columns] = values
    layout = CoefficientLayout(
        height=record.height,
        width=record.width,
        channels=record.channels,
        levels=source.levels,
        cells_per_brick=source.cells_per_brick,
        transform="cdf97",
    )
    if archive_layout.levels != layout.levels:
        archive_bands = unpack_subbands(bricks, archive_layout)
        level_shapes = []
        height, width = archive_layout.height, archive_layout.width
        for _ in range(archive_layout.levels):
            level_shapes.append((height, width))
            height, width = (height + 1) // 2, (width + 1) // 2
        merged = archive_bands.approx
        merge_count = archive_layout.levels - layout.levels
        for coarse_level in range(merge_count):
            lh, hl, hh = archive_bands.details[coarse_level]
            merged = wavelets.idwt2(
                merged,
                lh,
                hl,
                hh,
                archive_bands.normalized,
                level_shapes[
                    archive_layout.levels - 1 - coarse_level
                ],
            )
        bricks = pack_subbands(
            wavelets.Subbands(
                levels=layout.levels,
                shape=(layout.height, layout.width),
                approx=merged,
                details=archive_bands.details[merge_count:],
                normalized=archive_bands.normalized,
            ),
            layout,
        )
    return CoefficientDocument(
        bricks=bricks,
        layout=layout,
        source_parameters=TinyStoriesFieldParameters(
            story_index=record.story_index,
            rendition=record.rendition,
            text=source.stories[record.story_index],
            archive_part=str(source.parts[record.part]),
            archive_row=record.row,
        ),
    )


def prepare(
    source: TinyStoriesFieldSource,
    sample_keys: tuple[object, ...],
):
    """Load unrelated sparse page fields as one packed ragged batch."""

    return pack_documents(
        tuple(
            _document(
                source,
                source.records[int(sample_key) % len(source.records)],
            )
            for sample_key in sample_keys
        )
    )


__all__ = [
    "TinyStoriesFieldParameters",
    "TinyStoriesFieldSource",
    "open_source",
    "prepare",
]
