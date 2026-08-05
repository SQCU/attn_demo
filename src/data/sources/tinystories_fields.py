"""Self-describing coefficient-native TinyStories page archive source.

Every archive declares its transform, ordering, and brick width. The source
does not choose or default those properties. The standardized autoencoding
data module compares them with the model-owned serialization before preparing
any DNN input. No raster image is a source or data-library value. Each stored
document is a complete dense coefficient sequence, so corpus construction has
not made a hidden support or energy-threshold decision.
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
)
from src.data.image_serialization import ImageCoefficientSerialization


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
    render_parameters_json: str | None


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
    cells_per_brick: int
    transform: str
    ordering: str
    rendered_text: str | None
    render_parameters_json: str | None


@dataclass(frozen=True)
class TinyStoriesFieldSource:
    parts: tuple[Path, ...]
    records: tuple[_ArchiveRecord, ...]
    stories: tuple[str, ...]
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
    serialization: ImageCoefficientSerialization | None = None,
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
            transform = str(archive["transform"].item())
            ordering = str(archive["ordering"].item())
            cells_per_brick = int(archive["cells_per_brick"].item())
            if (
                serialization is not None
                and (
                    transform != serialization.transform
                    or ordering != serialization.ordering
                    or cells_per_brick != serialization.cells_per_brick
                )
            ):
                raise ValueError(
                    f"coefficient archive {path} is {transform}/{ordering}, "
                    "but the model requires "
                    f"{serialization.transform}/{serialization.ordering}; "
                    f"archive brick width is {cells_per_brick} cells and "
                    "the model requires "
                    f"{serialization.cells_per_brick}"
                )
            stories = archive["story"]
            renditions = archive["rendition"]
            shapes = archive["pshape"]
            rendered_text = (
                archive["rendered_text"]
                if "rendered_text" in archive.files
                else None
            )
            render_parameters = (
                archive["render_parameters_json"]
                if "render_parameters_json" in archive.files
                else None
            )
            for row in range(stories.shape[0]):
                story_index = int(stories[row])
                largest_story = max(largest_story, story_index)
                channels, height, width, levels = (
                    int(value) for value in shapes[row]
                )
                if (
                    serialization is not None
                    and levels != serialization.levels
                ):
                    raise ValueError(
                        f"coefficient archive {path} row {row} has "
                        f"{levels} levels, but the model requires "
                        f"{serialization.levels}"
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
                        cells_per_brick=cells_per_brick,
                        transform=transform,
                        ordering=ordering,
                        rendered_text=(
                            None
                            if rendered_text is None
                            else str(rendered_text[row])
                        ),
                        render_parameters_json=(
                            None
                            if render_parameters is None
                            else str(render_parameters[row])
                        ),
                    )
                )

    cached_parts = int(values["cached_parts"])

    @lru_cache(maxsize=cached_parts)
    def load_part(part_index: int) -> dict[str, np.ndarray]:
        with np.load(parts[part_index], allow_pickle=False) as archive:
            return {
                "coefficient_value": archive["coefficient_value"],
                "coefficient_offset": archive["coefficient_offset"],
            }

    return TinyStoriesFieldSource(
        parts=parts,
        records=tuple(records),
        stories=_read_stories(
            Path(str(values["corpus_path"])).resolve(),
            largest_story + 1,
        ),
        device=device,
        dtype=getattr(torch, str(values["dtype"])),
        load_part=load_part,
    )


def _document(
    source: TinyStoriesFieldSource,
    record: _ArchiveRecord,
) -> CoefficientDocument:
    archive = source.load_part(record.part)
    start = int(archive["coefficient_offset"][record.row])
    stop = int(archive["coefficient_offset"][record.row + 1])
    host_values = torch.from_numpy(
        archive["coefficient_value"][start:stop]
    )
    transfer_values = (
        host_values.pin_memory()
        if source.device.type == "cuda"
        else host_values
    )
    values = transfer_values.to(
        device=source.device,
        dtype=source.dtype,
        non_blocking=source.device.type == "cuda",
    )
    archive_layout = CoefficientLayout(
        height=record.height,
        width=record.width,
        channels=record.channels,
        levels=record.levels,
        cells_per_brick=record.cells_per_brick,
        transform=record.transform,
    )
    expected_values = archive_layout.brick_count * archive_layout.brick_width
    if values.numel() != expected_values:
        raise ValueError(
            f"coefficient archive {source.parts[record.part]} row "
            f"{record.row} contains {values.numel()} values, expected "
            f"{expected_values} for its declared layout"
        )
    bricks = values.view(
        archive_layout.brick_count,
        archive_layout.brick_width,
    )
    return CoefficientDocument(
        bricks=bricks,
        layout=archive_layout,
        source_parameters=TinyStoriesFieldParameters(
            story_index=record.story_index,
            rendition=record.rendition,
            text=(
                source.stories[record.story_index]
                if record.rendered_text is None
                else record.rendered_text
            ),
            archive_part=str(source.parts[record.part]),
            archive_row=record.row,
            render_parameters_json=record.render_parameters_json,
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
