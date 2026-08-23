"""Self-describing coefficient-native TinyStories page archive source.

Every archive declares its transform, ordering, and brick width. The source
does not choose or default those properties. The standardized autoencoding
data module compares them with the model-owned serialization before preparing
any DNN input. No raster image is a source or data-library value. Each stored
document is a complete dense coefficient sequence, so corpus construction has
not made a hidden support or energy-threshold decision.
"""

from collections.abc import Mapping
from glob import glob
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np
import torch

from src.data.coefficients import (
    CoefficientBatch,
    CoefficientLayout,
)
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.resident_coefficient_archive import (
    ResidentCoefficientPart,
    ResidentCoefficientSpan,
    publish_resident_coefficient_spans,
    resident_coefficient_part,
)


STORY_SEPARATOR = "<|endoftext|>"
MINIMUM_STORY_CHARACTERS = 20


class TinyStoriesFieldParameters(NamedTuple):
    """Reference semantics accompanying one coefficient document."""

    story_index: int
    rendition: int
    text: str
    archive_part: str
    archive_row: int
    render_parameters_json: str | None


class _ArchiveRecord(NamedTuple):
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
    scalar_order: str
    rendered_text: str | None
    render_parameters_json: str | None
    coefficient_start: int
    coefficient_stop: int


class TinyStoriesFieldSource(NamedTuple):
    parts: tuple[Path, ...]
    records: tuple[_ArchiveRecord, ...]
    stories: tuple[str, ...]
    device: torch.device
    dtype: torch.dtype
    resident_parts: tuple[ResidentCoefficientPart, ...]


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
    resident_parts = []
    largest_story = 0
    for part_index, path in enumerate(parts):
        with np.load(path, allow_pickle=False) as archive:
            if "scalar_order" not in archive.files:
                raise ValueError(
                    f"coefficient archive {path} has no scalar-order "
                    "identity and must be rebuilt"
                )
            transform = str(archive["transform"].item())
            ordering = str(archive["ordering"].item())
            scalar_order = str(archive["scalar_order"].item())
            cells_per_brick = int(archive["cells_per_brick"].item())
            if (
                serialization is not None
                and (
                    transform != serialization.transform
                    or ordering != serialization.ordering
                    or scalar_order != serialization.scalar_order
                    or cells_per_brick != serialization.cells_per_brick
                )
            ):
                raise ValueError(
                    f"coefficient archive {path} is {transform}/{ordering}/"
                    f"{scalar_order}, "
                    "but the model requires "
                    f"{serialization.transform}/{serialization.ordering}/"
                    f"{serialization.scalar_order}; "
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
            coefficient_offsets = archive["coefficient_offset"]
            resident_parts.append(
                resident_coefficient_part(
                    archive["coefficient_value"],
                    device=device,
                )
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
                        scalar_order=scalar_order,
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
                        coefficient_start=int(coefficient_offsets[row]),
                        coefficient_stop=int(coefficient_offsets[row + 1]),
                    )
                )

    return TinyStoriesFieldSource(
        parts=parts,
        records=tuple(records),
        stories=_read_stories(
            Path(str(values["corpus_path"])).resolve(),
            largest_story + 1,
        ),
        device=device,
        dtype=getattr(torch, str(values["dtype"])),
        resident_parts=tuple(resident_parts),
    )


def prepare(
    source: TinyStoriesFieldSource,
    sample_keys: tuple[object, ...],
) -> CoefficientBatch:
    """Publish one packed ragged batch directly from resident pinned parts."""

    records = tuple(
        source.records[int(sample_key) % len(source.records)]
        for sample_key in sample_keys
    )
    layouts = tuple(
        CoefficientLayout(
            height=record.height,
            width=record.width,
            channels=record.channels,
            levels=record.levels,
            cells_per_brick=record.cells_per_brick,
            transform=record.transform,
            scalar_order=record.scalar_order,
        )
        for record in records
    )
    return publish_resident_coefficient_spans(
        source.resident_parts,
        tuple(
            ResidentCoefficientSpan(
                part=record.part,
                start=record.coefficient_start,
                stop=record.coefficient_stop,
            )
            for record in records
        ),
        layouts,
        source_parameters=tuple(
            TinyStoriesFieldParameters(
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
            )
            for record in records
        ),
        device=source.device,
        dtype=source.dtype,
    )


__all__ = [
    "TinyStoriesFieldParameters",
    "TinyStoriesFieldSource",
    "open_source",
    "prepare",
]
