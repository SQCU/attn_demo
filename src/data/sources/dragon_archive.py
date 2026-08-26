"""Resident coefficient archive for procedural dragon field documents."""

from collections.abc import Mapping
from glob import glob
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from src.data.coefficients import CoefficientBatch, CoefficientLayout
from src.data.image_serialization import (
    CELL_MAJOR_COEFFICIENT_ARCHIVE_FORMAT,
    ImageCoefficientSerialization,
)
from src.data.resident_coefficient_archive import (
    ResidentCoefficientPart,
    ResidentCoefficientSpan,
    publish_resident_coefficient_spans,
    resident_coefficient_part,
)


class _DragonArchiveRecord(NamedTuple):
    part: int
    row: int
    sample_key: int
    channels: int
    height: int
    width: int
    levels: int
    cells_per_brick: int
    transform: str
    ordering: str
    coefficient_start: int
    coefficient_stop: int
    source_parameters: torch.Tensor


class DragonArchiveSource(NamedTuple):
    parts: tuple[Path, ...]
    resident_parts: tuple[ResidentCoefficientPart, ...]
    records: tuple[_DragonArchiveRecord, ...]
    device: torch.device
    dtype: torch.dtype
    sample_key_origin: int
    sample_key_period: int


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization | None = None,
) -> DragonArchiveSource:
    values = config if isinstance(config, Mapping) else vars(config)
    parts = tuple(
        Path(path).resolve()
        for path in sorted(glob(str(values["parts_glob"])))
    )
    records = []
    resident_parts = []
    for part_index, path in enumerate(parts):
        with np.load(path, allow_pickle=False) as archive:
            if "scalar_order" not in archive.files:
                raise ValueError(
                    f"coefficient archive {path} has no cell-major format "
                    "tag and must be rebuilt"
                )
            transform = str(archive["transform"].item())
            ordering = str(archive["ordering"].item())
            archive_format = str(archive["scalar_order"].item())
            cells_per_brick = int(archive["cells_per_brick"].item())
            if (
                archive_format != CELL_MAJOR_COEFFICIENT_ARCHIVE_FORMAT
                or (
                    serialization is not None
                    and (
                        transform != serialization.transform
                        or ordering != serialization.ordering
                        or cells_per_brick != serialization.cells_per_brick
                    )
                )
            ):
                raise ValueError(
                    f"coefficient archive {path} is not the required "
                    f"{CELL_MAJOR_COEFFICIENT_ARCHIVE_FORMAT} physical format and "
                    "must be rebuilt for the configured model"
                )
            offsets = archive["coefficient_offset"]
            shapes = archive["pshape"]
            sample_keys = archive["sample_key"]
            source_parameters = torch.from_numpy(
                archive["source_parameters"]
            )
            resident_parts.append(
                resident_coefficient_part(
                    archive["coefficient_value"],
                    device=device,
                )
            )
            for row in range(sample_keys.shape[0]):
                channels, height, width, levels = (
                    int(value) for value in shapes[row]
                )
                if serialization is not None and levels != serialization.levels:
                    raise ValueError(
                        f"coefficient archive {path} row {row} has {levels} "
                        f"levels but the configured model owns "
                        f"{serialization.levels}"
                    )
                records.append(
                    _DragonArchiveRecord(
                        part=part_index,
                        row=row,
                        sample_key=int(sample_keys[row]),
                        channels=channels,
                        height=height,
                        width=width,
                        levels=levels,
                        cells_per_brick=cells_per_brick,
                        transform=transform,
                        ordering=ordering,
                        coefficient_start=int(offsets[row]),
                        coefficient_stop=int(offsets[row + 1]),
                        source_parameters=source_parameters[row].clone(),
                    )
                )
    return DragonArchiveSource(
        parts=parts,
        resident_parts=tuple(resident_parts),
        records=tuple(records),
        device=device,
        dtype=getattr(torch, str(values["dtype"])),
        sample_key_origin=int(values["sample_key_origin"]),
        sample_key_period=int(values["sample_key_period"]),
    )


def prepare(
    source: DragonArchiveSource,
    sample_keys: tuple[object, ...],
) -> CoefficientBatch:
    records = tuple(
        source.records[
            (int(sample_key) - source.sample_key_origin)
            % source.sample_key_period
        ]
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
        tuple(
            record.source_parameters.to(
                device=source.device,
                dtype=source.dtype,
                non_blocking=source.device.type == "cuda",
            )
            for record in records
        ),
        device=source.device,
        dtype=source.dtype,
    )


__all__ = ["DragonArchiveSource", "open_source", "prepare"]
