"""Deterministic evaluation-only frame directory coefficient source.

Reads decoded still frames listed by a provenance manifest (or a glob),
selects deterministically by sample key, and coefficientifies each frame
exactly like the live video source: cover-resize, center crop, Haar
analysis, Morton-ranked brick packing. The raster exists only
transiently inside this source; only sparse coefficient documents cross
the data module boundary. This source backs evaluation arms and is not
a training source.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import glob as globlib
import json
from pathlib import Path

from PIL import Image
import torch

from src.data.coefficients import (
    CoefficientBatch,
    CoefficientDocument,
    CoefficientLayout,
    pack_documents,
    pack_packed_subbands,
)
from src.data.haar import analyze_single_scanlines
from src.data.image_serialization import ImageCoefficientSerialization


@dataclass(frozen=True, slots=True)
class FrameDirectoryParameters:
    frame_path: str
    frame_index: int
    request_key: int


@dataclass(slots=True)
class FrameDirectorySource:
    frame_paths: tuple[str, ...]
    layout: CoefficientLayout
    device: torch.device
    dtype: torch.dtype


def _manifest_frame_paths(manifest_path: Path) -> tuple[str, ...]:
    manifest = json.loads(manifest_path.read_text())
    paths = []
    for entry in manifest["entries"]:
        if entry.get("status") != "ok":
            continue
        for frame in entry.get("frames", ()):
            paths.append(str(frame["path"]))
    return tuple(sorted(paths))


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization | None = None,
) -> FrameDirectorySource:
    values = config if isinstance(config, Mapping) else vars(config)
    height = int(values["height"])
    width = int(values["width"])
    channels = int(values["channels"])
    levels = int(values["levels"])
    cells_per_brick = int(values["cells_per_brick"])
    transform = str(values["transform"])
    ordering = str(values["ordering"])
    if (
        serialization is not None
        and (
            transform != serialization.transform
            or ordering != serialization.ordering
            or levels != serialization.levels
            or cells_per_brick != serialization.cells_per_brick
        )
    ):
        raise ValueError(
            "frame directory coefficient serialization differs from the "
            "configured model serialization"
        )
    if "frames_manifest" in values:
        frame_paths = _manifest_frame_paths(Path(str(values["frames_manifest"])))
    else:
        frame_paths = tuple(sorted(globlib.glob(str(values["frames_glob"]))))
    if not frame_paths:
        raise ValueError("frame directory source resolved zero frames")
    return FrameDirectorySource(
        frame_paths=frame_paths,
        layout=CoefficientLayout(
            height=height,
            width=width,
            channels=channels,
            levels=levels,
            cells_per_brick=cells_per_brick,
            transform=transform,
        ),
        device=device,
        dtype=getattr(torch, str(values["dtype"])),
    )


def _decode_cover_crop(
    path: str, height: int, width: int
) -> torch.Tensor:
    with Image.open(path) as handle:
        image = handle.convert("RGB")
        scale = max(height / image.height, width / image.width)
        resized = image.resize(
            (
                max(width, round(image.width * scale)),
                max(height, round(image.height * scale)),
            ),
            resample=Image.Resampling.BICUBIC,
        )
        left = (resized.width - width) // 2
        top = (resized.height - height) // 2
        cropped = resized.crop((left, top, left + width, top + height))
    return torch.frombuffer(
        bytearray(cropped.tobytes()), dtype=torch.uint8
    ).clone()


def prepare(
    source: FrameDirectorySource,
    sample_keys: tuple[object, ...],
) -> CoefficientBatch:
    documents = []
    for sample_key in sample_keys:
        frame_index = int(sample_key) % len(source.frame_paths)
        frame_path = source.frame_paths[frame_index]
        raster = _decode_cover_crop(
            frame_path, source.layout.height, source.layout.width
        ).to(source.device)
        values = (
            raster.to(source.dtype)
            .mul_(1.0 / 255.0)
            .view(-1, source.layout.channels)
        )
        bands = analyze_single_scanlines(
            lambda start, stop, values=values: values[start:stop],
            shape=(source.layout.height, source.layout.width),
            levels=source.layout.levels,
            maximum_points_per_call=source.layout.coefficient_count,
        )
        documents.append(
            CoefficientDocument(
                bricks=pack_packed_subbands(bands, (source.layout,)),
                layout=source.layout,
                source_parameters=FrameDirectoryParameters(
                    frame_path=frame_path,
                    frame_index=frame_index,
                    request_key=int(sample_key),
                ),
            )
        )
    return pack_documents(tuple(documents))


__all__ = [
    "FrameDirectoryParameters",
    "FrameDirectorySource",
    "open_source",
    "prepare",
]
