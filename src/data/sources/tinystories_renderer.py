"""Deterministic on-demand TinyStories page field.

The source text is sampled from the local TinyStories mirror or from the
locally materialized rewrite variants.  A sample key deterministically selects
the text, page geometry, typography, and colors.  Rasterization is transient:
the public source value is the model-owned packed Haar coefficient document.
"""

from array import array
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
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
from src.data.open_image_geometry import OpenDyadicImageGeometry
from src.data.scale_depth_sampling import ScaleDepthSampling
from src.data.source import sample_maximum_scale_count


STORY_SEPARATOR = b"<|endoftext|>"
MINIMUM_STORY_BYTES = 20
MASK64 = (1 << 64) - 1


@dataclass(frozen=True)
class TinyStoriesRenderParameters:
    """Reference text and exact program inputs for terminal evaluation."""

    story_index: int
    rendition: int
    text: str
    corpus: str
    rewrite_id: str | None
    rewrite_depth: int | None
    render_parameters_json: str


@dataclass(frozen=True)
class TinyStoriesRenderedField:
    """One transient renderer result before coefficient analysis."""

    pixels: torch.Tensor
    layout: CoefficientLayout
    source_parameters: TinyStoriesRenderParameters


@dataclass(frozen=True)
class TinyStoriesTextDraw:
    """One bounded text operation and its exact raster-intersection box."""

    text: str
    x: int
    y: int
    bounds: tuple[int, int, int, int]
    mask: Image.Image


@dataclass(frozen=True)
class TinyStoriesRegionField:
    """A page display list that rasterizes only explicitly requested regions."""

    layout: CoefficientLayout
    background: tuple[int, int, int]
    foreground: tuple[int, int, int]
    font: object
    draws: tuple[TinyStoriesTextDraw, ...]
    source_parameters: TinyStoriesRenderParameters
    device: torch.device
    dtype: torch.dtype

    @staticmethod
    def _intersects(
        first: tuple[int, int, int, int],
        second: tuple[int, int, int, int],
    ) -> bool:
        return (
            first[0] < second[2]
            and second[0] < first[2]
            and first[1] < second[3]
            and second[1] < first[3]
        )

    def sample_region(
        self,
        top: int,
        left: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Rasterize one bounded tile directly from the text display list."""

        image = Image.new("RGB", (width, height), self.background)
        region = (left, top, left + width, top + height)
        for operation in self.draws:
            if self._intersects(operation.bounds, region):
                overlap = (
                    max(operation.bounds[0], region[0]),
                    max(operation.bounds[1], region[1]),
                    min(operation.bounds[2], region[2]),
                    min(operation.bounds[3], region[3]),
                )
                mask = operation.mask.crop((
                    overlap[0] - operation.bounds[0],
                    overlap[1] - operation.bounds[1],
                    overlap[2] - operation.bounds[0],
                    overlap[3] - operation.bounds[1],
                ))
                image.paste(
                    self.foreground,
                    (overlap[0] - left, overlap[1] - top),
                    mask,
                )
        return (
            torch.from_numpy(np.asarray(image).copy())
            .to(device=self.device, dtype=self.dtype)
            .mul_(1.0 / 255.0)
            .view(height, width, 3)
        )

    def constant_region(
        self,
        top: int,
        left: int,
        size: int,
    ) -> torch.Tensor | None:
        """Prove empty background regions from geometry, without raster scans."""

        region = (left, top, left + size, top + size)
        if any(
            self._intersects(operation.bounds, region)
            for operation in self.draws
        ):
            return None
        return torch.tensor(
            self.background,
            dtype=self.dtype,
            device=self.device,
        ).mul(1.0 / 255.0)

    def sparse_pixels(
        self,
        maximum_sample_buffer_pixels: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return exact non-background pixels with canvas-independent storage."""

        background = torch.tensor(
            self.background,
            dtype=self.dtype,
            device=self.device,
        ).mul_(1.0 / 255.0)
        if not self.draws:
            empty = torch.empty(0, dtype=torch.int64, device=self.device)
            return empty, empty, background.new_empty(0, 3), background
        left = max(0, min(operation.bounds[0] for operation in self.draws))
        top = max(0, min(operation.bounds[1] for operation in self.draws))
        right = min(
            self.layout.width,
            max(operation.bounds[2] for operation in self.draws),
        )
        bottom = min(
            self.layout.height,
            max(operation.bounds[3] for operation in self.draws),
        )
        tile_side = max(1, int(maximum_sample_buffer_pixels**0.5))
        row_parts = []
        column_parts = []
        value_parts = []
        for tile_top in range(top, bottom, tile_side):
            tile_height = min(tile_side, bottom - tile_top)
            for tile_left in range(left, right, tile_side):
                tile_width = min(tile_side, right - tile_left)
                values = self.sample_region(
                    tile_top,
                    tile_left,
                    tile_height,
                    tile_width,
                )
                changed = values.ne(background).any(dim=-1).nonzero()
                if changed.numel():
                    row_parts.append(changed[:, 0] + tile_top)
                    column_parts.append(changed[:, 1] + tile_left)
                    value_parts.append(values[changed[:, 0], changed[:, 1]])
        if not row_parts:
            empty = torch.empty(0, dtype=torch.int64, device=self.device)
            return empty, empty, background.new_empty(0, 3), background
        return (
            torch.cat(tuple(row_parts)),
            torch.cat(tuple(column_parts)),
            torch.cat(tuple(value_parts)),
            background,
        )

    def rms(self, maximum_sample_buffer_pixels: int) -> torch.Tensor:
        """Measure exact page RMS by rasterizing only the text envelope."""

        background = torch.tensor(
            self.background,
            dtype=torch.float32,
            device=self.device,
        ).mul(1.0 / 255.0)
        total = (
            background.square().sum()
            * self.layout.height
            * self.layout.width
        )
        if self.draws:
            left = max(0, min(operation.bounds[0] for operation in self.draws))
            top = max(0, min(operation.bounds[1] for operation in self.draws))
            right = min(
                self.layout.width,
                max(operation.bounds[2] for operation in self.draws),
            )
            bottom = min(
                self.layout.height,
                max(operation.bounds[3] for operation in self.draws),
            )
            if right > left and bottom > top:
                tile_side = max(
                    1,
                    int(maximum_sample_buffer_pixels**0.5),
                )
                for tile_top in range(top, bottom, tile_side):
                    tile_height = min(tile_side, bottom - tile_top)
                    for tile_left in range(left, right, tile_side):
                        tile_width = min(tile_side, right - tile_left)
                        region = self.sample_region(
                            tile_top,
                            tile_left,
                            tile_height,
                            tile_width,
                        ).float()
                        background_sum = (
                            background.square().sum()
                            * tile_height
                            * tile_width
                        )
                        total = (
                            total
                            - background_sum
                            + region.square().sum()
                        )
        return (total / (self.layout.coefficient_count * 3)).sqrt()


@dataclass(frozen=True)
class _Rewrite:
    identifier: str
    depth: int
    text: str


@dataclass(frozen=True)
class TinyStoriesRenderSource:
    corpus_path: Path
    corpus_descriptor: int
    raw_starts: array
    raw_stops: array
    rewrites: tuple[_Rewrite, ...]
    font_paths: tuple[str, ...]
    font_sizes: tuple[int, ...]
    backgrounds: tuple[tuple[int, int, int], ...]
    foregrounds: tuple[tuple[int, int, int], ...]
    line_spacing_ratio: float
    margin_fraction: float
    minimum_margin: int
    sampling_seed: int
    device: torch.device
    dtype: torch.dtype
    draw_layout: Callable[[object], CoefficientLayout]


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


def _mix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def _draw(sample_key: int, sampling_seed: int, stream: int) -> int:
    return _mix64(
        (sample_key & MASK64)
        ^ (sampling_seed & MASK64)
        ^ ((stream * 0xD1B54A32D192ED03) & MASK64)
    )


def _index_corpus(path: Path) -> tuple[int, array, array]:
    descriptor = os.open(path, os.O_RDONLY)
    starts = array("Q")
    stops = array("Q")
    story_start = 0
    file_offset = 0
    overlap = b""
    try:
        while True:
            chunk = os.read(descriptor, 1 << 24)
            if not chunk:
                break
            block = overlap + chunk
            block_start = file_offset - len(overlap)
            search = max(0, story_start - block_start)
            while True:
                boundary = block.find(STORY_SEPARATOR, search)
                if boundary < 0:
                    break
                story_stop = block_start + boundary
                if story_stop - story_start >= MINIMUM_STORY_BYTES:
                    starts.append(story_start)
                    stops.append(story_stop)
                story_start = story_stop + len(STORY_SEPARATOR)
                search = boundary + len(STORY_SEPARATOR)
            file_offset += len(chunk)
            overlap = block[-(len(STORY_SEPARATOR) - 1) :]
        if file_offset - story_start >= MINIMUM_STORY_BYTES:
            starts.append(story_start)
            stops.append(file_offset)
    except BaseException:
        os.close(descriptor)
        raise
    if not starts:
        os.close(descriptor)
        raise ValueError(f"no TinyStories documents found in {path}")
    return descriptor, starts, stops


def _load_rewrites(path: Path) -> tuple[_Rewrite, ...]:
    rewrites = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            identifier = str(record.get("id", line_number))
            for level in record["levels"]:
                text = _sanitize(str(level["text"]))
                if len(text) >= MINIMUM_STORY_BYTES:
                    rewrites.append(
                        _Rewrite(
                            identifier=identifier,
                            depth=int(level["depth"]),
                            text=text,
                        )
                    )
    if not rewrites:
        raise ValueError(f"no TinyStories rewrite variants found in {path}")
    return tuple(rewrites)


def _resolve_fonts(groups: object) -> tuple[str, ...]:
    resolved = []
    for candidates in groups:
        path = next(
            (
                Path(str(candidate)).expanduser().resolve()
                for candidate in candidates
                if Path(str(candidate)).expanduser().exists()
            ),
            None,
        )
        if path is not None:
            resolved.append(str(path))
    if not resolved:
        raise FileNotFoundError("none of the configured text renderer fonts exist")
    return tuple(resolved)


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization | None = None,
) -> TinyStoriesRenderSource:
    values = config if isinstance(config, Mapping) else vars(config)
    corpus_path = Path(str(values["corpus_path"])).expanduser().resolve()
    descriptor, raw_starts, raw_stops = _index_corpus(corpus_path)
    transform = (
        str(values["transform"])
        if serialization is None
        else serialization.transform
    )
    levels = (
        int(values["levels"])
        if serialization is None
        else serialization.levels
    )
    cells_per_brick = (
        int(values["cells_per_brick"])
        if serialization is None
        else serialization.cells_per_brick
    )
    if serialization is not None:
        if serialization.ordering != "scale_major_morton_minor":
            raise ValueError(
                "TinyStories rendering requires scale_major_morton_minor ordering"
            )
    if transform != "haar":
        raise ValueError("TinyStories rendering currently defines a Haar field")
    scale_depth_configuration = values.get("scale_depth")
    scale_depth = (
        None
        if scale_depth_configuration is None
        or (serialization is not None and not serialization.variable_depth)
        else ScaleDepthSampling.from_configuration(
            scale_depth_configuration,
        )
    )
    sampling_seed = int(values["sampling_seed"])
    geometry_values = values.get("geometry")
    geometry_kind = (
        "legacy"
        if geometry_values is None
        else str(geometry_values.get("sampling", "legacy"))
    )
    if geometry_kind == "open_dyadic":
        if scale_depth_configuration is None:
            raise ValueError("open dyadic geometry requires scale_depth")
        open_geometry = OpenDyadicImageGeometry.from_configuration(
            scale_depth=scale_depth_configuration,
            geometry=geometry_values,
            sampling_seed=sampling_seed,
        )

        def draw_layout(sample_key: object) -> CoefficientLayout:
            sampled = open_geometry.sample(
                int(sample_key),
                maximum_scale_count=sample_maximum_scale_count(sample_key),
            )
            return CoefficientLayout(
                height=sampled.height,
                width=sampled.width,
                channels=3,
                levels=sampled.levels,
                cells_per_brick=cells_per_brick,
                transform="haar",
            )
    elif geometry_kind == "legacy":
        if levels is None:
            raise ValueError(
                "legacy text geometry requires a fixed serialization depth"
            )
        shapes = tuple(
            (int(height), int(width))
            for height, width in values["shapes_height_width"]
        )

        def draw_layout(sample_key: object) -> CoefficientLayout:
            sample_identity = int(sample_key)
            maximum_scale_count = sample_maximum_scale_count(sample_key)
            admitted_shapes = (
                shapes
                if scale_depth is None
                else tuple(
                    shape
                    for shape in shapes
                    if scale_depth.shape_is_admitted(
                        *shape,
                        maximum_scale_count=maximum_scale_count,
                    )
                )
            )
            if not admitted_shapes:
                raise ValueError(
                    "the active scale frontier admits none of the configured "
                    "TinyStories render shapes"
                )
            height, width = admitted_shapes[
                _draw(sample_identity, sampling_seed, 2)
                % len(admitted_shapes)
            ]
            document_levels = (
                levels
                if scale_depth is None
                else scale_depth.levels_for_shape(
                    height,
                    width,
                    maximum_scale_count=maximum_scale_count,
                )
            )
            return CoefficientLayout(
                height=height,
                width=width,
                channels=3,
                levels=document_levels,
                cells_per_brick=cells_per_brick,
                transform="haar",
            )
    else:
        raise ValueError(
            f"unknown TinyStories geometry sampling mode {geometry_kind}"
        )
    return TinyStoriesRenderSource(
        corpus_path=corpus_path,
        corpus_descriptor=descriptor,
        raw_starts=raw_starts,
        raw_stops=raw_stops,
        rewrites=_load_rewrites(
            Path(str(values["rewrite_path"])).expanduser().resolve()
        ),
        font_paths=_resolve_fonts(values["font_path_groups"]),
        font_sizes=tuple(int(value) for value in values["font_sizes_px"]),
        backgrounds=tuple(
            tuple(int(channel) for channel in color)
            for color in values["background_rgb"]
        ),
        foregrounds=tuple(
            tuple(int(channel) for channel in color)
            for color in values["foreground_rgb"]
        ),
        line_spacing_ratio=float(values["line_spacing_ratio"]),
        margin_fraction=float(values["margin_fraction"]),
        minimum_margin=int(values["minimum_margin_px"]),
        sampling_seed=sampling_seed,
        device=device,
        dtype=getattr(torch, str(values["dtype"])),
        draw_layout=draw_layout,
    )


def _source_text(
    source: TinyStoriesRenderSource,
    sample_key: int,
) -> tuple[str, int, str, str | None, int | None]:
    # Family balance is explicit: one fair draw chooses the mirror or rewrites,
    # then a separate draw is uniform over the selected family's items.
    family = _draw(sample_key, source.sampling_seed, 0) % 2
    selection = _draw(sample_key, source.sampling_seed, 1)
    if family == 0:
        index = selection % len(source.raw_starts)
        start = source.raw_starts[index]
        stop = source.raw_stops[index]
        value = os.pread(source.corpus_descriptor, stop - start, start)
        return (
            _sanitize(value.decode("utf-8", errors="replace")),
            index,
            "tinystories_mirror",
            None,
            None,
        )
    index = selection % len(source.rewrites)
    rewrite = source.rewrites[index]
    return (
        rewrite.text,
        index,
        "tinystories_rewrites",
        rewrite.identifier,
        rewrite.depth,
    )


def _line_width(draw: ImageDraw.ImageDraw, text: str, font: object) -> float:
    left, _, right, _ = draw.textbbox((0, 0), text, font=font)
    return float(right - left)


def _layout_text(
    story: str,
    *,
    draw: ImageDraw.ImageDraw,
    font: object,
    maximum_width: int,
    maximum_height: int,
    line_height: int,
) -> tuple[str, ...]:
    lines = []
    current = ""
    for word in story.split():
        candidate = word if not current else f"{current} {word}"
        if _line_width(draw, candidate, font) <= maximum_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
        if (len(lines) + 1) * line_height > maximum_height:
            current = ""
            break
    if current and (len(lines) + 1) * line_height <= maximum_height:
        lines.append(current)
    return tuple(lines)


def _text_draw_operation(
    measurement: ImageDraw.ImageDraw,
    *,
    text: str,
    x: int,
    y: int,
    font: object,
) -> TinyStoriesTextDraw:
    bounds = tuple(int(value) for value in measurement.textbbox(
        (x, y),
        text,
        font=font,
    ))
    mask = Image.new(
        "L",
        (bounds[2] - bounds[0], bounds[3] - bounds[1]),
        0,
    )
    ImageDraw.Draw(mask).text(
        (x - bounds[0], y - bounds[1]),
        text,
        font=font,
        fill=255,
    )
    return TinyStoriesTextDraw(
        text=text,
        x=x,
        y=y,
        bounds=bounds,
        mask=mask,
    )


def prepare_region_field(
    source: TinyStoriesRenderSource,
    sample_key: object,
) -> TinyStoriesRegionField:
    sample_identity = int(sample_key)
    story, story_index, corpus, rewrite_id, rewrite_depth = _source_text(
        source, sample_identity
    )
    layout = source.draw_layout(sample_key)
    height = layout.height
    width = layout.width
    levels = layout.levels
    font_path = source.font_paths[
        _draw(sample_identity, source.sampling_seed, 3) % len(source.font_paths)
    ]
    font_size = source.font_sizes[
        _draw(sample_identity, source.sampling_seed, 4) % len(source.font_sizes)
    ]
    background = source.backgrounds[
        _draw(sample_identity, source.sampling_seed, 5) % len(source.backgrounds)
    ]
    foreground = source.foregrounds[
        _draw(sample_identity, source.sampling_seed, 6) % len(source.foregrounds)
    ]
    measurement_image = Image.new("L", (1, 1), 0)
    draw = ImageDraw.Draw(measurement_image)
    font = ImageFont.truetype(font_path, font_size)
    margin = max(
        source.minimum_margin,
        round(min(height, width) * source.margin_fraction),
    )
    line_height = max(
        font_size + 2,
        round(font_size * source.line_spacing_ratio),
    )
    lines = _layout_text(
        story,
        draw=draw,
        font=font,
        maximum_width=width - 2 * margin,
        maximum_height=height - 2 * margin,
        line_height=line_height,
    )
    operations = tuple(
        _text_draw_operation(
            draw,
            text=line,
            x=margin,
            y=margin + row * line_height,
            font=font,
        )
        for row, line in enumerate(lines)
    )
    rendered_text = " ".join(lines)
    parameters = {
        "height": height,
        "width": width,
        "hierarchy_levels": levels,
        "scale_count": levels + 1,
        "aspect_ratio_width_over_height": width / height,
        "font_path": font_path,
        "font_size_px": font_size,
        "line_height_px": line_height,
        "margin_px": margin,
        "background_rgb": list(background),
        "foreground_rgb": list(foreground),
        "rendered_characters": len(rendered_text),
        "rendered_lines": len(lines),
        "corpus": corpus,
        "rewrite_id": rewrite_id,
        "rewrite_depth": rewrite_depth,
    }
    return TinyStoriesRegionField(
        layout=layout,
        background=background,
        foreground=foreground,
        font=font,
        draws=operations,
        source_parameters=TinyStoriesRenderParameters(
            story_index=story_index,
            rendition=int(_draw(sample_identity, source.sampling_seed, 7)),
            text=rendered_text,
            corpus=corpus,
            rewrite_id=rewrite_id,
            rewrite_depth=rewrite_depth,
            render_parameters_json=json.dumps(
                parameters, separators=(",", ":"), sort_keys=True
            ),
        ),
        device=source.device,
        dtype=source.dtype,
    )


def render_field(
    source: TinyStoriesRenderSource,
    sample_key: object,
) -> TinyStoriesRenderedField:
    """Materialize a page only for the fixed-depth reference data path."""

    field = prepare_region_field(source, sample_key)
    return TinyStoriesRenderedField(
        pixels=field.sample_region(
            0,
            0,
            field.layout.height,
            field.layout.width,
        ),
        layout=field.layout,
        source_parameters=field.source_parameters,
    )


def _render_document(
    source: TinyStoriesRenderSource,
    sample_key: object,
) -> CoefficientDocument:
    field = render_field(source, sample_key)
    height = field.layout.height
    width = field.layout.width
    pixels = field.pixels.view(height * width, field.layout.channels)
    bands = analyze_single_scanlines(
        lambda start, stop: pixels[start:stop],
        shape=(height, width),
        levels=field.layout.levels,
        maximum_points_per_call=height * width,
    )
    return CoefficientDocument(
        bricks=pack_packed_subbands(bands, (field.layout,)),
        layout=field.layout,
        source_parameters=field.source_parameters,
    )


def prepare(
    source: TinyStoriesRenderSource,
    sample_keys: tuple[object, ...],
) -> CoefficientBatch:
    """Run the keyed text program and publish packed coefficient documents."""

    return pack_documents(
        tuple(_render_document(source, key) for key in sample_keys)
    )


__all__ = [
    "TinyStoriesRenderParameters",
    "TinyStoriesRenderedField",
    "TinyStoriesRegionField",
    "TinyStoriesRenderSource",
    "open_source",
    "prepare",
    "prepare_region_field",
    "render_field",
]
