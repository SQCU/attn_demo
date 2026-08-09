"""Source-open font outline compilation into packed analytic tensor slabs."""

from dataclasses import dataclass
import math
from pathlib import Path

from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTCollection, TTFont
import torch


ASCII_GLYPH_COUNT = 128


class _SegmentPen(BasePen):
    def __init__(self, glyph_set, tolerance: float) -> None:
        super().__init__(glyph_set)
        self.tolerance = tolerance
        self.segments: list[tuple[float, float, float, float]] = []
        self.contour_start = None

    def _moveTo(self, point) -> None:
        self.contour_start = point

    def _lineTo(self, point) -> None:
        start = self._getCurrentPoint()
        self.segments.append((*start, *point))

    def _curveToOne(self, first, second, stop) -> None:
        start = self._getCurrentPoint()
        length = sum(math.dist(left, right) for left, right in (
            (start, first), (first, second), (second, stop)
        ))
        steps = max(1, math.ceil(length / self.tolerance))
        prior = start
        for step in range(1, steps + 1):
            t = step / steps
            u = 1.0 - t
            point = (
                u**3 * start[0]
                + 3.0 * u * u * t * first[0]
                + 3.0 * u * t * t * second[0]
                + t**3 * stop[0],
                u**3 * start[1]
                + 3.0 * u * u * t * first[1]
                + 3.0 * u * t * t * second[1]
                + t**3 * stop[1],
            )
            self.segments.append((*prior, *point))
            prior = point

    def _qCurveToOne(self, control, stop) -> None:
        start = self._getCurrentPoint()
        length = math.dist(start, control) + math.dist(control, stop)
        steps = max(1, math.ceil(length / self.tolerance))
        prior = start
        for step in range(1, steps + 1):
            t = step / steps
            u = 1.0 - t
            point = (
                u * u * start[0] + 2.0 * u * t * control[0] + t * t * stop[0],
                u * u * start[1] + 2.0 * u * t * control[1] + t * t * stop[1],
            )
            self.segments.append((*prior, *point))
            prior = point

    def _closePath(self) -> None:
        current = self._getCurrentPoint()
        if self.contour_start is not None and current != self.contour_start:
            self.segments.append((*current, *self.contour_start))
        self.contour_start = None

    def _endPath(self) -> None:
        self.contour_start = None


@dataclass(frozen=True, slots=True)
class PackedGlyphOutlineSlabs:
    """All configured ASCII faces in one DLPack-compatible tensor program."""

    segment_values: torch.Tensor
    glyph_segment_offsets: torch.Tensor
    advances: torch.Tensor
    bounds: torch.Tensor
    units_per_em: torch.Tensor
    ascents: torch.Tensor
    layout_advances: torch.Tensor
    layout_bounds: torch.Tensor
    layout_units_per_em: torch.Tensor
    layout_ascents: torch.Tensor

    def dlpack_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.segment_values,
            self.glyph_segment_offsets,
            self.advances,
            self.bounds,
            self.units_per_em,
            self.ascents,
            self.layout_advances,
            self.layout_bounds,
            self.layout_units_per_em,
            self.layout_ascents,
        )


def _open_font(path: Path):
    if path.suffix.lower() in {".ttc", ".otc"}:
        collection = TTCollection(path, lazy=True)
        return collection.fonts[0], collection
    return TTFont(path, lazy=True), None


def compile_glyph_outline_slabs(
    font_paths: tuple[str, ...],
    *,
    device: torch.device,
    flattening_tolerance_font_units: float = 4.0,
) -> PackedGlyphOutlineSlabs:
    """Compile ASCII cmap outlines once; runtime borrows only tensor slabs."""

    segments = []
    offsets = [0]
    advances = []
    bounds = []
    units = []
    ascents = []
    for font_path in font_paths:
        font, owner = _open_font(Path(font_path))
        try:
            glyph_set = font.getGlyphSet()
            cmap = font.getBestCmap() or {}
            metrics = font["hmtx"].metrics
            units_per_em = int(font["head"].unitsPerEm)
            units.append(units_per_em)
            ascents.append(float(font["hhea"].ascent))
            face_advances = []
            face_bounds = []
            fallback = cmap.get(ord("?"), ".notdef")
            for codepoint in range(ASCII_GLYPH_COUNT):
                glyph_name = cmap.get(codepoint, fallback)
                pen = _SegmentPen(
                    glyph_set, flattening_tolerance_font_units
                )
                glyph_set[glyph_name].draw(pen)
                glyph_segments = pen.segments
                segments.extend(glyph_segments)
                offsets.append(len(segments))
                face_advances.append(float(metrics[glyph_name][0]))
                if glyph_segments:
                    coordinates = tuple(
                        value for segment in glyph_segments for value in segment
                    )
                    xs = coordinates[0::2]
                    ys = coordinates[1::2]
                    face_bounds.append((min(xs), min(ys), max(xs), max(ys)))
                else:
                    face_bounds.append((0.0, 0.0, 0.0, 0.0))
            advances.append(face_advances)
            bounds.append(face_bounds)
        finally:
            font.close()
            if owner is not None:
                owner.close()
    layout_advances = torch.tensor(
        advances, dtype=torch.float32, pin_memory=True
    )
    layout_bounds = torch.tensor(
        bounds, dtype=torch.float32, pin_memory=True
    )
    layout_units = torch.tensor(
        units, dtype=torch.float32, pin_memory=True
    )
    layout_ascents = torch.tensor(
        ascents, dtype=torch.float32, pin_memory=True
    )
    return PackedGlyphOutlineSlabs(
        segment_values=torch.tensor(
            segments, dtype=torch.float32, device=device
        ).reshape(-1, 4),
        glyph_segment_offsets=torch.tensor(
            offsets, dtype=torch.int64, device=device
        ),
        advances=layout_advances.to(device, non_blocking=True),
        bounds=layout_bounds.to(device, non_blocking=True),
        units_per_em=layout_units.to(device, non_blocking=True),
        ascents=layout_ascents.to(device, non_blocking=True),
        layout_advances=layout_advances,
        layout_bounds=layout_bounds,
        layout_units_per_em=layout_units,
        layout_ascents=layout_ascents,
    )


__all__ = [
    "ASCII_GLYPH_COUNT",
    "PackedGlyphOutlineSlabs",
    "compile_glyph_outline_slabs",
]
