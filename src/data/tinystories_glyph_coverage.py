"""Identity-verified sparse glyph coverage and exact BASIC shaping tensors."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch


TINYSTORIES_GLYPH_COVERAGE_FORMAT = (
    "attn_demo_tinystories_sparse_glyph_coverage_v1"
)


def _stream_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


_DTYPES = {
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
}


@dataclass(frozen=True, slots=True)
class PackedGlyphCoverageSlabs:
    """Mmap-backed tensors consumed directly by the native text program."""

    font_sizes: torch.Tensor
    glyph_advances_q6: torch.Tensor
    pair_advances_q6: torch.Tensor
    glyph_layout_boxes: torch.Tensor
    glyph_phase_boxes: torch.Tensor
    glyph_phase_coverage_offsets: torch.Tensor
    coverage_y: torch.Tensor
    coverage_x: torch.Tensor
    coverage_alpha: torch.Tensor
    face_count: int
    size_count: int
    codepoint_start: int
    codepoint_count: int
    phase_count: int
    artifact_identity: str

    def dlpack_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.font_sizes,
            self.glyph_advances_q6,
            self.pair_advances_q6,
            self.glyph_layout_boxes,
            self.glyph_phase_boxes,
            self.glyph_phase_coverage_offsets,
            self.coverage_y,
            self.coverage_x,
            self.coverage_alpha,
        )


def open_glyph_coverage_artifact(
    manifest_path: Path,
) -> PackedGlyphCoverageSlabs:
    """Open one explicit artifact; never inspect or parse a runtime font."""

    manifest_path = manifest_path.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != TINYSTORIES_GLYPH_COVERAGE_FORMAT:
        raise ValueError("TinyStories glyph coverage artifact format is unsupported")
    root = manifest_path.parent
    arrays = manifest["arrays"]

    def mapped(name: str) -> torch.Tensor:
        descriptor = arrays[name]
        dtype = _DTYPES[str(descriptor["dtype"])]
        shape = tuple(int(value) for value in descriptor["shape"])
        count = 1
        for dimension in shape:
            count *= dimension
        path = root / str(descriptor["file"])
        byte_size = count * torch.empty((), dtype=dtype).element_size()
        if path.stat().st_size != byte_size or byte_size != int(
            descriptor["byte_size"]
        ):
            raise RuntimeError(f"glyph coverage tensor has wrong size: {path}")
        if _stream_sha256(path) != str(descriptor["sha256"]):
            raise RuntimeError(f"glyph coverage tensor identity disagrees: {path}")
        return torch.from_file(
            str(path), shared=False, size=count, dtype=dtype
        ).view(shape)

    return PackedGlyphCoverageSlabs(
        font_sizes=mapped("font_sizes"),
        glyph_advances_q6=mapped("glyph_advances_q6"),
        pair_advances_q6=mapped("pair_advances_q6"),
        glyph_layout_boxes=mapped("glyph_layout_boxes"),
        glyph_phase_boxes=mapped("glyph_phase_boxes"),
        glyph_phase_coverage_offsets=mapped(
            "glyph_phase_coverage_offsets"
        ),
        coverage_y=mapped("coverage_y"),
        coverage_x=mapped("coverage_x"),
        coverage_alpha=mapped("coverage_alpha"),
        face_count=int(manifest["face_count"]),
        size_count=int(manifest["size_count"]),
        codepoint_start=int(manifest["codepoint_start"]),
        codepoint_count=int(manifest["codepoint_count"]),
        phase_count=int(manifest["phase_count"]),
        artifact_identity=str(manifest["artifact_identity"]),
    )


__all__ = [
    "PackedGlyphCoverageSlabs",
    "TINYSTORIES_GLYPH_COVERAGE_FORMAT",
    "open_glyph_coverage_artifact",
]
