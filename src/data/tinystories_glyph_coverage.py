"""Dataset-service loader for the proven sparse TinyStories glyph slabs."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from typing import NamedTuple

import torch

from .dataset_service import (
    DatasetClient,
)
from .tinystories_artifacts import (
    exact_tinystories_blob,
    fetch_tinystories_tensor_slabs,
    read_exact_tinystories_manifest,
    TinyStoriesTensorSlab,
)


TINYSTORIES_GLYPH_COVERAGE_FORMAT = (
    "attn_demo_tinystories_sparse_glyph_coverage_v1"
)
TINYSTORIES_GLYPH_COVERAGE_IDENTITY = (
    "a1e0d71d2214981f9e43cd1b81f188c6e01a7a57883cd8c9cfda3a0aa206d402"
)
TINYSTORIES_GLYPH_MANIFEST_BLOB = (
    "tinystories_glyph_coverage_pillow_basic_v1_manifest.json"
)
TINYSTORIES_GLYPH_MANIFEST_IDENTITY = (
    "8f3ba451dd0416efd831f123fff4d3065d40156c10fbde13a815cb3552e8453d"
)
MAXIMUM_TINYSTORIES_GLYPH_MANIFEST_BYTES = 1 << 20


class PackedGlyphCoverageSlabs(NamedTuple):
    """Exact BASIC-shaping and sparse-coverage tensors from one artifact."""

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


def _dtype(name: str) -> torch.dtype:
    match name:
        case "int16":
            return torch.int16
        case "int32":
            return torch.int32
        case "int64":
            return torch.int64
        case "uint8":
            return torch.uint8
        case unsupported:
            raise ValueError(f"unsupported TinyStories glyph dtype {unsupported!r}")


def _slab_descriptor(
    dataset: DatasetClient,
    name: str,
    values: object,
) -> TinyStoriesTensorSlab:
    match values:
        case {
            "byte_size": int() as byte_size,
            "dtype": str() as dtype_name,
            "file": str() as blob_name,
            "sha256": str() as sha256,
            "shape": list() as dimensions,
            **remaining,
        } if not remaining and type(byte_size) is int:
            dtype = _dtype(dtype_name)
            shape = tuple(dimensions)
        case malformed:
            raise TypeError(f"malformed TinyStories glyph slab {name!r}: {malformed!r}")
    if (
        not shape
        or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
    ):
        raise ValueError(f"invalid TinyStories glyph slab shape {name!r}: {shape!r}")
    scalar_count = 1
    for dimension in shape:
        scalar_count *= dimension
    blob = exact_tinystories_blob(dataset, blob_name)
    if (
        byte_size != scalar_count * torch.empty((), dtype=dtype).element_size()
        or blob.byte_length != byte_size
        or blob.sha256 != sha256
    ):
        raise ValueError(
            f"TinyStories glyph slab {name!r} differs from its dataset blob"
        )
    return TinyStoriesTensorSlab(name, blob, dtype, shape)


def _font_identity(values: object) -> tuple[str, str]:
    match values:
        case {
            "source_name": str() as source_name,
            "source_sha256": str() as source_sha256,
            **remaining,
        } if not remaining:
            return source_name, source_sha256
        case malformed:
            raise TypeError(f"malformed TinyStories glyph font identity {malformed!r}")


def load_tinystories_glyph_coverage(
    dataset: DatasetClient,
    manifest_blob: str,
    *,
    pin_memory: bool,
) -> PackedGlyphCoverageSlabs:
    """Fetch the exact historical glyph slabs from any immutable replica."""

    manifest = read_exact_tinystories_manifest(
        dataset,
        manifest_blob,
        expected_sha256=TINYSTORIES_GLYPH_MANIFEST_IDENTITY,
        maximum_byte_length=MAXIMUM_TINYSTORIES_GLYPH_MANIFEST_BYTES,
    )
    match manifest.values:
        case {
            "arrays": Mapping() as arrays,
            "artifact_identity": str() as artifact_identity,
            "codepoint_count": int() as codepoint_count,
            "codepoint_start": int() as codepoint_start,
            "face_count": int() as face_count,
            "font_sizes_px": list() as font_sizes_px,
            "fonts": list() as font_values,
            "format": "attn_demo_tinystories_sparse_glyph_coverage_v1",
            "freetype_version": str() as freetype_version,
            "layout_engine": "Pillow.ImageFont.Layout.BASIC",
            "phase_count": int() as phase_count,
            "pillow_version": str() as pillow_version,
            "raqm_available_at_build": False,
            "size_count": int() as size_count,
            "validation_candidate_count": 4096,
            **remaining,
        } if not remaining:
            pass
        case malformed:
            raise TypeError(
                f"unsupported TinyStories glyph manifest {malformed!r}"
            )
    fonts = tuple(_font_identity(values) for values in font_values)
    if (
        type(face_count) is not int
        or type(size_count) is not int
        or type(codepoint_start) is not int
        or type(codepoint_count) is not int
        or type(phase_count) is not int
        or face_count != 4
        or size_count != 3
        or codepoint_start != 32
        or codepoint_count != 95
        or phase_count != 64
        or tuple(font_sizes_px) != (28, 32, 36)
        or tuple(name for name, _ in fonts)
        != ("Arial.ttf", "Verdana.ttf", "Courier New.ttf", "Avenir Next.ttc")
    ):
        raise ValueError("TinyStories glyph manifest geometry is not the proven artifact")
    expected_names = tuple(PackedGlyphCoverageSlabs._fields[:9])
    if frozenset(arrays) != frozenset(expected_names):
        raise ValueError(
            f"TinyStories glyph manifest has different slabs: {tuple(arrays)!r}"
        )
    descriptors = tuple(
        _slab_descriptor(dataset, name, arrays[name]) for name in expected_names
    )
    identity = hashlib.sha256()
    identity.update(TINYSTORIES_GLYPH_COVERAGE_FORMAT.encode())
    identity.update(pillow_version.encode())
    identity.update(freetype_version.encode())
    for _, sha256 in fonts:
        identity.update(bytes.fromhex(sha256))
    by_name = {item.name: item for item in descriptors}
    for name in sorted(by_name):
        identity.update(bytes.fromhex(by_name[name].blob.sha256))
    if (
        artifact_identity != TINYSTORIES_GLYPH_COVERAGE_IDENTITY
        or identity.hexdigest() != artifact_identity
    ):
        raise ValueError("TinyStories glyph artifact identity disagrees")
    tensors = fetch_tinystories_tensor_slabs(
        dataset,
        descriptors,
        pin_memory=pin_memory,
    )
    return PackedGlyphCoverageSlabs(
        *tensors,
        face_count,
        size_count,
        codepoint_start,
        codepoint_count,
        phase_count,
        artifact_identity,
    )


__all__ = [
    "load_tinystories_glyph_coverage",
    "PackedGlyphCoverageSlabs",
    "TINYSTORIES_GLYPH_COVERAGE_FORMAT",
    "TINYSTORIES_GLYPH_COVERAGE_IDENTITY",
    "TINYSTORIES_GLYPH_MANIFEST_BLOB",
    "TINYSTORIES_GLYPH_MANIFEST_IDENTITY",
]
