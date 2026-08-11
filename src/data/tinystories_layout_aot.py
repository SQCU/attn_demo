"""Explicit loader and tensor ABI for native TinyStories corpus gather."""

import hashlib
import json
from pathlib import Path
import platform
import sys

import torch


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIRECTORY = ROOT / "native" / "artifacts"
MANIFEST = ARTIFACT_DIRECTORY / "tinystories_layout_manifest.json"


def artifact_key() -> str:
    cuda = "cpu" if torch.version.cuda is None else f"cu{torch.version.cuda}"
    return "-".join((
        sys.platform,
        platform.machine().lower(),
        f"torch{torch.__version__.split('+', 1)[0]}",
        cuda,
        f"cxx11abi{int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
    )).replace("/", "_")


def load_tinystories_layout_artifact() -> Path:
    manifest = json.loads(MANIFEST.read_text())
    entry = manifest["artifacts"][artifact_key()]
    artifact = ARTIFACT_DIRECTORY / str(entry["path"])
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != entry["sha256"]:
        raise RuntimeError("TinyStories layout artifact digest disagrees")
    torch.ops.load_library(str(artifact))
    return artifact


def select_and_gather_tinystories(
    mirror_bytes: torch.Tensor,
    rewrite_bytes: torch.Tensor,
    mirror_spans: torch.Tensor,
    rewrite_spans: torch.Tensor,
    mirror_identities: torch.Tensor,
    rewrite_identities: torch.Tensor,
    rewrite_variants_source: torch.Tensor,
    rewrite_depths_source: torch.Tensor,
    sample_ids: torch.Tensor,
    kind_ids: torch.Tensor,
    text_kind: int,
    sampling_seed: int,
    output_bytes: torch.Tensor,
    output_offsets: torch.Tensor,
    family_ids: torch.Tensor,
    family_indices: torch.Tensor,
    rewrite_variants: torch.Tensor,
    rewrite_depths: torch.Tensor,
    content_identities: torch.Tensor,
    required_bytes: torch.Tensor,
    capacity_overflow: torch.Tensor,
) -> None:
    """Gather one packed corpus batch into caller-owned tensor arenas."""

    torch.ops.attn_demo_tinystories.select_and_gather(
        mirror_bytes,
        rewrite_bytes,
        mirror_spans,
        rewrite_spans,
        mirror_identities,
        rewrite_identities,
        rewrite_variants_source,
        rewrite_depths_source,
        sample_ids,
        kind_ids,
        text_kind,
        sampling_seed,
        output_bytes,
        output_offsets,
        family_ids,
        family_indices,
        rewrite_variants,
        rewrite_depths,
        content_identities,
        required_bytes,
        capacity_overflow,
    )


def layout_sparse_tinystories_pages(
    record_bytes: torch.Tensor,
    record_offsets: torch.Tensor,
    family_ids: torch.Tensor,
    sample_ids: torch.Tensor,
    kind_ids: torch.Tensor,
    text_kind: int,
    image_sizes: torch.Tensor,
    font_sizes: torch.Tensor,
    glyph_advances_q6: torch.Tensor,
    pair_advances_q6: torch.Tensor,
    glyph_layout_boxes: torch.Tensor,
    glyph_phase_boxes: torch.Tensor,
    glyph_phase_coverage_offsets: torch.Tensor,
    coverage_y: torch.Tensor,
    coverage_x: torch.Tensor,
    coverage_alpha: torch.Tensor,
    text_block_counts: torch.Tensor,
    background_styles: torch.Tensor,
    solid_background_rgb: torch.Tensor,
    checkerboard_rgb: torch.Tensor,
    checkerboard_cycles: torch.Tensor,
    foreground_rgb: torch.Tensor,
    chromatic_delay_pixels: torch.Tensor,
    chromatic_contrast: float,
    sampling_seed: int,
    line_spacing_ratio: float,
    margin_fraction: float,
    minimum_margin: int,
    record_capacity_overflow: torch.Tensor,
    output_float_parameters: torch.Tensor,
    output_integer_values: torch.Tensor,
    output_integer_offsets: torch.Tensor,
    output_artifact_ids: torch.Tensor,
    required_integer_capacity: torch.Tensor,
    capacity_overflow: torch.Tensor,
) -> None:
    """Lay out packed sparse text pages into caller-owned integer arenas."""

    torch.ops.attn_demo_tinystories.layout_sparse_pages(
        record_bytes,
        record_offsets,
        family_ids,
        sample_ids,
        kind_ids,
        text_kind,
        image_sizes,
        font_sizes,
        glyph_advances_q6,
        pair_advances_q6,
        glyph_layout_boxes,
        glyph_phase_boxes,
        glyph_phase_coverage_offsets,
        coverage_y,
        coverage_x,
        coverage_alpha,
        text_block_counts,
        background_styles,
        solid_background_rgb,
        checkerboard_rgb,
        checkerboard_cycles,
        foreground_rgb,
        chromatic_delay_pixels,
        chromatic_contrast,
        sampling_seed,
        line_spacing_ratio,
        margin_fraction,
        minimum_margin,
        record_capacity_overflow,
        output_float_parameters,
        output_integer_values,
        output_integer_offsets,
        output_artifact_ids,
        required_integer_capacity,
        capacity_overflow,
    )


__all__ = [
    "artifact_key",
    "load_tinystories_layout_artifact",
    "layout_sparse_tinystories_pages",
    "select_and_gather_tinystories",
]
