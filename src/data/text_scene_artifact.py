"""Explicit operands shared by text authoring and sparse glyph queries.

The slab lowering is recovered from e2f3a8c7.  The deleted image-pattern
shader binding is intentionally not restored; current source integration owns
operation selection as pure data outside the model.
"""

from typing import NamedTuple

import torch

from .text_sparse_scene import TextLayoutDistribution, pack_layout_distribution
from .tinystories_glyph_coverage import PackedGlyphCoverageSlabs


class TextSceneAuthority(NamedTuple):
    """Pure glyph/layout/chromatic operands; background is a separate case."""

    glyphs: PackedGlyphCoverageSlabs
    layout_distribution: TextLayoutDistribution
    foreground_rgb: torch.Tensor
    chromatic_delay_pixels: torch.Tensor
    chromatic_probability: float
    chromatic_contrast: float


class TextSceneArtifact(NamedTuple):
    font_sizes: torch.Tensor
    glyph_advances_q6: torch.Tensor
    pair_advances_q6: torch.Tensor
    glyph_phase_boxes: torch.Tensor
    glyph_phase_coverage_offsets: torch.Tensor
    coverage_y: torch.Tensor
    coverage_x: torch.Tensor
    coverage_alpha: torch.Tensor
    foreground_rgb: torch.Tensor
    descending_size_order: torch.Tensor
    policy_integers: torch.Tensor
    policy_floats: torch.Tensor
    candidate_scales: torch.Tensor
    candidate_scale_offsets: torch.Tensor
    chromatic_delays: torch.Tensor
    chromatic_probability: torch.Tensor
    chromatic_contrast: torch.Tensor
    maximum_codepoint_coverage_counts: torch.Tensor
    maximum_codepoint_coverage_count: int


def lower_text_scene_artifact(
    device: torch.device,
    source: TextSceneAuthority,
) -> TextSceneArtifact:
    """Lower glyph coverage and layout policy into named device operands."""

    policies = pack_layout_distribution(
        source.layout_distribution,
        device="cpu",
        integer_dtype=torch.int64,
        scalar_dtype=torch.float32,
    )
    glyphs = source.glyphs
    font_sizes = glyphs.font_sizes.reshape(-1)
    font_size_values = font_sizes.tolist()
    descending_size_order = torch.tensor(
        sorted(
            range(len(font_size_values)),
            key=lambda index: (-font_size_values[index], index),
        ),
        dtype=torch.int64,
    )
    phase_boxes = glyphs.glyph_phase_boxes.reshape(-1, 6).to(torch.int64)
    coverage_offsets = glyphs.glyph_phase_coverage_offsets.reshape(-1).to(
        torch.int64
    )
    phase_coverage_counts = coverage_offsets.diff().reshape(
        glyphs.face_count * glyphs.size_count,
        glyphs.codepoint_count,
        glyphs.phase_count,
    )
    maximum_codepoint_coverage_counts = phase_coverage_counts.amax(dim=(0, 2))

    return TextSceneArtifact(
        font_sizes=font_sizes.to(device, dtype=torch.int64, non_blocking=True),
        glyph_advances_q6=(
            glyphs.glyph_advances_q6.reshape(-1).to(torch.int64)
        ).to(device, non_blocking=True),
        pair_advances_q6=(
            glyphs.pair_advances_q6.reshape(-1).to(torch.int64)
        ).to(device, non_blocking=True),
        glyph_phase_boxes=phase_boxes.to(device, non_blocking=True),
        glyph_phase_coverage_offsets=coverage_offsets.to(
            device, non_blocking=True
        ),
        coverage_y=glyphs.coverage_y.reshape(-1).to(device, non_blocking=True),
        coverage_x=glyphs.coverage_x.reshape(-1).to(device, non_blocking=True),
        coverage_alpha=glyphs.coverage_alpha.reshape(-1).to(
            device, non_blocking=True
        ),
        foreground_rgb=(
            source.foreground_rgb.reshape(-1, 3).to(torch.int64)
        ).to(device, non_blocking=True),
        descending_size_order=descending_size_order.to(device, non_blocking=True),
        policy_integers=policies.integer_values.to(device, non_blocking=True),
        policy_floats=policies.float_values.to(device, non_blocking=True),
        candidate_scales=policies.candidate_scale_values.to(
            device, non_blocking=True
        ),
        candidate_scale_offsets=(
            policies.candidate_scale_offsets
        ).to(device, non_blocking=True),
        chromatic_delays=(
            source.chromatic_delay_pixels.to(torch.float32)
        ).to(device, non_blocking=True),
        chromatic_probability=torch.tensor(
            (source.chromatic_probability,),
            dtype=torch.float32,
            device=device,
        ),
        chromatic_contrast=torch.tensor(
            (source.chromatic_contrast,),
            dtype=torch.float32,
            device=device,
        ),
        maximum_codepoint_coverage_counts=maximum_codepoint_coverage_counts,
        maximum_codepoint_coverage_count=int(
            maximum_codepoint_coverage_counts.max()
        ),
    )


__all__ = [
    "TextSceneArtifact",
    "TextSceneAuthority",
    "lower_text_scene_artifact",
]
