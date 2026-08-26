"""Explicit operands shared by text authoring and sparse glyph queries."""

from typing import NamedTuple

import torch

from .image_pattern_synthesis import ImagePatternShaderBinding
from .text_sparse_scene import pack_layout_distribution


class TextSceneArtifact(NamedTuple):
    font_sizes: torch.Tensor
    glyph_advances_q6: torch.Tensor
    pair_advances_q6: torch.Tensor
    glyph_phase_boxes: torch.Tensor
    dense_coverage_offsets: torch.Tensor
    dense_coverage_alpha: torch.Tensor
    background_styles: torch.Tensor
    foreground_rgb: torch.Tensor
    descending_size_order: torch.Tensor
    policy_integers: torch.Tensor
    policy_floats: torch.Tensor
    background_thresholds: torch.Tensor
    candidate_scales: torch.Tensor
    candidate_scale_offsets: torch.Tensor
    chromatic_delays: torch.Tensor
    chromatic_probability: torch.Tensor
    chromatic_contrast: torch.Tensor
    weighted_backgrounds: torch.Tensor


def lower_text_scene_artifact(
    device: torch.device,
    source: object,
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
    phase_widths = phase_boxes[:, 4].clamp_min(0)
    phase_heights = phase_boxes[:, 5].clamp_min(0)
    dense_counts = phase_widths * phase_heights
    dense_offsets = torch.cat((
        torch.zeros(1, dtype=torch.int64),
        dense_counts.cumsum(0),
    ))
    dense_alpha = torch.zeros(int(dense_offsets[-1]), dtype=torch.int64)
    sparse_counts = glyphs.glyph_phase_coverage_offsets.diff().to(torch.int64)
    sparse_phases = torch.repeat_interleave(
        torch.arange(phase_boxes.shape[0], dtype=torch.int64),
        sparse_counts,
    )
    dense_positions = (
        dense_offsets.index_select(0, sparse_phases)
        + glyphs.coverage_y.to(torch.int64)
        * phase_widths.index_select(0, sparse_phases)
        + glyphs.coverage_x.to(torch.int64)
    )
    dense_alpha.index_copy_(
        0, dense_positions, glyphs.coverage_alpha.to(torch.int64)
    )

    def device_tensor(values: torch.Tensor) -> torch.Tensor:
        return values.to(device, non_blocking=True)

    return TextSceneArtifact(
        font_sizes=device_tensor(font_sizes.to(torch.int64)),
        glyph_advances_q6=device_tensor(
            glyphs.glyph_advances_q6.reshape(-1).to(torch.int64)
        ),
        pair_advances_q6=device_tensor(
            glyphs.pair_advances_q6.reshape(-1).to(torch.int64)
        ),
        glyph_phase_boxes=device_tensor(phase_boxes),
        dense_coverage_offsets=device_tensor(dense_offsets),
        dense_coverage_alpha=device_tensor(dense_alpha),
        background_styles=device_tensor(
            source.background_styles.reshape(-1).to(torch.int64)
        ),
        foreground_rgb=device_tensor(
            source.foreground_rgb.reshape(-1, 3).to(torch.int64)
        ),
        descending_size_order=device_tensor(descending_size_order),
        policy_integers=device_tensor(policies.integer_values),
        policy_floats=device_tensor(policies.float_values),
        background_thresholds=device_tensor(
            source.background_style_thresholds.to(torch.float32)
        ),
        candidate_scales=device_tensor(policies.candidate_scale_values),
        candidate_scale_offsets=device_tensor(
            policies.candidate_scale_offsets
        ),
        chromatic_delays=device_tensor(
            source.chromatic_delay_pixels.to(torch.float32)
        ),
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
        weighted_backgrounds=torch.tensor(
            (1 if source.background_style_weighted else 0,),
            dtype=torch.int64,
            device=device,
        ),
    )


def empty_text_scene_artifact(device: torch.device) -> TextSceneArtifact:
    i64 = torch.empty(0, dtype=torch.int64, device=device)
    f32 = torch.empty(0, dtype=torch.float32, device=device)
    return TextSceneArtifact(
        i64, i64, i64, i64, i64, i64, i64, i64, i64,
        i64, f32, f32, i64, i64, f32, f32, f32, i64,
    )


def text_scene_artifact_operands(
    artifact: TextSceneArtifact,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    match artifact:
        case TextSceneArtifact(
            font_sizes,
            glyph_advances_q6,
            pair_advances_q6,
            glyph_phase_boxes,
            dense_coverage_offsets,
            dense_coverage_alpha,
            background_styles,
            foreground_rgb,
            descending_size_order,
            policy_integers,
            policy_floats,
            background_thresholds,
            candidate_scales,
            candidate_scale_offsets,
            chromatic_delays,
            chromatic_probability,
            chromatic_contrast,
            weighted_backgrounds,
        ):
            return (
                (
                    policy_floats,
                    background_thresholds,
                    chromatic_delays,
                    chromatic_probability,
                    chromatic_contrast,
                ),
                (
                    font_sizes,
                    glyph_advances_q6,
                    pair_advances_q6,
                    glyph_phase_boxes,
                    dense_coverage_offsets,
                    dense_coverage_alpha,
                    background_styles,
                    foreground_rgb,
                    descending_size_order,
                    policy_integers,
                    candidate_scales,
                    candidate_scale_offsets,
                    weighted_backgrounds,
                ),
            )


def text_scene_artifact_from_operands(
    float_values: list[torch.Tensor],
    integer_values: list[torch.Tensor],
) -> TextSceneArtifact:
    match float_values, integer_values:
        case (
            [
                policy_floats,
                background_thresholds,
                chromatic_delays,
                chromatic_probability,
                chromatic_contrast,
            ],
            [
                font_sizes,
                glyph_advances_q6,
                pair_advances_q6,
                glyph_phase_boxes,
                dense_coverage_offsets,
                dense_coverage_alpha,
                background_styles,
                foreground_rgb,
                descending_size_order,
                policy_integers,
                candidate_scales,
                candidate_scale_offsets,
                weighted_backgrounds,
            ],
        ):
            return TextSceneArtifact(
                font_sizes,
                glyph_advances_q6,
                pair_advances_q6,
                glyph_phase_boxes,
                dense_coverage_offsets,
                dense_coverage_alpha,
                background_styles,
                foreground_rgb,
                descending_size_order,
                policy_integers,
                policy_floats,
                background_thresholds,
                candidate_scales,
                candidate_scale_offsets,
                chromatic_delays,
                chromatic_probability,
                chromatic_contrast,
                weighted_backgrounds,
            )
        case _:
            raise ValueError("text scene artifact operand arity mismatch")


def text_scene_binding(
    artifact: TextSceneArtifact,
    sampling_seed: int,
) -> ImagePatternShaderBinding:
    float_values, integer_values = text_scene_artifact_operands(artifact)
    return ImagePatternShaderBinding(
        operation=torch.ops.attn_demo_sparse_renderer.text,
        float_values=float_values,
        integer_values=integer_values,
        sampling_seed=sampling_seed,
    )


__all__ = [
    "TextSceneArtifact",
    "empty_text_scene_artifact",
    "lower_text_scene_artifact",
    "text_scene_artifact_from_operands",
    "text_scene_binding",
    "text_scene_artifact_operands",
]
