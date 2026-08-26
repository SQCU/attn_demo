"""Construction-time packing of text layout and glyph operands."""

import torch

from src.data.image_pattern_synthesis import ImagePatternShaderBinding
from src.data.text_sparse_scene import pack_layout_distribution

DESCRIPTOR_WIDTH = 32


def pack_integer_artifact(
    glyphs,
    background_styles,
    foreground_rgb,
    policy_integer_values,
    candidate_scale_values,
    candidate_scale_offsets,
):
    font_size_values = glyphs.font_sizes.reshape(-1).tolist()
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
    dense_alpha = torch.zeros(
        int(dense_offsets[-1]), dtype=torch.int64
    )
    sparse_counts = glyphs.glyph_phase_coverage_offsets.diff().to(
        torch.int64
    )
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
    arrays = (
        glyphs.font_sizes,
        glyphs.glyph_advances_q6,
        glyphs.pair_advances_q6,
        glyphs.glyph_layout_boxes,
        glyphs.glyph_phase_boxes,
        glyphs.glyph_phase_coverage_offsets,
        glyphs.coverage_y,
        glyphs.coverage_x,
        glyphs.coverage_alpha,
        torch.empty(0, dtype=torch.int64),
        background_styles,
        foreground_rgb,
        descending_size_order,
        policy_integer_values,
        candidate_scale_values,
        candidate_scale_offsets,
        dense_offsets,
        dense_alpha,
    )
    offsets = []
    cursor = DESCRIPTOR_WIDTH
    flattened = []
    for values in arrays:
        values = values.reshape(-1).to(torch.int64)
        offsets.append(cursor)
        cursor += values.numel()
        flattened.append(values)
    descriptor = torch.zeros(DESCRIPTOR_WIDTH, dtype=torch.int64)
    descriptor[:4] = torch.tensor(
        (glyphs.size_count, glyphs.face_count, glyphs.codepoint_count, glyphs.phase_count)
    )
    descriptor[4:16] = torch.tensor(offsets[:12])
    descriptor[16:19] = torch.tensor((0, background_styles.numel(), foreground_rgb.shape[0]))
    descriptor[22] = offsets[12]
    descriptor[23] = policy_integer_values.shape[0]
    descriptor[24] = offsets[13]
    descriptor[27] = offsets[14]
    descriptor[28] = offsets[15]
    descriptor[29] = offsets[16]
    descriptor[30] = offsets[17]
    return torch.cat((descriptor, *flattened))


def binding(device, source) -> ImagePatternShaderBinding:
    policies = pack_layout_distribution(
        source.layout_distribution,
        device="cpu",
        integer_dtype=torch.int64,
        scalar_dtype=torch.float32,
    )
    artifact = pack_integer_artifact(
        source.glyphs,
        source.background_styles,
        source.foreground_rgb,
        policies.integer_values,
        policies.candidate_scale_values,
        policies.candidate_scale_offsets,
    ).to(device, non_blocking=True)
    artifact[19] = source.chromatic_delay_pixels.numel()
    artifact[20] = round(source.chromatic_contrast * 65536.0)
    artifact[21] = 1 if source.background_style_weighted else 0
    common_float_count = 2 + source.chromatic_delay_pixels.numel()
    policy_float_offset = common_float_count
    background_threshold_offset = (
        policy_float_offset + policies.float_values.numel()
    )
    artifact[25] = policy_float_offset
    artifact[26] = background_threshold_offset
    floats = torch.cat((
        torch.tensor(
            (source.chromatic_contrast, source.chromatic_probability),
            dtype=torch.float32,
        ),
        source.chromatic_delay_pixels.to(torch.float32),
        policies.float_values.reshape(-1),
        source.background_style_thresholds.to(torch.float32),
    )).to(device, non_blocking=True)
    return ImagePatternShaderBinding(
        operation=torch.ops.attn_demo_sparse_renderer.text,
        float_values=floats,
        integer_values=artifact,
        sampling_seed=source.sampling_seed,
    )

__all__ = ["binding", "pack_integer_artifact"]
