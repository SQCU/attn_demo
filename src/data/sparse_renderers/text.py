"""Public text authoring composed from explicit tensor relations."""

import torch
import triton

from ..text_scene_artifact import (
    lower_text_scene_artifact,
    text_scene_artifact_from_operands,
    text_scene_binding as binding,
)
from .text_bvh_triton import build_text_bvh_out
from .text_layout_segments_triton import (
    measure_text_characters_out,
    measure_text_glyphs_out,
    publish_document_word_ranges_out,
    publish_text_glyphs_out,
    publish_text_word_starts_out,
    publish_text_word_stops_out,
)
from .text_layout_triton import (
    finalize_text_documents_out,
    finalize_text_target_widths_out,
    pack_text_lines_out,
    prepare_text_documents_out,
    publish_text_glyph_counts_out,
)
from .text_layout_workspace import text_layout_workspace_from_operands


def _cuda(
    sample_ids,
    document_kind_ids,
    image_sizes,
    source_bytes,
    source_offsets,
    source_family_ids,
    document_integer_values,
    document_integer_offsets,
    renderer_float_values,
    renderer_integer_values,
    renderer_workspace_values,
    sampling_seed,
    dragon_kind,
    text_kind,
    output_parameters,
    output_artifact_ids,
):
    artifact = text_scene_artifact_from_operands(
        renderer_float_values, renderer_integer_values
    )
    workspace = text_layout_workspace_from_operands(renderer_workspace_values)
    documents = sample_ids.shape[0]
    record_capacity = source_bytes.shape[0]
    output_capacity = document_integer_values.shape[0]
    document_block = 128
    document_grid = (triton.cdiv(documents, document_block),)

    prepare_text_documents_out[document_grid](
        sample_ids,
        document_kind_ids,
        image_sizes,
        source_bytes,
        source_offsets,
        artifact.font_sizes,
        artifact.glyph_advances_q6,
        artifact.pair_advances_q6,
        artifact.background_styles,
        artifact.foreground_rgb,
        artifact.descending_size_order,
        artifact.policy_integers,
        artifact.policy_floats,
        artifact.background_thresholds,
        artifact.candidate_scales,
        artifact.candidate_scale_offsets,
        artifact.chromatic_delays,
        artifact.chromatic_probability,
        artifact.weighted_backgrounds,
        workspace.active,
        workspace.styles,
        workspace.line_heights,
        workspace.space_widths,
        workspace.target_widths,
        workspace.coordinate_bases,
        workspace.content_policies,
        workspace.div_widths,
        workspace.div_heights,
        workspace.margins,
        workspace.origin_policies,
        workspace.div_policies,
        workspace.backgrounds,
        workspace.foregrounds,
        workspace.shift_x_q16,
        workspace.shift_y_q16,
        workspace.heights,
        workspace.widths,
        workspace.record_starts,
        workspace.record_stops,
        document_integer_offsets,
        output_artifact_ids,
        documents=documents,
        output_capacity=output_capacity,
        sampling_seed=sampling_seed,
        text_kind=text_kind,
        size_count=artifact.font_sizes.shape[0],
        face_count=artifact.glyph_advances_q6.shape[0]
        // (artifact.font_sizes.shape[0] * 95),
        background_count=artifact.background_styles.shape[0],
        foreground_count=artifact.foreground_rgb.shape[0],
        chromatic_delay_count=artifact.chromatic_delays.shape[0],
        policy_count=artifact.policy_integers.shape[0] // 7,
        policy_integer_width=7,
        policy_float_width=7,
        BLOCK=document_block,
        num_warps=4,
    )

    character_block = 256
    character_grid = (triton.cdiv(record_capacity, character_block),)
    measure_text_characters_out[character_grid](
        source_bytes,
        source_offsets,
        artifact.glyph_advances_q6,
        artifact.pair_advances_q6,
        workspace.active,
        workspace.styles,
        workspace.record_starts,
        workspace.record_stops,
        workspace.character_advance_prefix_q6,
        workspace.character_pixel_prefix,
        workspace.character_word_prefix,
        record_capacity,
        documents,
        BLOCK=character_block,
        num_warps=8,
    )
    torch.cumsum(
        workspace.character_advance_prefix_q6,
        dim=0,
        out=workspace.character_advance_prefix_q6,
    )
    torch.cumsum(
        workspace.character_pixel_prefix,
        dim=0,
        out=workspace.character_pixel_prefix,
    )
    torch.cumsum(
        workspace.character_word_prefix,
        dim=0,
        out=workspace.character_word_prefix,
    )
    word_capacity = workspace.word_starts.shape[0]
    publish_text_word_starts_out[character_grid](
        source_offsets,
        workspace.active,
        workspace.record_starts,
        workspace.record_stops,
        workspace.character_word_prefix,
        workspace.word_starts,
        record_capacity,
        word_capacity,
        documents,
        BLOCK=character_block,
        num_warps=8,
    )
    publish_text_word_stops_out[character_grid](
        source_bytes,
        source_offsets,
        workspace.active,
        workspace.record_starts,
        workspace.record_stops,
        workspace.character_advance_prefix_q6,
        workspace.character_word_prefix,
        workspace.word_starts,
        workspace.word_stops,
        workspace.word_widths,
        record_capacity,
        word_capacity,
        documents,
        BLOCK=character_block,
        num_warps=8,
    )
    publish_document_word_ranges_out[document_grid](
        source_offsets,
        workspace.active,
        workspace.character_word_prefix,
        workspace.document_word_starts,
        workspace.document_word_stops,
        documents,
        BLOCK=document_block,
        num_warps=4,
    )
    finalize_text_target_widths_out[document_grid](
        workspace.character_pixel_prefix,
        workspace.active,
        workspace.record_starts,
        workspace.record_stops,
        workspace.div_widths,
        workspace.div_heights,
        workspace.line_heights,
        workspace.coordinate_bases,
        workspace.target_widths,
        documents,
        BLOCK=document_block,
        num_warps=4,
    )
    pack_text_lines_out[(documents,)](
        workspace.active,
        workspace.document_word_starts,
        workspace.document_word_stops,
        workspace.target_widths,
        workspace.space_widths,
        workspace.line_heights,
        workspace.div_heights,
        workspace.content_policies,
        workspace.record_starts,
        workspace.maximum_line_widths,
        workspace.line_counts,
        workspace.consumed_terminals,
        workspace.word_starts,
        workspace.word_stops,
        workspace.word_widths,
        workspace.word_lines,
        workspace.line_starts,
        documents,
        word_capacity,
        num_warps=1,
    )
    finalize_text_documents_out[document_grid](
        sample_ids,
        workspace.active,
        workspace.line_counts,
        workspace.line_heights,
        workspace.maximum_line_widths,
        workspace.div_widths,
        workspace.div_heights,
        workspace.coordinate_bases,
        workspace.margins,
        workspace.widths,
        workspace.heights,
        workspace.div_policies,
        workspace.origin_policies,
        workspace.backgrounds,
        workspace.foregrounds,
        workspace.shift_x_q16,
        workspace.shift_y_q16,
        workspace.content_policies,
        workspace.record_stops,
        workspace.consumed_terminals,
        workspace.glyph_scales_q16,
        workspace.text_x_q16,
        workspace.text_y_q16,
        document_integer_values,
        documents,
        output_capacity,
        sampling_seed=sampling_seed,
        BLOCK=document_block,
        num_warps=4,
    )
    measure_text_glyphs_out[character_grid](
        source_bytes,
        source_offsets,
        artifact.glyph_phase_boxes,
        workspace.active,
        workspace.styles,
        workspace.record_starts,
        workspace.consumed_terminals,
        workspace.document_word_starts,
        workspace.document_word_stops,
        workspace.character_advance_prefix_q6,
        workspace.character_word_prefix,
        workspace.character_glyph_prefix,
        workspace.word_lines,
        workspace.line_starts,
        record_capacity,
        documents,
        BLOCK=character_block,
        num_warps=8,
    )
    torch.cumsum(
        workspace.character_glyph_prefix,
        dim=0,
        out=workspace.character_glyph_prefix,
    )
    publish_text_glyphs_out[character_grid](
        source_bytes,
        source_offsets,
        artifact.glyph_phase_boxes,
        workspace.active,
        workspace.styles,
        workspace.line_heights,
        workspace.record_starts,
        workspace.consumed_terminals,
        workspace.document_word_starts,
        workspace.character_advance_prefix_q6,
        workspace.character_word_prefix,
        workspace.character_glyph_prefix,
        workspace.word_lines,
        workspace.line_starts,
        document_integer_values,
        record_capacity,
        documents,
        output_capacity,
        BLOCK=character_block,
        num_warps=8,
    )
    publish_text_glyph_counts_out[document_grid](
        workspace.character_glyph_prefix,
        workspace.active,
        workspace.record_starts,
        workspace.consumed_terminals,
        document_integer_values,
        documents,
        output_capacity,
        BLOCK=document_block,
        num_warps=4,
    )
    build_text_bvh_out[(documents,)](
        document_kind_ids,
        artifact.glyph_phase_boxes,
        document_integer_values,
        document_integer_offsets,
        documents=documents,
        text_kind=text_kind,
        BLOCK=256,
        num_warps=8,
    )


_CUDA = torch.library.Library("attn_demo_sparse_renderer", "IMPL", "CUDA")
_CUDA.impl("text", _cuda)

__all__ = ["binding", "lower_text_scene_artifact"]
