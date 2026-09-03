"""Public coefficient-native text authoring from explicit tensor relations.

Recovered from e2f3a8c7.  Only the obsolete torch-library shader binding was
removed: callers invoke this text-owned operation with explicit artifact and
workspace slabs.  The authored relation contains only layout and glyph records;
spatial acceleration belongs to a terminal renderer that consumes it.
"""

from typing import NamedTuple

import torch
import triton

from ..text_scene_artifact import TextSceneArtifact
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
from .text_layout_workspace import TextLayoutArena, TextLayoutWorkspace


class PackedTextRecords(NamedTuple):
    """Selected immutable corpus records and their fixed scene extents."""

    values: torch.Tensor
    offsets: torch.Tensor
    source_identities: torch.Tensor
    scene_sizes: torch.Tensor


class TextSceneAuthoringContext(NamedTuple):
    """Immutable artifact/policy operands and caller-owned layout workspace."""

    artifact: TextSceneArtifact
    workspace: TextLayoutWorkspace
    sampling_seed: int


class AuthoredTextScene(NamedTuple):
    """Preallocated exact text-layout and glyph relation."""

    integer_values: torch.Tensor
    integer_offsets: torch.Tensor
    native_coverage_capacity: int


class TextAuthoringArena:
    """Reusable layout and authored-scene storage for one source runtime."""

    def __init__(self) -> None:
        self.layout = TextLayoutArena()
        self.integer_capacity = 0
        self.offset_capacity = 0
        self.integer_values: torch.Tensor | None = None
        self.integer_offsets: torch.Tensor | None = None

    def prepare(
        self,
        record_values: torch.Tensor,
        record_offsets: torch.Tensor,
        artifact: TextSceneArtifact,
        device: torch.device,
    ) -> tuple[AuthoredTextScene, TextLayoutWorkspace]:
        """Return exact arena views from CPU-authored record geometry."""

        glyph_capacities = record_offsets.diff().to(torch.int64).clamp_min(1)
        document_capacities = 15 + glyph_capacities * 3
        integer_offsets = torch.cat((
            document_capacities.new_zeros(1),
            document_capacities.cumsum(0),
        ))
        integer_capacity = int(integer_offsets[-1])
        offset_capacity = integer_offsets.shape[0]
        if (
            self.integer_values is None
            or integer_capacity > self.integer_capacity
        ):
            self.integer_capacity = max(
                integer_capacity,
                self.integer_capacity * 2,
                1,
            )
            self.integer_values = torch.empty(
                self.integer_capacity,
                dtype=torch.int64,
                device=device,
            )
        if (
            self.integer_offsets is None
            or offset_capacity > self.offset_capacity
        ):
            self.offset_capacity = max(
                offset_capacity,
                self.offset_capacity * 2,
                1,
            )
            self.integer_offsets = torch.empty(
                self.offset_capacity,
                dtype=torch.int64,
                device=device,
            )
        scene_offsets = self.integer_offsets[:offset_capacity]
        scene_offsets.copy_(
            integer_offsets,
            non_blocking=device.type == "cuda",
        )
        codepoints = record_values.to(torch.int64).sub(32).clamp(0, 94)
        native_coverage_capacity = int(
            artifact.maximum_codepoint_coverage_counts.index_select(
                0,
                codepoints,
            ).sum()
        )
        return (
            AuthoredTextScene(
                self.integer_values[:integer_capacity],
                scene_offsets,
                native_coverage_capacity,
            ),
            self.layout.prepare(record_offsets, device),
        )


def author_text_scene(
    records: PackedTextRecords,
    context: TextSceneAuthoringContext,
    output: AuthoredTextScene,
):
    """Author complete-content text layout and glyphs into ``output``."""

    artifact = context.artifact
    workspace = context.workspace
    sample_ids = records.source_identities
    scene_sizes = records.scene_sizes
    source_bytes = records.values
    source_offsets = records.offsets
    document_integer_values = output.integer_values
    document_integer_offsets = output.integer_offsets
    sampling_seed = context.sampling_seed
    documents = sample_ids.shape[0]
    record_capacity = source_bytes.shape[0]
    document_block = 128
    document_grid = (triton.cdiv(documents, document_block),)

    prepare_text_documents_out[document_grid](
        sample_ids,
        scene_sizes,
        source_bytes,
        source_offsets,
        artifact.font_sizes,
        artifact.glyph_advances_q6,
        artifact.pair_advances_q6,
        artifact.foreground_rgb,
        artifact.descending_size_order,
        artifact.policy_integers,
        artifact.policy_floats,
        artifact.candidate_scales,
        artifact.candidate_scale_offsets,
        artifact.chromatic_delays,
        artifact.chromatic_probability,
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
        workspace.foregrounds,
        workspace.shift_x_q16,
        workspace.shift_y_q16,
        workspace.heights,
        workspace.widths,
        workspace.record_starts,
        workspace.record_stops,
        documents=documents,
        sampling_seed=sampling_seed,
        size_count=artifact.font_sizes.shape[0],
        face_count=artifact.glyph_advances_q6.shape[0]
        // (artifact.font_sizes.shape[0] * 95),
        foreground_count=artifact.foreground_rgb.shape[0],
        chromatic_delay_count=artifact.chromatic_delays.shape[0],
        policy_count=artifact.policy_integers.shape[0],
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
        document_integer_offsets,
        documents,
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
        document_integer_offsets,
        record_capacity,
        documents,
        BLOCK=character_block,
        num_warps=8,
    )
    publish_text_glyph_counts_out[document_grid](
        workspace.character_glyph_prefix,
        workspace.active,
        workspace.record_starts,
        workspace.consumed_terminals,
        document_integer_values,
        document_integer_offsets,
        documents,
        BLOCK=document_block,
        num_warps=4,
    )


__all__ = [
    "AuthoredTextScene",
    "PackedTextRecords",
    "TextAuthoringArena",
    "TextSceneAuthoringContext",
    "author_text_scene",
]
