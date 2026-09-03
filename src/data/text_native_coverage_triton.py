"""Counted authored-text coverage lowering to unique native cell densities.

Glyph coverage occurrences are emitted once, then reduced by their spatial
``(document, row, column)`` key.  Chromatic channels are value lanes, not
address axes.  This is a source-authoring operation: it neither constructs
coefficient addresses nor reads or materializes coefficient values.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from dc_attention.sparse_keyed_segmented_reduce import (
    sparse_keyed_segmented_reduce,
    sparse_keyed_segmented_reduction_workspace,
)
from triton.language.extra.cuda import libdevice

from .ragged_search_triton import find_inclusive_prefix, find_ragged_segment
from .sparse_renderers.text import AuthoredTextScene
from .text_scene_artifact import TextSceneArtifact


_TEXT_OPTICAL_DENSITY_MASK = (1 << 21) - 1
_TEXT_OPTICAL_DENSITY_SCALE = 4096.0


class TextNativeCellDensityRelation(NamedTuple):
    """Counted unique authored cells in a source-owned physical arena."""

    document_ids: torch.Tensor
    native_rows: torch.Tensor
    native_columns: torch.Tensor
    channel_densities: torch.Tensor
    logical_count: torch.Tensor


class TextNativeCoverageArena:
    """Reusable physical storage, independent of coefficient-row policy."""

    def __init__(self) -> None:
        self.glyph_capacity = 0
        self.candidate_capacity = 0

    def ensure_glyph_capacity(
        self,
        reference: torch.Tensor,
        *,
        glyph_capacity: int,
    ) -> None:
        if glyph_capacity <= self.glyph_capacity:
            return
        self.glyph_capacity = glyph_capacity
        self.glyph_candidate_counts = torch.empty(
            self.glyph_capacity,
            dtype=torch.int64,
            device=reference.device,
        )
        self.glyph_candidate_prefix = torch.empty_like(
            self.glyph_candidate_counts
        )

    def ensure_candidate_capacity(
        self,
        reference: torch.Tensor,
        *,
        required_capacity: int,
        maximum_capacity: int,
    ) -> None:
        if required_capacity <= self.candidate_capacity:
            return
        self.candidate_capacity = min(
            max(required_capacity, max(1, self.candidate_capacity * 2)),
            maximum_capacity,
        )
        integers = torch.empty(
            self.candidate_capacity,
            dtype=torch.int64,
            device=reference.device,
        )
        self.candidate_documents = integers
        self.candidate_rows = torch.empty_like(integers)
        self.candidate_columns = torch.empty_like(integers)
        self.candidate_densities = torch.empty(
            (self.candidate_capacity, 3),
            dtype=torch.int64,
            device=reference.device,
        )
        self.reduced_documents = torch.empty_like(integers)
        self.reduced_rows = torch.empty_like(integers)
        self.reduced_columns = torch.empty_like(integers)
        self.reduced_densities = torch.empty_like(self.candidate_densities)
        self.reduced_count = torch.empty(
            (), dtype=torch.int64, device=reference.device
        )
        self.reduction_workspace = sparse_keyed_segmented_reduction_workspace(
            self.candidate_documents,
            self.candidate_densities,
        )


@triton.jit(
    do_not_specialize=["documents", "glyph_capacity"],
    do_not_specialize_on_alignment=["glyph_capacity"],
)
def _count_glyph_coverage_kernel(
    scene_integer_values,
    scene_integer_offsets,
    glyph_offsets,
    glyph_phase_coverage_offsets,
    candidate_counts,
    documents,
    glyph_count,
    glyph_capacity,
    BLOCK: tl.constexpr,
):
    glyph = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    glyphs = tl.load(glyph_count)
    physical = glyph < glyph_capacity
    live = physical & (glyph < glyphs)
    document = find_ragged_segment(glyph_offsets, documents, glyph, live)
    local_glyph = glyph - tl.load(
        glyph_offsets + document,
        mask=live,
        other=0,
    )
    scene_base = tl.load(
        scene_integer_offsets + document,
        mask=live,
        other=0,
    )
    record = scene_base + 15 + local_glyph * 3
    phase_glyph = tl.load(scene_integer_values + record, mask=live, other=0)
    coverage_begin = tl.load(
        glyph_phase_coverage_offsets + phase_glyph,
        mask=live,
        other=0,
    )
    coverage_end = tl.load(
        glyph_phase_coverage_offsets + phase_glyph + 1,
        mask=live,
        other=0,
    )
    tl.store(
        candidate_counts + glyph,
        tl.where(live, coverage_end - coverage_begin, 0),
        mask=physical,
    )


@triton.jit(
    do_not_specialize=["documents"],
)
def _emit_native_cell_density_kernel(
    scene_integer_values,
    scene_integer_offsets,
    glyph_offsets,
    glyph_candidate_prefix,
    glyph_phase_coverage_offsets,
    coverage_y,
    coverage_x,
    coverage_alpha,
    chromatic_contrast,
    output_documents,
    output_rows,
    output_columns,
    output_densities,
    documents,
    glyph_count,
    candidate_count,
    OPTICAL_DENSITY_MASK: tl.constexpr,
    OPTICAL_DENSITY_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    candidate = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    candidates = tl.load(candidate_count)
    glyphs = tl.load(glyph_count)
    live = candidate < candidates
    glyph = find_inclusive_prefix(
        glyph_candidate_prefix,
        glyphs,
        candidate,
        live,
    )
    glyph_begin = tl.load(
        glyph_candidate_prefix + glyph - 1,
        mask=live & (glyph > 0),
        other=0,
    )
    local_coverage = candidate - glyph_begin
    document = find_ragged_segment(glyph_offsets, documents, glyph, live)
    local_glyph = glyph - tl.load(
        glyph_offsets + document,
        mask=live,
        other=0,
    )
    scene_base = tl.load(
        scene_integer_offsets + document,
        mask=live,
        other=0,
    )
    record = scene_base + 15 + local_glyph * 3
    phase_glyph = tl.load(scene_integer_values + record, mask=live, other=0)
    glyph_left = tl.load(scene_integer_values + record + 1, mask=live, other=0)
    glyph_top = tl.load(scene_integer_values + record + 2, mask=live, other=0)
    coverage_index = tl.load(
        glyph_phase_coverage_offsets + phase_glyph,
        mask=live,
        other=0,
    ) + local_coverage
    source_alpha = tl.load(
        coverage_alpha + coverage_index,
        mask=live,
        other=0,
    ).to(tl.float32) * tl.load(chromatic_contrast)
    alpha = tl.minimum(255, tl.floor(source_alpha + 0.5).to(tl.int64))
    transmittance = tl.maximum(
        1.0 - alpha.to(tl.float32) * (1.0 / 255.0),
        1.0 / 255.0,
    )
    density = tl.where(
        alpha == 255,
        OPTICAL_DENSITY_MASK,
        tl.floor(
            -libdevice.log(transmittance) * OPTICAL_DENSITY_SCALE + 0.5
        ).to(tl.int64),
    )
    tl.store(output_documents + candidate, document, mask=live)
    tl.store(
        output_rows + candidate,
        glyph_top + tl.load(coverage_y + coverage_index, mask=live, other=0),
        mask=live,
    )
    tl.store(
        output_columns + candidate,
        glyph_left + tl.load(coverage_x + coverage_index, mask=live, other=0),
        mask=live,
    )
    for channel in range(3):
        tl.store(
            output_densities + candidate * 3 + channel,
            density,
            mask=live,
        )


def reduce_authored_text_native_cell_densities(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
    arena: TextNativeCoverageArena,
) -> TextNativeCellDensityRelation:
    """Reduce coverage in reusable counted storage without host-sized reads."""

    documents = scene.integer_offsets.shape[0] - 1
    scene_bases = scene.integer_offsets[:documents]
    glyph_counts = scene.integer_values.index_select(0, scene_bases + 2)
    glyph_offsets = torch.cat((glyph_counts.new_zeros(1), glyph_counts.cumsum(0)))
    # Authored scene allocation reserves ``15 + 3G + 8P`` integers per
    # document with ``P >= G``.  The tensor's physical extent therefore gives
    # a host-known upper bound on glyph rows without reading the authored
    # device count.  Artifact construction similarly retains the maximum
    # sparse coverage extent of one glyph.
    glyph_capacity = max(
        (scene.integer_values.shape[0] - 15 * documents) // 11,
        1,
    )
    maximum_candidate_capacity = max(
        glyph_capacity * artifact.maximum_glyph_coverage_count, 1
    )
    arena.ensure_glyph_capacity(
        scene.integer_values,
        glyph_capacity=glyph_capacity,
    )
    candidate_counts = arena.glyph_candidate_counts
    candidate_prefix = arena.glyph_candidate_prefix
    _count_glyph_coverage_kernel[(triton.cdiv(arena.glyph_capacity, 128),)](
        scene.integer_values,
        scene.integer_offsets,
        glyph_offsets,
        artifact.glyph_phase_coverage_offsets,
        candidate_counts,
        documents,
        glyph_offsets[-1],
        arena.glyph_capacity,
        BLOCK=128,
        num_warps=4,
    )
    torch.cumsum(candidate_counts, dim=0, out=candidate_prefix)
    # One scalar synchronization determines the live radix relation.  Storage
    # remains source-owned and grows geometrically; radix work is proportional
    # to logical coverage, never to the artifact's physical worst-case bound.
    candidate_count = int(candidate_prefix[-1].to(device="cpu"))
    if candidate_count == 0:
        empty = scene.integer_values.new_empty((0,))
        return TextNativeCellDensityRelation(
            empty,
            empty,
            empty,
            scene.integer_values.new_empty((0, 3)),
            scene.integer_values.new_zeros(()),
        )
    arena.ensure_candidate_capacity(
        scene.integer_values,
        required_capacity=candidate_count,
        maximum_capacity=maximum_candidate_capacity,
    )
    candidate_documents = arena.candidate_documents[:candidate_count]
    candidate_rows = arena.candidate_rows[:candidate_count]
    candidate_columns = arena.candidate_columns[:candidate_count]
    candidate_densities = arena.candidate_densities[:candidate_count]
    _emit_native_cell_density_kernel[
        (triton.cdiv(candidate_count, 256),)
    ](
        scene.integer_values,
        scene.integer_offsets,
        glyph_offsets,
        candidate_prefix,
        artifact.glyph_phase_coverage_offsets,
        artifact.coverage_y,
        artifact.coverage_x,
        artifact.coverage_alpha,
        artifact.chromatic_contrast,
        candidate_documents,
        candidate_rows,
        candidate_columns,
        candidate_densities,
        documents,
        glyph_offsets[-1],
        candidate_prefix[-1],
        OPTICAL_DENSITY_MASK=_TEXT_OPTICAL_DENSITY_MASK,
        OPTICAL_DENSITY_SCALE=_TEXT_OPTICAL_DENSITY_SCALE,
        BLOCK=256,
        num_warps=8,
    )

    reduced_documents = arena.reduced_documents[:candidate_count]
    reduced_rows = arena.reduced_rows[:candidate_count]
    reduced_columns = arena.reduced_columns[:candidate_count]
    reduced_densities = arena.reduced_densities[:candidate_count]
    sparse_keyed_segmented_reduce(
        candidate_documents,
        candidate_rows,
        candidate_columns,
        candidate_densities,
        reduced_documents,
        reduced_rows,
        reduced_columns,
        reduced_densities,
        arena.reduced_count,
        arena.reduction_workspace,
    )
    return TextNativeCellDensityRelation(
        reduced_documents,
        reduced_rows,
        reduced_columns,
        reduced_densities,
        arena.reduced_count,
    )


__all__ = [
    "reduce_authored_text_native_cell_densities",
    "TextNativeCellDensityRelation",
    "TextNativeCoverageArena",
]
