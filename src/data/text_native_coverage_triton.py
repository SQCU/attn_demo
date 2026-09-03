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

from .sparse_renderers.text import AuthoredTextScene
from .text_scene_artifact import TextSceneArtifact


_TEXT_OPTICAL_DENSITY_MASK = (1 << 21) - 1
_TEXT_OPTICAL_DENSITY_SCALE = 4096.0


class TextNativeCellDensityRelation(NamedTuple):
    """Unique authored lattice cells with three chromatic value lanes."""

    document_ids: torch.Tensor
    native_rows: torch.Tensor
    native_columns: torch.Tensor
    channel_densities: torch.Tensor


@triton.jit
def _find_segment(offsets, segment_count, index, active):
    low = tl.zeros(index.shape, tl.int64)
    high = segment_count.to(tl.int64) + tl.zeros(index.shape, tl.int64)
    searching = active & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        stop = tl.load(offsets + middle + 1, mask=searching, other=0)
        before_stop = index < stop
        low = tl.where(searching & ~before_stop, middle + 1, low)
        high = tl.where(searching & before_stop, middle, high)
        searching = active & (low < high)
    return low


@triton.jit
def _find_inclusive_prefix(prefix, segment_count, index, active):
    low = tl.zeros(index.shape, tl.int64)
    high = segment_count.to(tl.int64) + tl.zeros(index.shape, tl.int64)
    searching = active & (low < high)
    while tl.sum(searching.to(tl.int32), axis=0) > 0:
        middle = (low + high) // 2
        stop = tl.load(prefix + middle, mask=searching, other=0)
        before_stop = index < stop
        low = tl.where(searching & ~before_stop, middle + 1, low)
        high = tl.where(searching & before_stop, middle, high)
        searching = active & (low < high)
    return low


@triton.jit(
    do_not_specialize=["documents", "glyphs"],
    do_not_specialize_on_alignment=["glyphs"],
)
def _count_glyph_coverage_kernel(
    scene_integer_values,
    scene_integer_offsets,
    glyph_offsets,
    glyph_phase_coverage_offsets,
    candidate_counts,
    documents,
    glyphs,
    BLOCK: tl.constexpr,
):
    glyph = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = glyph < glyphs
    document = _find_segment(glyph_offsets, documents, glyph, live)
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
        coverage_end - coverage_begin,
        mask=live,
    )


@triton.jit(
    do_not_specialize=["documents", "glyphs", "candidates"],
    do_not_specialize_on_alignment=["glyphs", "candidates"],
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
    glyphs,
    candidates,
    BLOCK: tl.constexpr,
):
    candidate = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = candidate < candidates
    glyph = _find_inclusive_prefix(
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
    document = _find_segment(glyph_offsets, documents, glyph, live)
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
        _TEXT_OPTICAL_DENSITY_MASK,
        tl.floor(
            -libdevice.log(transmittance) * _TEXT_OPTICAL_DENSITY_SCALE + 0.5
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


def _empty_native_cell_density_relation(
    device: torch.device,
) -> TextNativeCellDensityRelation:
    integers = torch.empty(0, dtype=torch.int64, device=device)
    return TextNativeCellDensityRelation(
        integers,
        integers,
        integers,
        torch.empty((0, 3), dtype=torch.int64, device=device),
    )


def reduce_authored_text_native_cell_densities(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
) -> TextNativeCellDensityRelation:
    """Emit and exactly reduce authored sparse coverage by native cell."""

    device = scene.integer_values.device
    documents = scene.integer_offsets.shape[0] - 1
    scene_bases = scene.integer_offsets[:documents]
    glyph_counts = scene.integer_values.index_select(0, scene_bases + 2)
    glyph_offsets = torch.cat((glyph_counts.new_zeros(1), glyph_counts.cumsum(0)))
    glyphs = int(glyph_offsets[-1])
    if glyphs == 0:
        return _empty_native_cell_density_relation(device)

    candidate_counts = torch.empty(glyphs, dtype=torch.int64, device=device)
    _count_glyph_coverage_kernel[(triton.cdiv(glyphs, 128),)](
        scene.integer_values,
        scene.integer_offsets,
        glyph_offsets,
        artifact.glyph_phase_coverage_offsets,
        candidate_counts,
        documents,
        glyphs,
        BLOCK=128,
        num_warps=4,
    )
    candidate_prefix = candidate_counts.cumsum(0)
    candidates = int(candidate_prefix[-1])
    if candidates == 0:
        return _empty_native_cell_density_relation(device)

    candidate_documents = torch.empty(candidates, dtype=torch.int64, device=device)
    candidate_rows = torch.empty_like(candidate_documents)
    candidate_columns = torch.empty_like(candidate_documents)
    candidate_densities = torch.empty(
        (candidates, 3),
        dtype=torch.int64,
        device=device,
    )
    _emit_native_cell_density_kernel[(triton.cdiv(candidates, 256),)](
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
        glyphs,
        candidates,
        BLOCK=256,
        num_warps=8,
    )

    reduced_documents = torch.empty_like(candidate_documents)
    reduced_rows = torch.empty_like(candidate_rows)
    reduced_columns = torch.empty_like(candidate_columns)
    reduced_densities = torch.empty_like(candidate_densities)
    reduced_count = torch.empty((), dtype=torch.int64, device=device)
    workspace = sparse_keyed_segmented_reduction_workspace(
        candidate_documents,
        candidate_densities,
    )
    sparse_keyed_segmented_reduce(
        candidate_documents,
        candidate_rows,
        candidate_columns,
        candidate_densities,
        reduced_documents,
        reduced_rows,
        reduced_columns,
        reduced_densities,
        reduced_count,
        workspace,
    )
    count = int(reduced_count)
    return TextNativeCellDensityRelation(
        reduced_documents[:count],
        reduced_rows[:count],
        reduced_columns[:count],
        reduced_densities[:count].clamp_max(_TEXT_OPTICAL_DENSITY_MASK),
    )


__all__ = [
    "reduce_authored_text_native_cell_densities",
    "TextNativeCellDensityRelation",
]
