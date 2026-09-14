"""Counted authored-text coverage lowering to unique native cell densities.

Glyph coverage occurrences are emitted once, then reduced by their spatial
``(document, row, column)`` key with one scalar optical density. Chromatic
translation and RGB values enter only when that relation is queried. This is a
source-authoring operation: it neither constructs coefficient addresses nor
reads or materializes coefficient values.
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
_INACTIVE_DOCUMENT = torch.iinfo(torch.int64).max


class TextNativeCellDensityRelation(NamedTuple):
    """Counted unique authored cells in a source-owned physical arena."""

    document_ids: torch.Tensor
    native_rows: torch.Tensor
    native_columns: torch.Tensor
    density: torch.Tensor
    logical_count: torch.Tensor


class TextNativeCoveragePlan(NamedTuple):
    """One counted glyph relation and its compact host dispatch projection."""

    glyph_offsets: torch.Tensor
    candidate_prefix: torch.Tensor
    document_glyph_offsets: tuple[int, ...]
    document_candidate_offsets: tuple[int, ...]


class TextNativeCoverageArena:
    """Reusable physical storage, independent of coefficient-row policy."""

    def __init__(self) -> None:
        self.document_capacity = 0
        self.glyph_capacity = 0
        self.candidate_capacity = 0
        self.bound_byte_capacity = 0
        self.bound_candidate_capacity = 0

    def ensure_glyph_capacity(
        self,
        reference: torch.Tensor,
        *,
        document_capacity: int,
        glyph_capacity: int,
    ) -> None:
        if document_capacity > self.document_capacity:
            self.candidate_capacity = 0
            self.bound_byte_capacity = 0
            self.document_capacity = max(
                document_capacity,
                self.document_capacity * 2,
                1,
            )
            self.glyph_offsets = torch.empty(
                self.document_capacity + 1,
                dtype=torch.int64,
                device=reference.device,
            )
        if glyph_capacity > self.glyph_capacity:
            self.glyph_capacity = max(
                glyph_capacity,
                self.glyph_capacity * 2,
                1,
            )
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
    ) -> None:
        required_capacity = max(required_capacity, 1)
        if required_capacity <= self.candidate_capacity:
            return
        self.candidate_capacity = required_capacity
        integers = torch.empty(
            self.candidate_capacity,
            dtype=torch.int64,
            device=reference.device,
        )
        self.candidate_documents = integers
        self.candidate_rows = torch.empty_like(integers)
        self.candidate_columns = torch.empty_like(integers)
        self.candidate_density = torch.empty(
            (self.candidate_capacity, 1),
            dtype=torch.int64,
            device=reference.device,
        )
        self.reduced_documents = torch.empty_like(integers)
        self.reduced_rows = torch.empty_like(integers)
        self.reduced_columns = torch.empty_like(integers)
        self.reduced_density = torch.empty_like(self.candidate_density)
        self.reduced_count = torch.empty(
            (), dtype=torch.int64, device=reference.device
        )
        self.reduction_workspace = sparse_keyed_segmented_reduction_workspace(
            self.candidate_documents,
            self.candidate_density,
            self.document_capacity,
        )


    def bind_working_set_capacity(
        self,
        reference: torch.Tensor,
        byte_capacity: int,
    ) -> int:
        """Realize bounded native storage using the reducer's exact size query."""

        if self.bound_byte_capacity != byte_capacity:
            self.ensure_candidate_capacity(reference, required_capacity=1)
            # Expanded views supply shapes to the native metadata-only query;
            # no candidate data or query raster is allocated during the search.
            integer = self.candidate_documents[:1]
            density = self.candidate_density[:1]
            low, high = 1, max(byte_capacity // 104, 1)
            while low < high:
                middle = (low + high + 1) // 2
                workspace_bytes = torch.ops.dc_attention.sparse_keyed_segmented_reduce_workspace_bytes(
                    integer.expand(middle), density.expand(middle, 1),
                    self.document_capacity,
                )
                # 64 bytes: candidate and reduced triples/densities.
                # 40 bytes: retained row index plus FP64 RGB moments; this
                # exceeds the 32-byte transient indexing peak. Add terminals.
                if 104 * middle + workspace_bytes + 32 <= byte_capacity:
                    low = middle
                else:
                    high = middle - 1
            self.bound_byte_capacity = byte_capacity
            self.bound_candidate_capacity = low
        if self.candidate_capacity != self.bound_candidate_capacity:
            self.candidate_capacity = 0
            self.ensure_candidate_capacity(
                reference, required_capacity=self.bound_candidate_capacity,
            )
        return self.bound_candidate_capacity


@triton.jit(do_not_specialize=["documents"])
def _count_document_glyphs_kernel(
    scene_integer_values,
    scene_integer_offsets,
    glyph_offsets,
    documents,
    BLOCK: tl.constexpr,
):
    document = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = document < documents
    scene_base = tl.load(
        scene_integer_offsets + document,
        mask=live,
        other=0,
    )
    glyph_count = tl.load(
        scene_integer_values + scene_base + 2,
        mask=live,
        other=0,
    )
    tl.store(glyph_offsets + document + 1, glyph_count, mask=live)
    tl.store(glyph_offsets + document, 0, mask=document == 0)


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
    do_not_specialize=["documents", "glyph_count", "candidate_count", "candidate_capacity", "glyph_base", "candidate_base"],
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
    output_density,
    documents,
    glyph_count,
    candidate_count,
    candidate_capacity,
    glyph_base,
    candidate_base,
    INACTIVE_DOCUMENT: tl.constexpr,
    OPTICAL_DENSITY_MASK: tl.constexpr,
    OPTICAL_DENSITY_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    candidate = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    candidates = candidate_count
    glyphs = glyph_count
    physical = candidate < candidate_capacity
    live = physical & (candidate < candidates)
    glyph = find_inclusive_prefix(
        glyph_candidate_prefix,
        glyphs,
        candidate + candidate_base,
        live,
    )
    glyph_begin = tl.load(
        glyph_candidate_prefix + glyph - 1,
        mask=live & (glyph > 0),
        other=candidate_base,
    )
    local_coverage = candidate + candidate_base - glyph_begin
    document = find_ragged_segment(glyph_offsets, documents, glyph + glyph_base, live)
    local_glyph = glyph + glyph_base - tl.load(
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
    tl.store(
        output_documents + candidate,
        tl.where(live, document, INACTIVE_DOCUMENT),
        mask=physical,
    )
    tl.store(
        output_rows + candidate,
        tl.where(live, glyph_top + tl.load(coverage_y + coverage_index, mask=live, other=0), INACTIVE_DOCUMENT),
        mask=physical,
    )
    tl.store(
        output_columns + candidate,
        glyph_left + tl.load(coverage_x + coverage_index, mask=live, other=0),
        mask=physical,
    )
    tl.store(
        output_density + candidate,
        tl.where(live, density, 0),
        mask=physical,
    )


def count_authored_text_native_coverage(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
    arena: TextNativeCoverageArena,
) -> TextNativeCoveragePlan:
    """Count the authored group once before binding native storage intervals."""

    documents = scene.integer_offsets.shape[0] - 1
    # Authored scene allocation reserves ``15 + 3G`` integers per document.
    # Its physical extent is therefore the CPU-authored glyph-row bound; the
    # exact counts are projected once per group for physical interval dispatch.
    glyph_capacity = max(
        (scene.integer_values.shape[0] - 15 * documents) // 3,
        1,
    )
    arena.ensure_glyph_capacity(
        scene.integer_values,
        document_capacity=documents,
        glyph_capacity=glyph_capacity,
    )
    glyph_offsets = arena.glyph_offsets[:documents + 1]
    _count_document_glyphs_kernel[(triton.cdiv(documents, 128),)](
        scene.integer_values,
        scene.integer_offsets,
        glyph_offsets,
        documents,
        BLOCK=128,
        num_warps=4,
    )
    torch.cumsum(glyph_offsets[1:], dim=0, out=glyph_offsets[1:])
    candidate_counts = arena.glyph_candidate_counts[:glyph_capacity]
    candidate_prefix = arena.glyph_candidate_prefix[:glyph_capacity]
    _count_glyph_coverage_kernel[(triton.cdiv(glyph_capacity, 128),)](
        scene.integer_values,
        scene.integer_offsets,
        glyph_offsets,
        artifact.glyph_phase_coverage_offsets,
        candidate_counts,
        documents,
        glyph_offsets[-1],
        glyph_capacity,
        BLOCK=128,
        num_warps=4,
    )
    torch.cumsum(candidate_counts, dim=0, out=candidate_prefix)
    candidate_offsets = torch.cat((candidate_prefix.new_zeros(1), candidate_prefix))
    document_candidates = candidate_offsets.index_select(0, glyph_offsets)
    offsets = torch.stack((glyph_offsets, document_candidates), dim=1).to(device="cpu").tolist()
    return TextNativeCoveragePlan(
        glyph_offsets,
        candidate_prefix,
        tuple(row[0] for row in offsets),
        tuple(row[1] for row in offsets),
    )


def select_text_native_coverage_interval(
    plan: TextNativeCoveragePlan,
    begin: int,
    limit: int,
) -> TextNativeCoveragePlan:
    """Project one counted interval without discovering device sizes again."""

    glyph_begin, glyph_limit = plan.document_glyph_offsets[begin], plan.document_glyph_offsets[limit]
    prefix_begin = glyph_begin - plan.document_glyph_offsets[0]
    prefix_limit = glyph_limit - plan.document_glyph_offsets[0]
    return TextNativeCoveragePlan(
        plan.glyph_offsets[begin:limit + 1],
        plan.candidate_prefix[prefix_begin:prefix_limit],
        plan.document_glyph_offsets[begin:limit + 1],
        plan.document_candidate_offsets[begin:limit + 1],
    )


def reduce_authored_text_native_cell_densities(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
    arena: TextNativeCoverageArena,
    coverage: TextNativeCoveragePlan,
) -> TextNativeCellDensityRelation:
    """Emit and reduce only the actual counted coverage of one interval."""

    documents = scene.integer_offsets.shape[0] - 1
    glyph_offsets = coverage.glyph_offsets
    candidate_prefix = coverage.candidate_prefix
    candidate_base = coverage.document_candidate_offsets[0]
    glyph_base = coverage.document_glyph_offsets[0]
    candidates = coverage.document_candidate_offsets[-1] - candidate_base
    glyphs = coverage.document_glyph_offsets[-1] - glyph_base
    arena.ensure_candidate_capacity(
        scene.integer_values,
        required_capacity=candidates,
    )
    candidate_capacity = max(candidates, 1)
    candidate_documents = arena.candidate_documents[:candidate_capacity]
    candidate_rows = arena.candidate_rows[:candidate_capacity]
    candidate_columns = arena.candidate_columns[:candidate_capacity]
    candidate_density = arena.candidate_density[:candidate_capacity]
    _emit_native_cell_density_kernel[
        (triton.cdiv(candidate_capacity, 256),)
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
        candidate_density,
        documents,
        glyphs,
        candidates,
        candidate_capacity,
        glyph_base,
        candidate_base,
        INACTIVE_DOCUMENT=_INACTIVE_DOCUMENT,
        OPTICAL_DENSITY_MASK=_TEXT_OPTICAL_DENSITY_MASK,
        OPTICAL_DENSITY_SCALE=_TEXT_OPTICAL_DENSITY_SCALE,
        BLOCK=256,
        num_warps=8,
    )

    reduced_documents = arena.reduced_documents[:candidate_capacity]
    reduced_rows = arena.reduced_rows[:candidate_capacity]
    reduced_columns = arena.reduced_columns[:candidate_capacity]
    reduced_density = arena.reduced_density[:candidate_capacity]
    # Coverage already consists of source-ordered document intervals. Sort
    # native row/column keys within those intervals; do not reconstruct them
    # with a third global sort.
    sparse_keyed_segmented_reduce(
        candidate_rows,
        candidate_documents,
        candidate_columns,
        candidate_density,
        reduced_rows,
        reduced_documents,
        reduced_columns,
        reduced_density,
        arena.reduced_count,
        torch.tensor(
            tuple(offset - candidate_base for offset in coverage.document_candidate_offsets),
            dtype=torch.int64,
            device=scene.integer_values.device,
        ),
        arena.reduction_workspace,
    )
    return TextNativeCellDensityRelation(
        reduced_documents,
        reduced_rows,
        reduced_columns,
        reduced_density,
        arena.reduced_count,
    )


__all__ = [
    "TextNativeCoveragePlan",
    "count_authored_text_native_coverage",
    "select_text_native_coverage_interval",
    "reduce_authored_text_native_cell_densities",
    "TextNativeCellDensityRelation",
    "TextNativeCoverageArena",
]
