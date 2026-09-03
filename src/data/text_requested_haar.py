"""Analytic sparse Haar evaluation of immutable authored text scenes.

Sparse native glyph cells are reduced by document and authored lattice
coordinate before any query geometry is applied. Chromatic channels remain
value lanes through that reduction. Each reduced cell is mapped on demand to
the exact half-open interval of query-grid pixel centers that the historical
inverse sampler assigns to it. One accelerator pass matches parallel dyadic
events through the selected scalar complete-row identity and
accumulates closed-form exact-dyadic interval weights; it never materializes
an incidence relation, an address-key relation, or an expanded rectangle.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .basis_rows import index_basis_complete_row_members
from .haar_task_basis import HaarTaskBasisValueRequest
from .selected_haar_rectangle_accumulation import (
    accumulate_selected_dyadic_haar_rectangle_event_tl,
)
from .source_sampling import exclusive_prefix_offsets
from .sparse_renderers.text import AuthoredTextScene
from .text_native_coverage_triton import (
    reduce_authored_text_native_cell_densities,
    TextNativeCellDensityRelation,
    TextNativeCoverageArena,
)
from .text_scene_artifact import TextSceneArtifact


_TEXT_OPTICAL_DENSITY_SCALE = 4096.0


class TextHaarAnalysisPlan(NamedTuple):
    """Sparse authored cells retained behind the common Haar tensor."""

    native_cells: TextNativeCellDensityRelation
    query_grid_sizes: torch.Tensor
    level_counts: torch.Tensor
    maximum_level_count: int


class TextHaarTransform(NamedTuple):
    """One retained analytic text scene and its coefficient projection plan."""

    scene: AuthoredTextScene
    analysis: TextHaarAnalysisPlan
    solid_rgb_uint8: torch.Tensor


@triton.jit(
    do_not_specialize=["selected_count", "documents"],
    do_not_specialize_on_alignment=["selected_count"],
)
def _accumulate_selected_text_haar_events_kernel(
    selected_complete_row_positions,
    selected_member_positions,
    selected_count,
    complete_row_origins,
    native_cell_count,
    native_cell_documents,
    native_cell_rows,
    native_cell_columns,
    native_cell_densities,
    scene_integer_values,
    scene_integer_offsets,
    solid_rgb_uint8,
    query_grid_sizes,
    level_counts,
    output_values,
    documents,
    OPTICAL_DENSITY_MASK: tl.constexpr,
    OPTICAL_DENSITY_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    cell = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = tl.program_id(1).to(tl.int64) + tl.zeros((BLOCK,), tl.int64)
    event = tl.program_id(2).to(tl.int64) + tl.zeros((BLOCK,), tl.int64)
    cell_count = tl.load(native_cell_count)
    stride = tl.num_programs(0) * BLOCK
    visiting = cell < cell_count
    while tl.sum(visiting.to(tl.int32), axis=0) > 0:
        document = tl.load(
            native_cell_documents + cell, mask=visiting, other=documents
        ).to(tl.int64)
        live_document = visiting & (document < documents)
        level_count = tl.load(
            level_counts + document, mask=live_document, other=0
        ).to(tl.int64)
        live_document &= event < 1 + 3 * level_count
        native_row = tl.load(
            native_cell_rows + cell, mask=live_document, other=0
        ).to(tl.float32)
        native_column = tl.load(
            native_cell_columns + cell, mask=live_document, other=0
        ).to(tl.float32)
        scene_base = tl.load(
            scene_integer_offsets + document, mask=live_document, other=0
        ).to(tl.int64)
        scene_height = tl.load(
            scene_integer_values + scene_base + 7,
            mask=live_document,
            other=1,
        ).to(tl.float32)
        scene_width = tl.load(
            scene_integer_values + scene_base + 8,
            mask=live_document,
            other=1,
        ).to(tl.float32)
        scale = tl.load(
            scene_integer_values + scene_base + 12,
            mask=live_document,
            other=65536,
        ).to(tl.float32) * (1.0 / 65536.0)
        offset_x = tl.load(
            scene_integer_values + scene_base + 13,
            mask=live_document,
            other=0,
        ).to(tl.float32) * (1.0 / 65536.0)
        offset_y = tl.load(
            scene_integer_values + scene_base + 14,
            mask=live_document,
            other=0,
        ).to(tl.float32) * (1.0 / 65536.0)
        shift_x = tl.load(
            scene_integer_values + scene_base + 3,
            mask=live_document,
            other=0,
        ).to(tl.float32) * (1.0 / 65536.0)
        shift_y = tl.load(
            scene_integer_values + scene_base + 4,
            mask=live_document,
            other=0,
        ).to(tl.float32) * (1.0 / 65536.0)
        channel_offset = channel.to(tl.float32) - 1.0
        scene_row_start = tl.ceil(
            offset_y + scale * (native_row + channel_offset * shift_y)
        )
        scene_row_stop = tl.ceil(
            offset_y + scale * (native_row + 1.0 + channel_offset * shift_y)
        )
        scene_column_start = tl.ceil(
            offset_x + scale * (native_column + channel_offset * shift_x)
        )
        scene_column_stop = tl.ceil(
            offset_x
            + scale * (native_column + 1.0 + channel_offset * shift_x)
        )
        height = tl.load(
            query_grid_sizes + document * 2, mask=live_document, other=1
        ).to(tl.int64)
        width = tl.load(
            query_grid_sizes + document * 2 + 1,
            mask=live_document,
            other=1,
        ).to(tl.int64)
        row_start = tl.minimum(
            tl.maximum(
                tl.ceil(
                    scene_row_start * height.to(tl.float32) / scene_height
                    - 0.5
                ).to(tl.int64),
                0,
            ),
            height,
        )
        row_stop = tl.minimum(
            tl.maximum(
                tl.ceil(
                    scene_row_stop * height.to(tl.float32) / scene_height
                    - 0.5
                ).to(tl.int64),
                0,
            ),
            height,
        )
        column_start = tl.minimum(
            tl.maximum(
                tl.ceil(
                    scene_column_start * width.to(tl.float32) / scene_width
                    - 0.5
                ).to(tl.int64),
                0,
            ),
            width,
        )
        column_stop = tl.minimum(
            tl.maximum(
                tl.ceil(
                    scene_column_stop * width.to(tl.float32) / scene_width
                    - 0.5
                ).to(tl.int64),
                0,
            ),
            width,
        )
        density = tl.load(
            native_cell_densities + cell * 3 + channel,
            mask=live_document,
            other=0,
        ).to(tl.float32)
        density = tl.minimum(density, OPTICAL_DENSITY_MASK)
        alpha = tl.where(
            density == OPTICAL_DENSITY_MASK,
            1.0,
            1.0 - libdevice.exp(-density / OPTICAL_DENSITY_SCALE),
        )
        foreground = tl.load(
            scene_integer_values + scene_base + 1,
            mask=live_document,
            other=0,
        ).to(tl.int64)
        foreground_channel = ((foreground >> (channel * 8)) & 255).to(
            tl.float32
        ) * (1.0 / 255.0)
        background_channel = tl.load(
            solid_rgb_uint8 + document * 3 + channel,
            mask=live_document,
            other=0,
        ).to(tl.float32) * (1.0 / 255.0)
        delta = alpha * (foreground_channel - background_channel)
        accumulate_selected_dyadic_haar_rectangle_event_tl(
            selected_complete_row_positions,
            selected_member_positions,
            selected_count,
            complete_row_origins,
            document,
            channel,
            row_start,
            row_stop,
            column_start,
            column_stop,
            delta,
            height,
            width,
            level_count,
            event,
            output_values,
            live_document,
        )
        cell += stride
        visiting = cell < cell_count


def compile_text_haar_analysis_plan(
    scene: AuthoredTextScene,
    artifact: TextSceneArtifact,
    query_grid_sizes: torch.Tensor,
    levels: torch.Tensor,
    coverage_arena: TextNativeCoverageArena,
    *,
    maximum_level_count: int,
) -> TextHaarAnalysisPlan:
    """Lower glyph coverage to cells without enumerating coefficients."""

    native_cells = reduce_authored_text_native_cell_densities(
        scene, artifact, coverage_arena
    )
    sizes = query_grid_sizes.to(
        device=scene.integer_values.device, dtype=torch.int64
    )
    level_values = levels.to(
        device=scene.integer_values.device, dtype=torch.int64
    )
    return TextHaarAnalysisPlan(
        native_cells,
        sizes,
        level_values,
        maximum_level_count,
    )


def materialize_requested_text_haar_values(
    scene: AuthoredTextScene,
    analysis: TextHaarAnalysisPlan,
    solid_rgb_uint8: torch.Tensor,
    request: HaarTaskBasisValueRequest,
) -> torch.Tensor:
    """Stream selected sparse-cell moments into requested Haar rows."""

    request_sizes = analysis.query_grid_sizes.index_select(
        0, request.document_ids
    )
    request_rgb = solid_rgb_uint8.index_select(
        0, request.document_ids
    ).to(torch.float32) * (1.0 / 255.0)
    request_levels = analysis.level_counts.index_select(
        0, request.document_ids
    )
    root_widths = torch.bitwise_right_shift(
        request_sizes[:, 1], request_levels
    )
    # Complete-row ordinals are document-local and therefore survive the
    # request-active document projection.  Historical explicit root authoring
    # alone enumerated roots in Morton order; the compact plane and this direct
    # functional use the canonical row-major root ordinal. Detail-plane source
    # ordinals already have that canonical order.
    canonical_local_positions = torch.where(
        request.addresses[:, 0].eq(0),
        request.addresses[:, 1] * root_widths + request.addresses[:, 2],
        request.complete_row_positions,
    )
    complete_row_origins = exclusive_prefix_offsets(
        analysis.query_grid_sizes.prod(1)
    )
    selected_complete_row_positions = (
        complete_row_origins.index_select(0, request.document_ids)
        + canonical_local_positions
    )
    selected_index = index_basis_complete_row_members(
        selected_complete_row_positions
    )
    root_spans = torch.bitwise_left_shift(
        torch.ones_like(request_levels), request_levels
    )
    # Every root covers a 2**L by 2**L leaf square, independent of how many
    # odd or non-square cells the root grid contains. Its constant-field inner
    # product is sqrt(2**L * 2**L) == 2**L; every detail coefficient is zero.
    background_scales = torch.where(
        request.addresses[:, 0].eq(0),
        root_spans.to(torch.float32),
        torch.zeros_like(root_spans, dtype=torch.float32),
    )

    selected_deltas = request_rgb.new_zeros(
        (request.addresses.shape[0], 3)
    )
    native_cells = analysis.native_cells
    block = 64
    cell_programs = min(
        128,
        max(1, triton.cdiv(native_cells.document_ids.shape[0], block)),
    )
    _accumulate_selected_text_haar_events_kernel[
        (cell_programs, 3, 1 + 3 * analysis.maximum_level_count)
    ](
        selected_index.storage_positions,
        selected_index.member_positions,
        selected_index.storage_positions.shape[0],
        complete_row_origins,
        native_cells.logical_count,
        native_cells.document_ids,
        native_cells.native_rows,
        native_cells.native_columns,
        native_cells.channel_densities,
        scene.integer_values,
        scene.integer_offsets,
        solid_rgb_uint8,
        analysis.query_grid_sizes,
        analysis.level_counts,
        selected_deltas,
        analysis.query_grid_sizes.shape[0],
        OPTICAL_DENSITY_MASK=(1 << 21) - 1,
        OPTICAL_DENSITY_SCALE=_TEXT_OPTICAL_DENSITY_SCALE,
        BLOCK=block,
        num_warps=4,
    )
    return background_scales[:, None] * request_rgb + selected_deltas


def select_text_haar_transform_values(
    transform: TextHaarTransform,
    request: HaarTaskBasisValueRequest,
) -> torch.Tensor:
    """Project requested rows from one retained coefficient-native transform."""

    return materialize_requested_text_haar_values(
        *transform,
        request,
    )


__all__ = [
    "compile_text_haar_analysis_plan",
    "materialize_requested_text_haar_values",
    "select_text_haar_transform_values",
    "TextHaarAnalysisPlan",
    "TextHaarTransform",
]
