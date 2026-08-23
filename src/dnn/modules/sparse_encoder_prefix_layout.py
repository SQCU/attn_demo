"""Sparse encoder route, metadata, and field prefix geometry."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from de_fault_transformer.packed_literal_prefix import PackedLiteralPrefixLayout

from .sparse_layout_common import (
    layout_program_count,
    packed_document_id_from_offsets,
)


class SparseEncoderPrefixLayouts(NamedTuple):
    """Named route, metadata, and field prefix layouts for one sparse pack."""

    route: PackedLiteralPrefixLayout
    metadata: PackedLiteralPrefixLayout
    field: PackedLiteralPrefixLayout
    composed_content_positions: torch.Tensor


@triton.jit
def _route_document_offsets_kernel(
    content_offsets,
    metadata_token_offsets,
    active_route_stage_counts,
    route_document_offsets,
    metadata_document_offsets,
    field_document_offsets,
    DOCUMENTS: tl.constexpr,
    CONTENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    document = tl.arange(0, BLOCK)
    count = tl.load(
        active_route_stage_counts + document,
        mask=document < DOCUMENTS,
        other=0,
    ).to(tl.int64)
    inclusive = tl.cumsum(count, axis=0)
    prefix = inclusive - count
    content = tl.minimum(tl.load(
        content_offsets + document,
        mask=document <= DOCUMENTS,
        other=0,
    ).to(tl.int64), CONTENT_CAPACITY)
    route = content + prefix
    tl.store(route_document_offsets + document, route, mask=document <= DOCUMENTS)
    tl.store(
        metadata_document_offsets + document,
        route + tl.load(
            metadata_token_offsets + document,
            mask=document <= DOCUMENTS,
            other=0,
        ).to(tl.int64),
        mask=document <= DOCUMENTS,
    )
    tl.store(
        field_document_offsets + document,
        content + tl.load(
            metadata_token_offsets + document,
            mask=document <= DOCUMENTS,
            other=0,
        ).to(tl.int64),
        mask=document <= DOCUMENTS,
    )


@triton.jit
def _sparse_encoder_prefix_kernel(
    content_offsets,
    route_document_offsets,
    route_local_ordinals,
    route_literal_positions,
    route_continuous_positions,
    metadata_document_offsets,
    metadata_local_ordinals,
    metadata_literal_positions,
    metadata_continuous_positions,
    field_document_offsets,
    field_local_ordinals,
    field_literal_positions,
    field_continuous_positions,
    content_logical_rows,
    route_literal_terminal,
    metadata_literal_terminal,
    field_literal_terminal,
    content_logical_terminal,
    route_logical_terminal,
    metadata_logical_terminal,
    field_logical_terminal,
    metadata_token_offsets,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_BITS: tl.constexpr,
    CONTENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    content_terminal = tl.minimum(
        tl.maximum(tl.load(content_logical_rows).to(tl.int64), 0),
        CONTENT_CAPACITY,
    )
    route_terminal = tl.load(route_document_offsets + DOCUMENTS).to(tl.int64)
    metadata_literal_count = tl.load(
        metadata_token_offsets + DOCUMENTS
    ).to(tl.int64)
    metadata_terminal = route_terminal + metadata_literal_count
    field_terminal = content_terminal + metadata_literal_count
    first = tl.program_id(0) == 0
    tl.store(
        route_literal_terminal,
        route_terminal - content_terminal,
        mask=first,
    )
    tl.store(
        metadata_literal_terminal,
        metadata_literal_count,
        mask=first,
    )
    tl.store(field_literal_terminal, metadata_literal_count, mask=first)
    tl.store(content_logical_terminal, content_terminal, mask=first)
    tl.store(route_logical_terminal, route_terminal, mask=first)
    tl.store(metadata_logical_terminal, metadata_terminal, mask=first)
    tl.store(field_logical_terminal, field_terminal, mask=first)

    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)

    route_start_row = row_start
    while route_start_row < route_terminal:
        rows = route_start_row + lanes
        live = rows < route_terminal
        documents = packed_document_id_from_offsets(
            route_document_offsets,
            rows,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        starts = tl.load(route_document_offsets + documents, mask=live, other=0)
        tl.store(route_local_ordinals + rows, rows - starts, mask=live)
        tl.store(
            metadata_continuous_positions + rows,
            rows + tl.load(
                metadata_token_offsets + documents + 1,
                mask=live,
                other=0,
            ).to(tl.int64),
            mask=live,
        )
        route_start_row += row_step

    route_literal_start_row = row_start
    route_literal_count = route_terminal - content_terminal
    while route_literal_start_row < route_literal_count:
        rows = route_literal_start_row + lanes
        live = rows < route_literal_count
        lower = tl.zeros(rows.shape, dtype=tl.int64)
        upper = tl.full(rows.shape, DOCUMENTS, dtype=tl.int64)
        for _ in tl.static_range(0, DOCUMENT_BITS):
            midpoint = (lower + upper + 1) // 2
            route_boundary = tl.load(
                route_document_offsets + midpoint,
                mask=live,
                other=0,
            ).to(tl.int64)
            content_boundary = tl.load(
                content_offsets + midpoint,
                mask=live,
                other=0,
            ).to(tl.int64)
            at_or_after = rows >= route_boundary - content_boundary
            lower = tl.where(at_or_after, midpoint, lower)
            upper = tl.where(at_or_after, upper, midpoint - 1)
        documents = lower
        prefix_start = (
            tl.load(route_document_offsets + documents, mask=live, other=0)
            - tl.load(content_offsets + documents, mask=live, other=0)
        ).to(tl.int64)
        local = rows - prefix_start
        starts = tl.load(route_document_offsets + documents, mask=live, other=0)
        tl.store(route_literal_positions + rows, starts + local, mask=live)
        route_literal_start_row += row_step

    content_start_row = row_start
    while content_start_row < content_terminal:
        rows = content_start_row + lanes
        live = rows < content_terminal
        documents = packed_document_id_from_offsets(
            content_offsets,
            rows,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        route_stop = tl.load(
            route_document_offsets + documents + 1,
            mask=live,
            other=0,
        ).to(tl.int64)
        content_stop = tl.load(
            content_offsets + documents + 1,
            mask=live,
            other=0,
        ).to(tl.int64)
        tl.store(
            route_continuous_positions + rows,
            rows + route_stop - content_stop,
            mask=live,
        )
        tl.store(
            field_continuous_positions + rows,
            rows + tl.load(
                metadata_token_offsets + documents + 1,
                mask=live,
                other=0,
            ).to(tl.int64),
            mask=live,
        )
        content_start_row += row_step

    metadata_start_row = row_start
    while metadata_start_row < metadata_terminal:
        rows = metadata_start_row + lanes
        live = rows < metadata_terminal
        documents = packed_document_id_from_offsets(
            metadata_document_offsets,
            rows,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        starts = tl.load(metadata_document_offsets + documents, mask=live, other=0)
        tl.store(metadata_local_ordinals + rows, rows - starts, mask=live)
        metadata_start_row += row_step

    metadata_literal_start_row = row_start
    while metadata_literal_start_row < metadata_literal_count:
        rows = metadata_literal_start_row + lanes
        live = rows < metadata_literal_count
        documents = packed_document_id_from_offsets(
            metadata_token_offsets,
            rows,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        local = rows - tl.load(
            metadata_token_offsets + documents,
            mask=live,
            other=0,
        ).to(tl.int64)
        starts = tl.load(metadata_document_offsets + documents, mask=live, other=0)
        tl.store(metadata_literal_positions + rows, starts + local, mask=live)
        metadata_literal_start_row += row_step

    field_start_row = row_start
    while field_start_row < field_terminal:
        rows = field_start_row + lanes
        live = rows < field_terminal
        documents = packed_document_id_from_offsets(
            field_document_offsets,
            rows,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        starts = tl.load(
            field_document_offsets + documents,
            mask=live,
            other=0,
        ).to(tl.int64)
        tl.store(field_local_ordinals + rows, rows - starts, mask=live)
        field_start_row += row_step

    field_literal_start_row = row_start
    while field_literal_start_row < metadata_literal_count:
        rows = field_literal_start_row + lanes
        live = rows < metadata_literal_count
        documents = packed_document_id_from_offsets(
            metadata_token_offsets,
            rows,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        field_start = tl.load(
            field_document_offsets + documents,
            mask=live,
            other=0,
        ).to(tl.int64)
        tl.store(
            field_literal_positions + rows,
            field_start + rows - tl.load(
                metadata_token_offsets + documents,
                mask=live,
                other=0,
            ).to(tl.int64),
            mask=live,
        )
        field_literal_start_row += row_step


def allocate_sparse_encoder_prefix_tensors(
    reference: torch.Tensor,
    *,
    content_row_count: int,
    document_count: int,
    route_rows_per_document: int,
    metadata_token_capacity_per_document: int,
) -> SparseEncoderPrefixLayouts:
    """Allocate one stable prefix carrier outside the model forward."""

    device = reference.device
    route_literal_rows = document_count * route_rows_per_document
    metadata_literal_rows = (
        document_count * metadata_token_capacity_per_document
    )
    route_rows = content_row_count + route_literal_rows
    metadata_rows = route_rows + metadata_literal_rows
    field_rows = content_row_count + metadata_literal_rows

    def vector(length: int) -> torch.Tensor:
        return torch.empty(length, dtype=torch.int64, device=device)

    route_document_offsets = vector(document_count + 1)
    route_local_ordinals = vector(route_rows)
    route_literal_positions = vector(route_literal_rows)
    route_continuous_positions = vector(content_row_count)
    metadata_document_offsets = vector(document_count + 1)
    metadata_local_ordinals = vector(metadata_rows)
    metadata_literal_positions = vector(metadata_literal_rows)
    metadata_continuous_positions = vector(route_rows)
    field_document_offsets = vector(document_count + 1)
    field_local_ordinals = vector(field_rows)
    field_literal_positions = vector(metadata_literal_rows)
    field_continuous_positions = vector(content_row_count)
    composed_content_positions = vector(content_row_count)
    return SparseEncoderPrefixLayouts(
        route=PackedLiteralPrefixLayout(
            route_document_offsets,
            route_local_ordinals,
            route_literal_positions,
            route_continuous_positions,
        ),
        metadata=PackedLiteralPrefixLayout(
            metadata_document_offsets,
            metadata_local_ordinals,
            metadata_literal_positions,
            metadata_continuous_positions,
        ),
        field=PackedLiteralPrefixLayout(
            field_document_offsets,
            field_local_ordinals,
            field_literal_positions,
            field_continuous_positions,
        ),
        composed_content_positions=composed_content_positions,
    )


def fill_sparse_encoder_prefix_tensors(
    layouts: SparseEncoderPrefixLayouts,
    content_document_offsets: torch.Tensor,
    metadata_token_offsets: torch.Tensor,
    content_logical_row_count: torch.Tensor,
    active_route_stage_counts: torch.Tensor,
    *,
    route_literal_terminal: torch.Tensor,
    metadata_literal_terminal: torch.Tensor,
    field_literal_terminal: torch.Tensor,
    content_logical_terminal: torch.Tensor,
    route_logical_terminal: torch.Tensor,
    metadata_logical_terminal: torch.Tensor,
    field_logical_terminal: torch.Tensor,
) -> None:
    """Fill one preallocated prefix carrier from device route offsets."""

    document_count = content_document_offsets.shape[0] - 1
    document_capacity = layouts.route.document_offsets.shape[0] - 1
    content_row_count = layouts.route.continuous_positions.shape[0]
    maximum_rows = max(
        layouts.metadata.local_ordinals.shape[0],
        layouts.field.local_ordinals.shape[0],
        layouts.route.local_ordinals.shape[0],
        content_row_count,
        layouts.metadata.literal_positions.shape[0],
        layouts.route.literal_positions.shape[0],
        document_count + 1,
    )
    _route_document_offsets_kernel[(1,)](
        content_document_offsets,
        metadata_token_offsets,
        active_route_stage_counts,
        layouts.route.document_offsets,
        layouts.metadata.document_offsets,
        layouts.field.document_offsets,
        DOCUMENTS=document_count,
        CONTENT_CAPACITY=content_row_count,
        BLOCK=triton.next_power_of_2(document_count + 1),
    )
    _sparse_encoder_prefix_kernel[
        (layout_program_count(maximum_rows, 256),)
    ](
        content_document_offsets,
        layouts.route.document_offsets,
        layouts.route.local_ordinals,
        layouts.route.literal_positions,
        layouts.route.continuous_positions,
        layouts.metadata.document_offsets,
        layouts.metadata.local_ordinals,
        layouts.metadata.literal_positions,
        layouts.metadata.continuous_positions,
        layouts.field.document_offsets,
        layouts.field.local_ordinals,
        layouts.field.literal_positions,
        layouts.field.continuous_positions,
        content_logical_row_count,
        route_literal_terminal,
        metadata_literal_terminal,
        field_literal_terminal,
        content_logical_terminal,
        route_logical_terminal,
        metadata_logical_terminal,
        field_logical_terminal,
        metadata_token_offsets,
        DOCUMENTS=document_count,
        DOCUMENT_BITS=max(1, document_count.bit_length()),
        CONTENT_CAPACITY=content_row_count,
        BLOCK=256,
    )



__all__ = [
    "SparseEncoderPrefixLayouts",
    "allocate_sparse_encoder_prefix_tensors",
    "fill_sparse_encoder_prefix_tensors",
]
