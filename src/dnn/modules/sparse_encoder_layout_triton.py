"""Direct O(K) sparse encoder prefix geometry without scan launch chains."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from de_fault_transformer.packed_literal_prefix import PackedLiteralPrefixLayout

from .sparse_packed_attention import SparseAttentionBandTensors


class SparseEncoderPrefixLayouts(NamedTuple):
    """Named route, metadata, and field prefix layouts for one sparse pack."""

    route: PackedLiteralPrefixLayout
    metadata: PackedLiteralPrefixLayout
    field: PackedLiteralPrefixLayout
    composed_content_positions: torch.Tensor


class RectangularAttentionLayout(NamedTuple):
    """Document-major attention rows with one bounded sequence axis."""

    compact_to_batched: torch.Tensor
    content_positions: torch.Tensor
    positions: torch.Tensor
    document_lengths: torch.Tensor
    physical_terminal: torch.Tensor
    overflow: torch.Tensor
    rows_per_document: int


_LAYOUT_MAX_PROGRAMS = 128


def _layout_program_count(capacity: int, block: int) -> int:
    return max(
        1,
        min(_LAYOUT_MAX_PROGRAMS, triton.cdiv(capacity, block)),
    )


@triton.jit
def _compose_counted_positions_kernel(
    outer_positions,
    inner_positions,
    logical_count,
    output,
    ROW_CAPACITY: tl.constexpr,
    OUTER_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    terminal = tl.minimum(
        tl.maximum(tl.load(logical_count).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    row_start = tl.program_id(0) * BLOCK
    row_step = tl.num_programs(0) * BLOCK
    lanes = tl.arange(0, BLOCK)
    while row_start < terminal:
        rows = row_start + lanes
        live = rows < terminal
        middle = tl.load(inner_positions + rows, mask=live, other=0)
        live &= (middle >= 0) & (middle < OUTER_ROWS)
        result = tl.load(outer_positions + middle, mask=live, other=0)
        tl.store(output + rows, result, mask=live)
        row_start += row_step


def compose_counted_positions(
    outer_positions: torch.Tensor,
    inner_positions: torch.Tensor,
    logical_count: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Compose two Kcap index maps into caller-owned storage."""

    _compose_counted_positions_kernel[
        (_layout_program_count(output.shape[0], 256),)
    ](
        outer_positions,
        inner_positions,
        logical_count,
        output,
        ROW_CAPACITY=output.shape[0],
        OUTER_ROWS=outer_positions.shape[0],
        BLOCK=256,
    )
    return output


@triton.jit
def _packed_document_id_from_offsets(
    document_offsets,
    row,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_BITS: tl.constexpr,
):
    lower = tl.zeros(row.shape, dtype=tl.int64)
    upper = tl.full(row.shape, DOCUMENTS, dtype=tl.int64)
    for _ in tl.static_range(0, DOCUMENT_BITS):
        midpoint = (lower + upper + 1) // 2
        boundary = tl.load(document_offsets + midpoint).to(tl.int64)
        at_or_after = row >= boundary
        lower = tl.where(at_or_after, midpoint, lower)
        upper = tl.where(at_or_after, upper, midpoint - 1)
    return lower


@triton.jit
def _rectangular_attention_layout_kernel(
    document_offsets,
    compact_positions,
    compact_terminal,
    compact_to_batched,
    document_lengths,
    overflow,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_BITS: tl.constexpr,
    COMPACT_ROWS: tl.constexpr,
    ROWS_PER_DOCUMENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    terminal = tl.minimum(tl.load(compact_terminal), COMPACT_ROWS)
    live = rows < terminal
    document = _packed_document_id_from_offsets(
        document_offsets,
        rows,
        DOCUMENTS,
        DOCUMENT_BITS,
    )
    local = tl.load(compact_positions + rows, mask=live, other=0)
    admitted = live & (local < ROWS_PER_DOCUMENT)
    tl.store(
        compact_to_batched + rows,
        tl.where(
            admitted,
            document * ROWS_PER_DOCUMENT + local,
            -1,
        ),
        mask=live,
    )
    tl.atomic_or(
        overflow,
        1,
        mask=live & ~admitted,
    )

    document_live = rows < DOCUMENTS
    start = tl.load(
        document_offsets + rows,
        mask=document_live,
        other=0,
    )
    stop = tl.load(
        document_offsets + rows + 1,
        mask=document_live,
        other=0,
    )
    length = stop - start
    tl.store(
        document_lengths + rows,
        tl.minimum(length, ROWS_PER_DOCUMENT),
        mask=document_live,
    )
    tl.atomic_or(
        overflow,
        1,
        mask=document_live & (length > ROWS_PER_DOCUMENT),
    )


def allocate_rectangular_attention_layout(
    reference: torch.Tensor,
    *,
    compact_row_capacity: int,
    content_row_capacity: int,
    document_capacity: int,
) -> RectangularAttentionLayout:
    """Allocate one `[documents, rows]` attention carrier description."""

    rows_per_document = (
        compact_row_capacity + document_capacity - 1
    ) // document_capacity
    device = reference.device
    return RectangularAttentionLayout(
        compact_to_batched=torch.empty(
            compact_row_capacity, dtype=torch.int64, device=device
        ),
        content_positions=torch.empty(
            content_row_capacity, dtype=torch.int64, device=device
        ),
        positions=torch.arange(
            rows_per_document, dtype=torch.int64, device=device
        ).expand(document_capacity, rows_per_document),
        document_lengths=torch.empty(
            document_capacity, dtype=torch.int64, device=device
        ),
        physical_terminal=torch.full(
            (),
            document_capacity * rows_per_document,
            dtype=torch.int32,
            device=device,
        ),
        overflow=torch.zeros((), dtype=torch.int32, device=device),
        rows_per_document=rows_per_document,
    )


def fill_rectangular_attention_layout(
    layout: RectangularAttentionLayout,
    document_offsets: torch.Tensor,
    compact_positions: torch.Tensor,
    compact_terminal: torch.Tensor,
) -> None:
    """Map a compact document-major carrier into fixed document tiles."""

    document_count = document_offsets.shape[0] - 1
    layout.overflow.zero_()
    _rectangular_attention_layout_kernel[
        (_layout_program_count(
            max(layout.compact_to_batched.shape[0], document_count),
            256,
        ),)
    ](
        document_offsets,
        compact_positions,
        compact_terminal,
        layout.compact_to_batched,
        layout.document_lengths,
        layout.overflow,
        DOCUMENTS=document_count,
        DOCUMENT_BITS=max(1, document_count.bit_length()),
        COMPACT_ROWS=layout.compact_to_batched.shape[0],
        ROWS_PER_DOCUMENT=layout.rows_per_document,
        BLOCK=256,
    )


@triton.jit
def _route_document_offsets_kernel(
    content_offsets,
    metadata_token_offsets,
    active_route_stage_counts,
    route_document_offsets,
    metadata_document_offsets,
    field_document_offsets,
    DOCUMENTS: tl.constexpr,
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
    content = tl.load(
        content_offsets + document,
        mask=document <= DOCUMENTS,
        other=0,
    ).to(tl.int64)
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
        content + document,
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
    field_terminal = content_terminal + DOCUMENTS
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
    tl.store(field_literal_terminal, DOCUMENTS, mask=first)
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
        documents = _packed_document_id_from_offsets(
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
        documents = _packed_document_id_from_offsets(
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
            rows + documents + 1,
            mask=live,
        )
        content_start_row += row_step

    metadata_start_row = row_start
    while metadata_start_row < metadata_terminal:
        rows = metadata_start_row + lanes
        live = rows < metadata_terminal
        documents = _packed_document_id_from_offsets(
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
        documents = _packed_document_id_from_offsets(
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
        documents = _packed_document_id_from_offsets(
            field_document_offsets,
            rows,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        starts = tl.load(
            content_offsets + documents,
            mask=live,
            other=0,
        ).to(tl.int64) + documents
        tl.store(field_local_ordinals + rows, rows - starts, mask=live)
        field_start_row += row_step

    field_literal_start_row = row_start
    while field_literal_start_row < DOCUMENTS:
        rows = field_literal_start_row + lanes
        live = rows < DOCUMENTS
        content_header = tl.load(
            content_offsets + rows,
            mask=live,
            other=0,
        ).to(tl.int64)
        tl.store(
            field_literal_positions + rows,
            content_header + rows,
            mask=live,
        )
        field_literal_start_row += row_step


def allocate_sparse_encoder_prefix_tensors(
    reference: torch.Tensor,
    *,
    content_row_count: int,
    document_count: int,
    route_rows_per_document: int,
    metadata_rows_per_document: int,
) -> SparseEncoderPrefixLayouts:
    """Allocate one stable prefix carrier outside the model forward."""

    device = reference.device
    route_literal_rows = document_count * route_rows_per_document
    metadata_literal_rows = document_count * metadata_rows_per_document
    route_rows = content_row_count + route_literal_rows
    metadata_rows = route_rows + metadata_literal_rows
    field_rows = content_row_count + document_count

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
    field_literal_positions = vector(document_count)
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
        BLOCK=triton.next_power_of_2(document_count + 1),
    )
    _sparse_encoder_prefix_kernel[
        (_layout_program_count(maximum_rows, 256),)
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
        route_logical_terminal,
        metadata_logical_terminal,
        field_logical_terminal,
        metadata_token_offsets,
        DOCUMENTS=document_count,
        DOCUMENT_BITS=max(1, document_count.bit_length()),
        CONTENT_CAPACITY=content_row_count,
        BLOCK=256,
    )


@triton.jit(
    do_not_specialize=[
        "local_window",
    ],
    do_not_specialize_on_alignment=[
        "local_window",
    ],
)
def _sparse_attention_band_kernel(
    document_offsets,
    positions,
    logical_row_terminal,
    document_ids,
    candidate_counts,
    candidate_indices,
    query_counts,
    query_indices,
    local_window,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_BITS: tl.constexpr,
    ATTENTION_BLOCK: tl.constexpr,
    CANDIDATE_CAPACITY: tl.constexpr,
    CANDIDATE_BLOCK: tl.constexpr,
    ROW_CAPACITY: tl.constexpr,
    BLOCK_CAPACITY: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    logical_terminal = tl.minimum(
        tl.maximum(tl.load(logical_row_terminal).to(tl.int64), 0),
        ROW_CAPACITY,
    )
    program = tl.program_id(0)
    program_count = tl.num_programs(0)
    lanes = tl.arange(0, BLOCK_ROWS)
    row_start = program * BLOCK_ROWS
    row_step = program_count * BLOCK_ROWS
    while row_start < logical_terminal:
        rows = row_start + lanes
        live = rows < logical_terminal
        row_documents = _packed_document_id_from_offsets(
            document_offsets,
            rows,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        tl.store(document_ids + rows, row_documents, mask=live)
        row_start += row_step

    live_block_terminal = tl.minimum(
        (logical_terminal + ATTENTION_BLOCK - 1) // ATTENTION_BLOCK,
        BLOCK_CAPACITY,
    )
    slots = tl.arange(0, CANDIDATE_BLOCK)
    slot_in_capacity = slots < CANDIDATE_CAPACITY
    block = program
    while block < BLOCK_CAPACITY:
        block_live = block < live_block_terminal
        block_start = block * ATTENTION_BLOCK
        block_position = tl.load(
            positions + block_start,
            mask=block_live,
            other=0,
        ).to(tl.int64)
        first_key_row = block_start - tl.minimum(
            block_position,
            local_window - 1,
        )
        first_key_block = first_key_row // ATTENTION_BLOCK
        candidate_count = tl.where(
            block_live,
            block - first_key_block + 1,
            0,
        )
        tl.store(candidate_counts + block, candidate_count)
        slot_live = block_live & slot_in_capacity & (slots < candidate_count)
        matrix_base = block * CANDIDATE_CAPACITY
        tl.store(
            candidate_indices + matrix_base + slots,
            first_key_block + slots,
            mask=slot_live,
        )

        key_end_row = tl.minimum(
            (block + 1) * ATTENTION_BLOCK - 1,
            logical_terminal - 1,
        )
        key_end_document = _packed_document_id_from_offsets(
            document_offsets,
            key_end_row,
            DOCUMENTS,
            DOCUMENT_BITS,
        )
        document_end_row = tl.load(
            document_offsets + key_end_document + 1,
        ).to(tl.int64) - 1
        last_query_row = tl.minimum(
            document_end_row,
            key_end_row + local_window - 1,
        )
        last_query_row = tl.minimum(last_query_row, logical_terminal - 1)
        last_query_block = last_query_row // ATTENTION_BLOCK
        query_count = tl.where(
            block_live,
            last_query_block - block + 1,
            0,
        )
        tl.store(query_counts + block, query_count)
        query_live = block_live & slot_in_capacity & (slots < query_count)
        tl.store(
            query_indices + matrix_base + slots,
            block + slots,
            mask=query_live,
        )
        block += program_count


def allocate_sparse_attention_band_tensors(
    document_offsets: torch.Tensor,
    positions: torch.Tensor,
    *,
    local_window: int,
    block_size: int = 128,
) -> SparseAttentionBandTensors:
    """Allocate one stable counted attention-band carrier."""

    row_count = positions.shape[0]
    document_count = document_offsets.shape[0] - 1
    block_count = triton.cdiv(row_count, block_size)
    candidate_capacity = triton.cdiv(
        local_window + block_size - 1,
        block_size,
    )
    device = positions.device
    document_ids = torch.empty(
        row_count, dtype=torch.int64, device=device
    )
    candidate_counts = torch.zeros(
        block_count, dtype=torch.int32, device=device
    )
    candidate_indices = torch.empty(
        (block_count, candidate_capacity),
        dtype=torch.int32,
        device=device,
    )
    query_counts = torch.zeros_like(candidate_counts)
    query_indices = torch.empty_like(candidate_indices)
    return SparseAttentionBandTensors(
        document_ids,
        candidate_counts,
        candidate_indices,
        query_counts,
        query_indices,
    )


def fill_sparse_attention_band_tensors(
    tensors: SparseAttentionBandTensors,
    document_offsets: torch.Tensor,
    positions: torch.Tensor,
    logical_row_terminal: torch.Tensor,
    *,
    document_count: int,
    local_window: int,
    block_size: int = 128,
) -> None:
    """Fill a preallocated linear BlockMask carrier under a device terminal."""

    (
        document_ids,
        candidate_counts,
        candidate_indices,
        query_counts,
        query_indices,
    ) = tensors
    row_count = positions.shape[0]
    block_count = candidate_counts.shape[0]
    candidate_capacity = candidate_indices.shape[1]
    programs = _layout_program_count(
        max(row_count, block_count * block_size),
        256,
    )
    grid = (programs,)
    _sparse_attention_band_kernel[grid](
        document_offsets,
        positions,
        logical_row_terminal,
        document_ids,
        candidate_counts,
        candidate_indices,
        query_counts,
        query_indices,
        local_window,
        DOCUMENTS=document_count,
        DOCUMENT_BITS=max(1, document_count.bit_length()),
        ATTENTION_BLOCK=block_size,
        CANDIDATE_CAPACITY=candidate_capacity,
        CANDIDATE_BLOCK=triton.next_power_of_2(candidate_capacity),
        ROW_CAPACITY=row_count,
        BLOCK_CAPACITY=block_count,
        BLOCK_ROWS=256,
    )
__all__ = [
    "RectangularAttentionLayout",
    "SparseEncoderPrefixLayouts",
    "allocate_rectangular_attention_layout",
    "allocate_sparse_attention_band_tensors",
    "allocate_sparse_encoder_prefix_tensors",
    "compose_counted_positions",
    "fill_sparse_attention_band_tensors",
    "fill_rectangular_attention_layout",
    "fill_sparse_encoder_prefix_tensors",
]
