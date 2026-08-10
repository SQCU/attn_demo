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


@triton.jit
def _compose_counted_positions_kernel(
    outer_positions,
    inner_positions,
    logical_count,
    output,
    ROWS: tl.constexpr,
    OUTER_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = (rows < ROWS) & (rows < tl.load(logical_count))
    middle = tl.load(inner_positions + rows, mask=live, other=0)
    live &= (middle >= 0) & (middle < OUTER_ROWS)
    result = tl.load(outer_positions + middle, mask=live, other=0)
    tl.store(output + rows, result, mask=live)


def compose_counted_positions(
    outer_positions: torch.Tensor,
    inner_positions: torch.Tensor,
    logical_count: torch.Tensor,
) -> torch.Tensor:
    """Compose two Kcap index maps without reading unpublished inner rows."""

    output = torch.empty_like(inner_positions)
    _compose_counted_positions_kernel[(triton.cdiv(output.shape[0], 256),)](
        outer_positions,
        inner_positions,
        logical_count,
        output,
        ROWS=output.shape[0],
        OUTER_ROWS=outer_positions.shape[0],
        BLOCK=256,
    )
    return output


@triton.jit
def _packed_document_id(
    content_offsets,
    row,
    EXTRA_ROWS_PER_DOCUMENT: tl.constexpr,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_BITS: tl.constexpr,
):
    lower = tl.zeros(row.shape, dtype=tl.int64)
    upper = tl.full(row.shape, DOCUMENTS, dtype=tl.int64)
    for _ in tl.static_range(0, DOCUMENT_BITS):
        midpoint = (lower + upper + 1) // 2
        boundary = tl.load(content_offsets + midpoint).to(tl.int64)
        boundary += midpoint * EXTRA_ROWS_PER_DOCUMENT
        at_or_after = row >= boundary
        lower = tl.where(at_or_after, midpoint, lower)
        upper = tl.where(at_or_after, upper, midpoint - 1)
    return lower


@triton.jit(
    do_not_specialize=[
        "route_rows",
        "metadata_rows",
        "field_rows",
        "route_literal_rows",
        "metadata_literal_rows",
    ],
    do_not_specialize_on_alignment=[
        "route_rows",
        "metadata_rows",
        "field_rows",
        "route_literal_rows",
        "metadata_literal_rows",
    ],
)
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
    route_rows,
    metadata_rows,
    field_rows,
    route_literal_rows,
    metadata_literal_rows,
    route_literal_terminal,
    metadata_literal_terminal,
    field_literal_terminal,
    route_logical_terminal,
    metadata_logical_terminal,
    field_logical_terminal,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_BITS: tl.constexpr,
    ROUTE_ROWS_PER_DOCUMENT: tl.constexpr,
    METADATA_ROWS_PER_DOCUMENT: tl.constexpr,
    CONTENT_CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)

    content_terminal = tl.minimum(
        tl.load(content_logical_rows).to(tl.int64),
        CONTENT_CAPACITY,
    )
    route_terminal = content_terminal + DOCUMENTS * ROUTE_ROWS_PER_DOCUMENT
    metadata_terminal = route_terminal + DOCUMENTS * METADATA_ROWS_PER_DOCUMENT
    field_terminal = content_terminal + DOCUMENTS
    first = row == 0
    tl.store(
        route_literal_terminal,
        DOCUMENTS * ROUTE_ROWS_PER_DOCUMENT,
        mask=first,
    )
    tl.store(
        metadata_literal_terminal,
        DOCUMENTS * METADATA_ROWS_PER_DOCUMENT,
        mask=first,
    )
    tl.store(field_literal_terminal, DOCUMENTS, mask=first)
    tl.store(route_logical_terminal, route_terminal, mask=first)
    tl.store(metadata_logical_terminal, metadata_terminal, mask=first)
    tl.store(field_logical_terminal, field_terminal, mask=first)

    header_live = row <= DOCUMENTS
    content_header = tl.load(
        content_offsets + row,
        mask=header_live,
        other=0,
    ).to(tl.int64)
    route_header = content_header + row * ROUTE_ROWS_PER_DOCUMENT
    metadata_header = route_header + row * METADATA_ROWS_PER_DOCUMENT
    field_header = content_header + row
    tl.store(route_document_offsets + row, route_header, mask=header_live)
    tl.store(
        metadata_document_offsets + row,
        metadata_header,
        mask=header_live,
    )
    tl.store(field_document_offsets + row, field_header, mask=header_live)

    route_live = row < route_terminal
    route_document = _packed_document_id(
        content_offsets,
        row,
        ROUTE_ROWS_PER_DOCUMENT,
        DOCUMENTS,
        DOCUMENT_BITS,
    )
    route_start = tl.load(
        content_offsets + route_document,
        mask=route_live,
        other=0,
    ).to(tl.int64) + route_document * ROUTE_ROWS_PER_DOCUMENT
    tl.store(
        route_local_ordinals + row,
        row - route_start,
        mask=route_live,
    )

    route_literal_live = row < DOCUMENTS * ROUTE_ROWS_PER_DOCUMENT
    route_literal_document = row // ROUTE_ROWS_PER_DOCUMENT
    route_literal_local = row % ROUTE_ROWS_PER_DOCUMENT
    route_literal_start = tl.load(
        content_offsets + route_literal_document,
        mask=route_literal_live,
        other=0,
    ).to(tl.int64) + route_literal_document * ROUTE_ROWS_PER_DOCUMENT
    tl.store(
        route_literal_positions + row,
        route_literal_start + route_literal_local,
        mask=route_literal_live,
    )

    content_live = row < content_terminal
    content_document = _packed_document_id(
        content_offsets,
        row,
        0,
        DOCUMENTS,
        DOCUMENT_BITS,
    )
    tl.store(
        route_continuous_positions + row,
        row + (content_document + 1) * ROUTE_ROWS_PER_DOCUMENT,
        mask=content_live,
    )

    metadata_live = row < metadata_terminal
    metadata_document = _packed_document_id(
        content_offsets,
        row,
        ROUTE_ROWS_PER_DOCUMENT + METADATA_ROWS_PER_DOCUMENT,
        DOCUMENTS,
        DOCUMENT_BITS,
    )
    metadata_start = tl.load(
        content_offsets + metadata_document,
        mask=metadata_live,
        other=0,
    ).to(tl.int64) + metadata_document * (
        ROUTE_ROWS_PER_DOCUMENT + METADATA_ROWS_PER_DOCUMENT
    )
    tl.store(
        metadata_local_ordinals + row,
        row - metadata_start,
        mask=metadata_live,
    )

    metadata_literal_live = row < DOCUMENTS * METADATA_ROWS_PER_DOCUMENT
    metadata_literal_document = row // METADATA_ROWS_PER_DOCUMENT
    metadata_literal_local = row % METADATA_ROWS_PER_DOCUMENT
    metadata_literal_start = tl.load(
        content_offsets + metadata_literal_document,
        mask=metadata_literal_live,
        other=0,
    ).to(tl.int64) + metadata_literal_document * (
        ROUTE_ROWS_PER_DOCUMENT + METADATA_ROWS_PER_DOCUMENT
    )
    tl.store(
        metadata_literal_positions + row,
        metadata_literal_start + metadata_literal_local,
        mask=metadata_literal_live,
    )

    tl.store(
        metadata_continuous_positions + row,
        row + (route_document + 1) * METADATA_ROWS_PER_DOCUMENT,
        mask=route_live,
    )

    field_live = row < field_terminal
    field_document = _packed_document_id(
        content_offsets,
        row,
        1,
        DOCUMENTS,
        DOCUMENT_BITS,
    )
    field_start = tl.load(
        content_offsets + field_document,
        mask=field_live,
        other=0,
    ).to(tl.int64) + field_document
    tl.store(
        field_local_ordinals + row,
        row - field_start,
        mask=field_live,
    )
    tl.store(
        field_literal_positions + row,
        field_header,
        mask=row < DOCUMENTS,
    )
    tl.store(
        field_continuous_positions + row,
        row + content_document + 1,
        mask=content_live,
    )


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
    )


def fill_sparse_encoder_prefix_tensors(
    layouts: SparseEncoderPrefixLayouts,
    content_document_offsets: torch.Tensor,
    content_logical_row_count: torch.Tensor,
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
    if content_document_offsets.shape[0] > layouts.route.document_offsets.shape[0]:
        raise ValueError(
            "prefix batch document count exceeds the workspace"
        )
    document_capacity = layouts.route.document_offsets.shape[0] - 1
    route_rows_per_document = (
        layouts.route.literal_positions.shape[0] // document_capacity
    )
    metadata_rows_per_document = (
        layouts.metadata.literal_positions.shape[0] // document_capacity
    )
    content_row_count = layouts.route.continuous_positions.shape[0]
    route_rows = layouts.route.local_ordinals.shape[0]
    metadata_rows = layouts.metadata.local_ordinals.shape[0]
    field_rows = layouts.field.local_ordinals.shape[0]
    route_literal_rows = layouts.route.literal_positions.shape[0]
    metadata_literal_rows = layouts.metadata.literal_positions.shape[0]
    maximum_rows = max(
        metadata_rows,
        field_rows,
        route_rows,
        content_row_count,
        metadata_literal_rows,
        route_literal_rows,
        document_count + 1,
    )
    _sparse_encoder_prefix_kernel[(triton.cdiv(maximum_rows, 256),)](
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
        route_rows,
        metadata_rows,
        field_rows,
        route_literal_rows,
        metadata_literal_rows,
        route_literal_terminal,
        metadata_literal_terminal,
        field_literal_terminal,
        route_logical_terminal,
        metadata_logical_terminal,
        field_logical_terminal,
        DOCUMENTS=document_count,
        DOCUMENT_BITS=max(1, document_count.bit_length()),
        ROUTE_ROWS_PER_DOCUMENT=route_rows_per_document,
        METADATA_ROWS_PER_DOCUMENT=metadata_rows_per_document,
        CONTENT_CAPACITY=content_row_count,
        BLOCK=256,
    )


@triton.jit(
    do_not_specialize=[
        "row_count",
        "block_count",
        "local_window",
    ],
    do_not_specialize_on_alignment=[
        "row_count",
        "block_count",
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
    row_count,
    block_count,
    local_window,
    DOCUMENTS: tl.constexpr,
    DOCUMENT_BITS: tl.constexpr,
    ATTENTION_BLOCK: tl.constexpr,
    CANDIDATE_CAPACITY: tl.constexpr,
    CANDIDATE_BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    program = tl.program_id(0)
    rows = program * ROWS + tl.arange(0, ROWS)
    physical_row = rows < row_count
    logical_terminal = tl.minimum(
        tl.load(logical_row_terminal).to(tl.int64),
        row_count,
    )
    row_live = physical_row & (rows < logical_terminal)
    row_documents = _packed_document_id(
        document_offsets,
        rows,
        0,
        DOCUMENTS,
        DOCUMENT_BITS,
    )
    tl.store(
        document_ids + rows,
        tl.where(row_live, row_documents, 0),
        mask=physical_row,
    )

    physical_block = program < block_count
    block_start = program * ATTENTION_BLOCK
    block_live = physical_block & (block_start < logical_terminal)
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
        program - first_key_block + 1,
        0,
    )
    tl.store(
        candidate_counts + program,
        candidate_count,
        mask=physical_block,
    )

    slots = tl.arange(0, CANDIDATE_BLOCK)
    slot_in_capacity = slots < CANDIDATE_CAPACITY
    slot_live = block_live & slot_in_capacity & (slots < candidate_count)
    candidates = first_key_block + slots
    matrix_base = program * CANDIDATE_CAPACITY
    tl.store(
        candidate_indices + matrix_base + slots,
        tl.where(slot_live, candidates, 0),
        mask=physical_block & slot_in_capacity,
    )

    key_end_row = tl.minimum(
        (program + 1) * ATTENTION_BLOCK - 1,
        logical_terminal - 1,
    )
    safe_key_end_row = tl.where(block_live, key_end_row, 0)
    key_end_document = _packed_document_id(
        document_offsets,
        safe_key_end_row,
        0,
        DOCUMENTS,
        DOCUMENT_BITS,
    )
    document_end_row = tl.load(
        document_offsets + key_end_document + 1,
        mask=block_live,
        other=1,
    ).to(tl.int64) - 1
    last_query_row = tl.minimum(
        document_end_row,
        key_end_row + local_window - 1,
    )
    last_query_row = tl.minimum(last_query_row, logical_terminal - 1)
    last_query_block = last_query_row // ATTENTION_BLOCK
    query_count = tl.where(
        block_live,
        last_query_block - program + 1,
        0,
    )
    tl.store(query_counts + program, query_count, mask=physical_block)
    query_live = block_live & slot_in_capacity & (slots < query_count)
    tl.store(
        query_indices + matrix_base + slots,
        tl.where(query_live, program + slots, 0),
        mask=physical_block & slot_in_capacity,
    )


@triton.jit
def _compact_attention_live_list_kernel(
    candidate_counts,
    candidate_indices,
    live_offsets,
    live_list,
    block_count,
    CANDIDATE_CAPACITY: tl.constexpr,
    CANDIDATE_BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    slots = tl.arange(0, CANDIDATE_BLOCK)
    live_block = block < block_count
    count = tl.load(candidate_counts + block, mask=live_block, other=0)
    live = live_block & (slots < count)
    source = block * CANDIDATE_CAPACITY + slots
    destination = tl.load(
        live_offsets + block,
        mask=live_block,
        other=0,
    ).to(tl.int64) + slots
    values = tl.load(candidate_indices + source, mask=live, other=0)
    tl.store(live_list + destination, values, mask=live)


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
    candidate_counts = torch.empty(
        block_count, dtype=torch.int32, device=device
    )
    candidate_indices = torch.empty(
        (block_count, candidate_capacity),
        dtype=torch.int32,
        device=device,
    )
    query_counts = torch.empty_like(candidate_counts)
    query_indices = torch.empty_like(candidate_indices)
    live_offsets = torch.empty(
        block_count + 1,
        dtype=torch.int32,
        device=device,
    )
    list_capacity = block_count * candidate_capacity
    live_list = torch.empty(
        list_capacity,
        dtype=torch.int32,
        device=device,
    )
    return SparseAttentionBandTensors(
        document_ids,
        candidate_counts,
        candidate_indices,
        query_counts,
        query_indices,
        live_offsets,
        live_list,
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
        live_offsets,
        live_list,
    ) = tensors
    row_count = positions.shape[0]
    if document_count > document_offsets.shape[0] - 1:
        raise ValueError("attention document count exceeds its offset carrier")
    block_count = candidate_counts.shape[0]
    candidate_capacity = candidate_indices.shape[1]
    grid = (max(triton.cdiv(row_count, 256), block_count),)
    _sparse_attention_band_kernel[grid](
        document_offsets,
        positions,
        logical_row_terminal,
        document_ids,
        candidate_counts,
        candidate_indices,
        query_counts,
        query_indices,
        row_count,
        block_count,
        local_window,
        DOCUMENTS=document_count,
        DOCUMENT_BITS=max(1, document_count.bit_length()),
        ATTENTION_BLOCK=block_size,
        CANDIDATE_CAPACITY=candidate_capacity,
        CANDIDATE_BLOCK=triton.next_power_of_2(candidate_capacity),
        ROWS=256,
    )
    live_offsets[:1].zero_()
    torch.cumsum(candidate_counts, 0, dtype=torch.int32, out=live_offsets[1:])
    _compact_attention_live_list_kernel[(block_count,)](
        candidate_counts,
        candidate_indices,
        live_offsets,
        live_list,
        block_count,
        CANDIDATE_CAPACITY=candidate_capacity,
        CANDIDATE_BLOCK=triton.next_power_of_2(candidate_capacity),
    )


__all__ = [
    "SparseEncoderPrefixLayouts",
    "allocate_sparse_attention_band_tensors",
    "allocate_sparse_encoder_prefix_tensors",
    "compose_counted_positions",
    "fill_sparse_attention_band_tensors",
    "fill_sparse_encoder_prefix_tensors",
]
