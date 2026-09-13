"""Ragged literal-prefix and H-row interleave without semantic dispatch."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from src.data.header import PackedLiteralPrefixLayout


class PackedLiteralPrefixSpanPositions(NamedTuple):
    """Literal/body source positions aligned to one physical row selection."""

    literal_physical_positions: torch.Tensor
    literal_row_positions: torch.Tensor
    continuous_physical_positions: torch.Tensor
    continuous_row_positions: torch.Tensor


class PackedSortedRelationIntersection(NamedTuple):
    """Query and source rows for one sorted relation intersection."""

    query_positions: torch.Tensor
    source_positions: torch.Tensor


@triton.jit
def _sorted_relation_intersection_kernel(probes, table, insertions, present, count, table_count, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < count
    value = tl.load(probes + row, live, other=0)
    low = tl.zeros((BLOCK,), tl.int64)
    high = tl.full((BLOCK,), table_count, tl.int64)
    searching = live & (low < high)
    while tl.sum(searching.to(tl.int32), 0) > 0:
        middle = (low + high) // 2
        advance = tl.load(table + middle, searching, other=0) < value
        low = tl.where(searching & advance, middle + 1, low)
        high = tl.where(searching & ~advance, middle, high)
        searching = live & (low < high)
    found = live & (low < table_count)
    found = found & (tl.load(table + low, found, other=0) == value)
    tl.store(insertions + row, low, live)
    tl.store(present + row, found, live)


def packed_sorted_relation_intersection(
    source_positions: torch.Tensor,
    query_positions: torch.Tensor,
) -> PackedSortedRelationIntersection:
    """Join sorted unique position relations by streaming the smaller operand."""

    source_is_probe = source_positions.shape[0] <= query_positions.shape[0]
    probes, table = (source_positions, query_positions) if source_is_probe else (query_positions, source_positions)
    insertions = torch.empty_like(probes)
    present = torch.empty(probes.shape[0], dtype=torch.bool, device=probes.device)
    if probes.numel():
        _sorted_relation_intersection_kernel[(triton.cdiv(probes.numel(), 256),)](
            probes, table, insertions, present, probes.numel(), table.numel(), BLOCK=256,
        )
    probe_positions = torch.nonzero(present).flatten()
    table_positions = insertions.index_select(0, probe_positions)
    return PackedSortedRelationIntersection(
        *((table_positions, probe_positions) if source_is_probe else (probe_positions, table_positions))
    )


def packed_literal_prefix_span_positions(
    layout: PackedLiteralPrefixLayout,
    physical_positions: torch.Tensor,
) -> PackedLiteralPrefixSpanPositions:
    """Resolve packed sequence rows to their literal or continuous operands."""

    literal = packed_sorted_relation_intersection(
        layout.literal_positions,
        physical_positions,
    )
    continuous = packed_sorted_relation_intersection(
        layout.continuous_positions,
        physical_positions,
    )
    return PackedLiteralPrefixSpanPositions(
        literal_physical_positions=literal.query_positions,
        literal_row_positions=literal.source_positions,
        continuous_physical_positions=continuous.query_positions,
        continuous_row_positions=continuous.source_positions,
    )


__all__ = [
    "PackedLiteralPrefixSpanPositions",
    "PackedSortedRelationIntersection",
    "packed_literal_prefix_span_positions",
    "packed_sorted_relation_intersection",
]
