"""Ragged literal-prefix and H-row interleave without semantic dispatch."""

from typing import NamedTuple

import torch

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


def packed_sorted_relation_intersection(
    source_positions: torch.Tensor,
    query_positions: torch.Tensor,
) -> PackedSortedRelationIntersection:
    insertions = torch.searchsorted(source_positions, query_positions)
    searchable = torch.cat(
        (source_positions, source_positions.new_full((1,), -1))
    )
    present = searchable.index_select(
        0,
        insertions.clamp_max(source_positions.shape[0]),
    ).eq(query_positions)
    present_queries = torch.nonzero(present).flatten()
    return PackedSortedRelationIntersection(
        query_positions=present_queries,
        source_positions=insertions.index_select(0, present_queries),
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
