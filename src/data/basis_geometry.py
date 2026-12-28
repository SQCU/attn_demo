"""Ragged dimension-generic geometry records for basis documents.

Every document is represented by one summary record followed by its axis,
refinement-stage-event, and source-owned records.  Record tags describe this
integer grammar only; they never select a basis, model operation, projection,
metric, or synthesis functional.

The summary's support-RMS column is the complete-document epsilon/ZTC support
statistic in Q16 log2 coordinates. It carries no neural preconditioning scale.
"""

from __future__ import annotations

import torch

from .finite_schedule import exclusive_prefix_offsets
from .source_sampling import (
    packed_owner_ids,
    packed_owner_local_positions,
)
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows


BASIS_GEOMETRY_SUMMARY_RECORD = 1
BASIS_GEOMETRY_AXIS_RECORD = 2
BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD = 3
BASIS_GEOMETRY_SOURCE_RECORD = 4
BASIS_GEOMETRY_ORDERING_RECORD = 5
BASIS_GEOMETRY_SELECTED_INTERVAL_RECORD = 6

BASIS_GEOMETRY_RECORD_TAG_COLUMN = 0

SUMMARY_BODY_ROW_COUNT_COLUMN = 1
SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN = 3
SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN = 6
SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN = 7
SUMMARY_AXIS_RECORD_COUNT_COLUMN = 8
SUMMARY_TEMPORAL_AXIS_COUNT_COLUMN = 9
SUMMARY_REFINEMENT_STAGE_COUNT_COLUMN = 10
SUMMARY_REFINEMENT_STAGE_EVENT_COUNT_COLUMN = 11
SUMMARY_SOURCE_RECORD_COUNT_COLUMN = 12
SUMMARY_ADDRESS_COLUMN_COUNT_COLUMN = 13
SUMMARY_ORDERING_RECORD_COUNT_COLUMN = 14
SUMMARY_COEFFICIENTS_PER_PATCH_COLUMN = 15

AXIS_LOCAL_ORDINAL_COLUMN = 1
AXIS_EXTENT_COLUMN = 2
AXIS_ROOT_EXTENT_COLUMN = 3
AXIS_DIGIT_COUNT_COLUMN = 9
AXIS_RECORD_USED_COLUMN_COUNT = 10

AXIS_VALUE_LOCAL_ORDINAL = 0
AXIS_VALUE_EXTENT = 1
REFINEMENT_STAGE_EVENT_STAGE_COLUMN = 1
REFINEMENT_STAGE_EVENT_RADIX_COLUMN = 5

REFINEMENT_STAGE_EVENT_VALUE_STAGE = 0
REFINEMENT_STAGE_EVENT_VALUE_AXIS_ORDINAL = 2
REFINEMENT_STAGE_EVENT_VALUE_AXIS_DIGIT_ORDINAL = 3
REFINEMENT_STAGE_EVENT_VALUE_RADIX = 4

SOURCE_RECORD_LOCAL_TAG_COLUMN = 1
SOURCE_RECORD_PAYLOAD_BEGIN_COLUMN = 2

def stacked_axis_records(columns: tuple) -> "torch.Tensor":
    """Stack axis-record payload columns in the one AXIS_VALUE_* order.

    The column order is this schema's alone; every source builds its axis
    records through this constructor so the order can never fork.
    """

    match len(columns):
        case 9:
            pass
        case unsupported:
            raise TypeError(
                f"axis records take exactly nine columns, got {unsupported}"
            )
    return torch.stack(columns, dim=1)


def pack_basis_geometry(
    summary_rows: torch.Tensor,
    address_column_counts: torch.Tensor,
    temporal_axis_counts: torch.Tensor,
    refinement_stage_counts: torch.Tensor,
    axis_rows: torch.Tensor,
    axis_document_offsets: torch.Tensor,
    refinement_stage_event_rows: torch.Tensor,
    refinement_stage_event_document_offsets: torch.Tensor,
    source_rows: torch.Tensor,
    source_document_offsets: torch.Tensor,
    *,
    descriptor_width: int,
) -> PackedIntegerDescriptorRows:
    """Pack one literal geometry-record sequence for every document.

    Input row tensors contain payload columns only, in the orders declared by
    the ``*_VALUE_*`` constants.  Source rows begin with their source-owned
    local tag.  The output order within each document is summary, axes,
    refinement-stage events, then source-owned records.  The summary stores
    the literal counts needed to split that sequence; it carries no range
    table and no modality identifier. ``temporal_axis_counts`` partitions
    canonical axes as ``[0,T)`` temporal and ``[T,R)`` spatial.

    Root identities, temporal availability keys, present edges, and occupied
    paths are execution relations in ``ProductRefinementIndex``. They are
    generated from this compact source declaration and never copied into the
    neural metadata image one row at a time.
    """

    document_count = summary_rows.shape[0]
    axis_counts = axis_document_offsets.diff()
    event_counts = refinement_stage_event_document_offsets.diff()
    source_counts = source_document_offsets.diff()
    document_counts = (
        1
        + axis_counts
        + event_counts
        + source_counts
    )
    document_row_offsets = exclusive_prefix_offsets(document_counts)
    output = torch.zeros(
        document_count + axis_rows.shape[0] + refinement_stage_event_rows.shape[0] + source_rows.shape[0],
        descriptor_width,
        dtype=torch.int64,
        device=summary_rows.device,
    )

    summaries = document_row_offsets[:-1]
    output[summaries, BASIS_GEOMETRY_RECORD_TAG_COLUMN] = (
        BASIS_GEOMETRY_SUMMARY_RECORD
    )
    output[
        summaries,
        SUMMARY_BODY_ROW_COUNT_COLUMN : SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN + 1,
    ] = summary_rows.to(torch.int64)

    output[summaries, SUMMARY_AXIS_RECORD_COUNT_COLUMN] = axis_counts
    output[summaries, SUMMARY_TEMPORAL_AXIS_COUNT_COLUMN] = (
        temporal_axis_counts
    )
    output[summaries, SUMMARY_REFINEMENT_STAGE_COUNT_COLUMN] = (
        refinement_stage_counts
    )
    output[summaries, SUMMARY_REFINEMENT_STAGE_EVENT_COUNT_COLUMN] = (
        event_counts
    )
    output[summaries, SUMMARY_SOURCE_RECORD_COUNT_COLUMN] = source_counts
    output[summaries, SUMMARY_ADDRESS_COLUMN_COUNT_COLUMN] = (
        address_column_counts
    )

    axis_begins = torch.ones_like(axis_counts)
    axis_ends = axis_begins + axis_counts
    event_begins = axis_ends
    event_ends = event_begins + event_counts
    source_begins = event_ends

    axis_documents = packed_owner_ids(axis_document_offsets, row_count=axis_rows.shape[0])
    axis_positions = (
        document_row_offsets.index_select(0, axis_documents)
        + axis_begins.index_select(0, axis_documents)
        + packed_owner_local_positions(
            axis_document_offsets,
            axis_documents,
        )
    )
    output[axis_positions, BASIS_GEOMETRY_RECORD_TAG_COLUMN] = (
        BASIS_GEOMETRY_AXIS_RECORD
    )
    output[
        axis_positions,
        AXIS_LOCAL_ORDINAL_COLUMN : AXIS_DIGIT_COUNT_COLUMN + 1,
    ] = axis_rows.to(torch.int64)

    event_documents = packed_owner_ids(
        refinement_stage_event_document_offsets, row_count=refinement_stage_event_rows.shape[0],
    )
    event_positions = (
        document_row_offsets.index_select(0, event_documents)
        + event_begins.index_select(0, event_documents)
        + packed_owner_local_positions(
            refinement_stage_event_document_offsets,
            event_documents,
        )
    )
    output[event_positions, BASIS_GEOMETRY_RECORD_TAG_COLUMN] = (
        BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD
    )
    output[
        event_positions,
        REFINEMENT_STAGE_EVENT_STAGE_COLUMN : REFINEMENT_STAGE_EVENT_RADIX_COLUMN
        + 1,
    ] = refinement_stage_event_rows.to(torch.int64)

    source_documents = packed_owner_ids(source_document_offsets, row_count=source_rows.shape[0])
    source_positions = (
        document_row_offsets.index_select(0, source_documents)
        + source_begins.index_select(0, source_documents)
        + packed_owner_local_positions(
            source_document_offsets,
            source_documents,
        )
    )
    output[source_positions, BASIS_GEOMETRY_RECORD_TAG_COLUMN] = (
        BASIS_GEOMETRY_SOURCE_RECORD
    )
    output[source_positions, 1 : source_rows.shape[1] + 1] = source_rows.to(
        torch.int64
    )
    return PackedIntegerDescriptorRows(
        values=output,
        document_row_offsets=document_row_offsets,
    )


def summary_positions(geometry: PackedIntegerDescriptorRows) -> torch.Tensor:
    """Return the one summary position beginning every packed document."""

    return geometry.document_row_offsets[:-1]


def basis_geometry_with_ordering(
    geometry: PackedIntegerDescriptorRows,
    coefficients_per_patch: int,
    selected_document_ids: torch.Tensor,
    selected_complete_row_positions: torch.Tensor,
) -> PackedIntegerDescriptorRows:
    """Prefix exact Morton/patch grammar and run-coded selected correspondence.

    Ordering version 1 means temporal key, stage, stable root ordinal,
    generalized Morton prefix, then explicit non-refinable coordinates. The
    existing axis/event records carry its ordered mixed-radix digit schedule.
    Patch version 1 groups complete ordinal // K, split by source root and refinement stage;
    slot = ordinal % K and scalar lane = slot * document channel count + lane.
    Selection intervals encode (gap from previous end, count minus one), with
    the previous end reset to zero per document. Exact residual framing retains
    every complete ordinal without repeatedly encoding its absolute magnitude.
    """

    selected = selected_complete_row_positions
    begins = torch.cat((
        torch.ones_like(selected[:1], dtype=torch.bool),
        (selected_document_ids[1:] != selected_document_ids[:-1])
        | (selected[1:] != selected[:-1] + 1),
    )).nonzero().flatten()
    ends = torch.cat((begins[1:], begins.new_tensor((selected.shape[0],))))
    interval_documents = selected_document_ids.index_select(0, begins)
    document_count = geometry.document_row_offsets.shape[0] - 1
    interval_counts = torch.bincount(interval_documents, minlength=document_count)
    interval_offsets = exclusive_prefix_offsets(interval_counts)
    pairs_per_record = (geometry.values.shape[1] - 2) // 2
    block_counts = (interval_counts + pairs_per_record - 1) // pairs_per_record
    block_offsets = exclusive_prefix_offsets(block_counts)
    block_documents = packed_owner_ids(block_offsets)
    block_local = packed_owner_local_positions(block_offsets, block_documents)
    old_counts = geometry.document_row_offsets.diff()
    offsets = exclusive_prefix_offsets(old_counts + 1 + block_counts)
    values = geometry.values.new_zeros(
        geometry.values.shape[0] + document_count + block_documents.shape[0],
        geometry.values.shape[1],
    )
    owners = packed_owner_ids(geometry.document_row_offsets, row_count=geometry.values.shape[0])
    local = packed_owner_local_positions(geometry.document_row_offsets, owners)
    values.index_copy_(0, offsets.index_select(0, owners) + local, geometry.values)
    ordering_positions = offsets[:-1] + old_counts
    values[ordering_positions, :5] = values.new_tensor(
        (BASIS_GEOMETRY_ORDERING_RECORD, 1, coefficients_per_patch, 1, 3),
    )
    block_positions = ordering_positions.index_select(0, block_documents) + 1 + block_local
    values[block_positions, 0] = BASIS_GEOMETRY_SELECTED_INTERVAL_RECORD
    values[block_positions, 1] = (
        interval_counts.index_select(0, block_documents) - block_local * pairs_per_record
    ).clamp_max(pairs_per_record)
    interval_local = (torch.arange(begins.shape[0], device=begins.device)
                      - interval_offsets.index_select(0, interval_documents))
    interval_positions = (ordering_positions.index_select(0, interval_documents)
                          + 1 + interval_local // pairs_per_record)
    columns = 2 + 2 * (interval_local % pairs_per_record)
    starts = selected.index_select(0, begins)
    counts = ends - begins
    previous_ends = torch.cat((torch.zeros_like(starts[:1]), (starts + counts)[:-1]))
    previous_ends = torch.where(interval_local == 0, 0, previous_ends)
    values[interval_positions, columns] = starts - previous_ends
    values[interval_positions, columns + 1] = counts - 1
    values[offsets[:-1], SUMMARY_ORDERING_RECORD_COUNT_COLUMN] = 1 + block_counts
    values[offsets[:-1], SUMMARY_COEFFICIENTS_PER_PATCH_COLUMN] = coefficients_per_patch
    return geometry._replace(values=values, document_row_offsets=offsets)


def summary_rows(geometry: PackedIntegerDescriptorRows) -> torch.Tensor:
    """Return full-width summary records in document order."""

    return geometry.values.index_select(0, summary_positions(geometry))


def record_positions(
    geometry: PackedIntegerDescriptorRows,
    record_tag: int,
) -> torch.Tensor:
    """Select global packed positions carrying one grammar record tag."""

    return torch.nonzero(
        geometry.values[:, BASIS_GEOMETRY_RECORD_TAG_COLUMN].eq(record_tag)
    ).flatten()


def select_records(
    geometry: PackedIntegerDescriptorRows,
    record_tag: int,
) -> PackedIntegerDescriptorRows:
    """Return one record kind as its own ragged per-document relation."""

    positions = record_positions(geometry, record_tag)
    documents = torch.searchsorted(
        geometry.document_row_offsets[1:],
        positions,
        right=True,
    )
    document_count = geometry.document_row_offsets.shape[0] - 1
    counts = torch.bincount(documents, minlength=document_count)
    return PackedIntegerDescriptorRows(
        values=geometry.values.index_select(0, positions),
        document_row_offsets=exclusive_prefix_offsets(counts),
    )


def basis_geometry_selected_row_positions(
    geometry: PackedIntegerDescriptorRows,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover selected document/complete ordinals from decoded prefix records."""

    intervals = select_records(geometry, BASIS_GEOMETRY_SELECTED_INTERVAL_RECORD)
    record_documents = packed_owner_ids(intervals.document_row_offsets, row_count=intervals.values.shape[0])
    pair_offsets = exclusive_prefix_offsets(intervals.values[:, 1])
    pair_owners = packed_owner_ids(pair_offsets)
    pair_local = packed_owner_local_positions(pair_offsets, pair_owners)
    gaps = intervals.values[pair_owners, 2 + 2 * pair_local]
    counts = intervals.values[pair_owners, 3 + 2 * pair_local] + 1
    interval_documents = record_documents.index_select(0, pair_owners)
    cumulative_ends = exclusive_prefix_offsets(gaps + counts)
    document_pair_offsets = pair_offsets.index_select(0, intervals.document_row_offsets)
    document_bases = cumulative_ends.index_select(0, document_pair_offsets[:-1])
    starts = (cumulative_ends[1:] - counts
              - document_bases.index_select(0, interval_documents))
    offsets = exclusive_prefix_offsets(counts)
    owners = packed_owner_ids(offsets)
    ordinals = (torch.arange(owners.shape[0], device=owners.device)
                - offsets.index_select(0, owners)
                + starts.index_select(0, owners))
    return interval_documents.index_select(0, owners), ordinals


def basis_geometry_with_body_row_counts(
    geometry: PackedIntegerDescriptorRows,
    document_row_counts: torch.Tensor,
) -> PackedIntegerDescriptorRows:
    """Retain literal geometry while changing only the realized body extent."""

    values = geometry.values.clone()
    values[
        geometry.document_row_offsets[:-1],
        SUMMARY_BODY_ROW_COUNT_COLUMN,
    ] = document_row_counts
    return geometry._replace(values=values)


__all__ = [
    "basis_geometry_with_ordering",
    "basis_geometry_selected_row_positions",
    "BASIS_GEOMETRY_ORDERING_RECORD",
    "BASIS_GEOMETRY_SELECTED_INTERVAL_RECORD",
    "SUMMARY_ORDERING_RECORD_COUNT_COLUMN",
    "SUMMARY_COEFFICIENTS_PER_PATCH_COLUMN",
    "AXIS_DIGIT_COUNT_COLUMN",
    "AXIS_EXTENT_COLUMN",
    "AXIS_LOCAL_ORDINAL_COLUMN",
    "AXIS_RECORD_USED_COLUMN_COUNT",
    "AXIS_ROOT_EXTENT_COLUMN",
    "AXIS_VALUE_EXTENT",
    "AXIS_VALUE_LOCAL_ORDINAL",
    "BASIS_GEOMETRY_AXIS_RECORD",
    "BASIS_GEOMETRY_RECORD_TAG_COLUMN",
    "BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD",
    "BASIS_GEOMETRY_SOURCE_RECORD",
    "BASIS_GEOMETRY_SUMMARY_RECORD",
    "SUMMARY_ADDRESS_COLUMN_COUNT_COLUMN",
    "REFINEMENT_STAGE_EVENT_RADIX_COLUMN",
    "REFINEMENT_STAGE_EVENT_STAGE_COLUMN",
    "REFINEMENT_STAGE_EVENT_VALUE_AXIS_ORDINAL",
    "REFINEMENT_STAGE_EVENT_VALUE_AXIS_DIGIT_ORDINAL",
    "REFINEMENT_STAGE_EVENT_VALUE_RADIX",
    "REFINEMENT_STAGE_EVENT_VALUE_STAGE",
    "SOURCE_RECORD_LOCAL_TAG_COLUMN",
    "SOURCE_RECORD_PAYLOAD_BEGIN_COLUMN",
    "SUMMARY_AXIS_RECORD_COUNT_COLUMN",
    "SUMMARY_BODY_ROW_COUNT_COLUMN",
    "SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN",
    "SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN",
    "SUMMARY_REFINEMENT_STAGE_COUNT_COLUMN",
    "SUMMARY_REFINEMENT_STAGE_EVENT_COUNT_COLUMN",
    "SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN",
    "SUMMARY_SOURCE_RECORD_COUNT_COLUMN",
    "SUMMARY_TEMPORAL_AXIS_COUNT_COLUMN",
    "basis_geometry_with_body_row_counts",
    "pack_basis_geometry",
    "stacked_axis_records",
    "record_positions",
    "select_records",
    "summary_positions",
    "summary_rows",
]
