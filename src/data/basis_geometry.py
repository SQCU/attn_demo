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
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows


BASIS_GEOMETRY_SUMMARY_RECORD = 1
BASIS_GEOMETRY_AXIS_RECORD = 2
BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD = 3
BASIS_GEOMETRY_ROOT_SPAN_RECORD = 4
BASIS_GEOMETRY_TEMPORAL_KEY_DIGIT_RECORD = 5
BASIS_GEOMETRY_SOURCE_RECORD = 6

BASIS_GEOMETRY_RECORD_TAG_COLUMN = 0

SUMMARY_BODY_ROW_COUNT_COLUMN = 1
SUMMARY_COMPLETE_ROW_COUNT_COLUMN = 2
SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN = 3
SUMMARY_ROOT_SPAN_COUNT_COLUMN = 4
SUMMARY_SUPPORT_RMS_LOG2_Q16_COLUMN = 5
SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN = 6
SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN = 7
SUMMARY_AXIS_RECORD_COUNT_COLUMN = 8
SUMMARY_TEMPORAL_AXIS_COUNT_COLUMN = 9
SUMMARY_REFINEMENT_STAGE_COUNT_COLUMN = 10
SUMMARY_REFINEMENT_STAGE_EVENT_COUNT_COLUMN = 11
SUMMARY_TEMPORAL_KEY_DIGIT_COUNT_COLUMN = 12
SUMMARY_SOURCE_RECORD_COUNT_COLUMN = 13
SUMMARY_ADDRESS_COLUMN_COUNT_COLUMN = 14
SUMMARY_RECORD_USED_COLUMN_COUNT = 15

SUMMARY_VALUE_BODY_ROW_COUNT = 0
SUMMARY_VALUE_COMPLETE_ROW_COUNT = 1
SUMMARY_VALUE_RUNTIME_SCALAR_COUNT = 2
SUMMARY_VALUE_ROOT_SPAN_COUNT = 3
SUMMARY_VALUE_SUPPORT_RMS_LOG2_Q16 = 4
SUMMARY_VALUE_INTRINSIC_RVQ_TOKEN_COUNT = 5
SUMMARY_VALUE_REALIZED_RVQ_TOKEN_COUNT = 6
SUMMARY_VALUE_COUNT = 7

AXIS_LOCAL_ORDINAL_COLUMN = 1
AXIS_EXTENT_COLUMN = 2
AXIS_ROOT_EXTENT_COLUMN = 3
AXIS_ORIGIN_NUMERATOR_COLUMN = 4
AXIS_ORIGIN_DENOMINATOR_COLUMN = 5
AXIS_SPACING_NUMERATOR_COLUMN = 6
AXIS_SPACING_DENOMINATOR_COLUMN = 7
AXIS_BOUNDARY_IDENTIFIER_COLUMN = 8
AXIS_DIGIT_COUNT_COLUMN = 9
AXIS_RECORD_USED_COLUMN_COUNT = 10

AXIS_VALUE_LOCAL_ORDINAL = 0
AXIS_VALUE_EXTENT = 1
AXIS_VALUE_ROOT_EXTENT = 2
AXIS_VALUE_ORIGIN_NUMERATOR = 3
AXIS_VALUE_ORIGIN_DENOMINATOR = 4
AXIS_VALUE_SPACING_NUMERATOR = 5
AXIS_VALUE_SPACING_DENOMINATOR = 6
AXIS_VALUE_BOUNDARY_IDENTIFIER = 7
AXIS_VALUE_DIGIT_COUNT = 8
AXIS_VALUE_COUNT = 9

REFINEMENT_STAGE_EVENT_STAGE_COLUMN = 1
REFINEMENT_STAGE_EVENT_ORDINAL_COLUMN = 2
REFINEMENT_STAGE_EVENT_AXIS_ORDINAL_COLUMN = 3
REFINEMENT_STAGE_EVENT_AXIS_DIGIT_ORDINAL_COLUMN = 4
REFINEMENT_STAGE_EVENT_RADIX_COLUMN = 5
REFINEMENT_STAGE_EVENT_RECORD_USED_COLUMN_COUNT = 6

REFINEMENT_STAGE_EVENT_VALUE_STAGE = 0
REFINEMENT_STAGE_EVENT_VALUE_ORDINAL = 1
REFINEMENT_STAGE_EVENT_VALUE_AXIS_ORDINAL = 2
REFINEMENT_STAGE_EVENT_VALUE_AXIS_DIGIT_ORDINAL = 3
REFINEMENT_STAGE_EVENT_VALUE_RADIX = 4
REFINEMENT_STAGE_EVENT_VALUE_COUNT = 5

ROOT_SPAN_LOCAL_POSITION_COLUMN = 1
ROOT_SPAN_SOURCE_ORDINAL_COLUMN = 2
ROOT_SPAN_RECORD_USED_COLUMN_COUNT = 3

ROOT_SPAN_VALUE_LOCAL_POSITION = 0
ROOT_SPAN_VALUE_SOURCE_ORDINAL = 1
ROOT_SPAN_VALUE_COUNT = 2

TEMPORAL_KEY_DIGIT_ROOT_SPAN_POSITION_COLUMN = 1
TEMPORAL_KEY_DIGIT_AXIS_ORDINAL_COLUMN = 2
TEMPORAL_KEY_DIGIT_VALUE_COLUMN = 3
TEMPORAL_KEY_DIGIT_RECORD_USED_COLUMN_COUNT = 4

TEMPORAL_KEY_DIGIT_VALUE_ROOT_SPAN_POSITION = 0
TEMPORAL_KEY_DIGIT_VALUE_AXIS_ORDINAL = 1
TEMPORAL_KEY_DIGIT_VALUE_VALUE = 2
TEMPORAL_KEY_DIGIT_VALUE_COUNT = 3

SOURCE_RECORD_LOCAL_TAG_COLUMN = 1
SOURCE_RECORD_PAYLOAD_BEGIN_COLUMN = 2

BASIS_GEOMETRY_MINIMUM_DESCRIPTOR_WIDTH = SUMMARY_RECORD_USED_COLUMN_COUNT


def _exclusive_prefix_offsets(counts: torch.Tensor) -> torch.Tensor:
    return torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def _packed_document_ids(document_offsets: torch.Tensor) -> torch.Tensor:
    counts = document_offsets.diff()
    return torch.repeat_interleave(
        torch.arange(
            counts.shape[0],
            dtype=torch.int64,
            device=document_offsets.device,
        ),
        counts,
    )


def _packed_local_positions(document_offsets: torch.Tensor) -> torch.Tensor:
    documents = _packed_document_ids(document_offsets)
    return torch.arange(
        int(document_offsets[-1]),
        dtype=torch.int64,
        device=document_offsets.device,
    ) - document_offsets.index_select(0, documents)


def pack_basis_geometry(
    summary_rows: torch.Tensor,
    address_column_counts: torch.Tensor,
    temporal_axis_counts: torch.Tensor,
    refinement_stage_counts: torch.Tensor,
    axis_rows: torch.Tensor,
    axis_document_offsets: torch.Tensor,
    refinement_stage_event_rows: torch.Tensor,
    refinement_stage_event_document_offsets: torch.Tensor,
    root_span_rows: torch.Tensor,
    root_span_document_offsets: torch.Tensor,
    temporal_key_digit_rows: torch.Tensor,
    temporal_key_digit_document_offsets: torch.Tensor,
    source_rows: torch.Tensor,
    source_document_offsets: torch.Tensor,
    *,
    descriptor_width: int,
) -> PackedIntegerDescriptorRows:
    """Pack one literal geometry-record sequence for every document.

    Input row tensors contain payload columns only, in the orders declared by
    the ``*_VALUE_*`` constants.  Source rows begin with their source-owned
    local tag.  The output order within each document is summary, axes,
    refinement-stage events, root spans, temporal-key digits, then
    source-owned records.  The summary stores the literal counts needed to
    split that sequence; it carries no range table and no modality identifier.
    ``temporal_axis_counts`` partitions canonical axes as ``[0,T)`` temporal
    and ``[T,R)`` spatial.  Each root span has exactly ``T`` key-digit records;
    ``T = 0`` therefore emits the ordinary empty key rather than a static-image
    sentinel.
    """

    document_count = summary_rows.shape[0]
    axis_counts = axis_document_offsets.diff()
    event_counts = refinement_stage_event_document_offsets.diff()
    root_counts = root_span_document_offsets.diff()
    temporal_key_digit_counts = temporal_key_digit_document_offsets.diff()
    source_counts = source_document_offsets.diff()
    document_counts = (
        1
        + axis_counts
        + event_counts
        + root_counts
        + temporal_key_digit_counts
        + source_counts
    )
    document_row_offsets = _exclusive_prefix_offsets(document_counts)
    output = torch.zeros(
        int(document_row_offsets[-1]),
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
    output[summaries, SUMMARY_TEMPORAL_KEY_DIGIT_COUNT_COLUMN] = (
        temporal_key_digit_counts
    )
    output[summaries, SUMMARY_SOURCE_RECORD_COUNT_COLUMN] = source_counts
    output[summaries, SUMMARY_ADDRESS_COLUMN_COUNT_COLUMN] = (
        address_column_counts
    )

    axis_begins = torch.ones_like(axis_counts)
    axis_ends = axis_begins + axis_counts
    event_begins = axis_ends
    event_ends = event_begins + event_counts
    root_begins = event_ends
    root_ends = root_begins + root_counts
    temporal_key_digit_begins = root_ends
    temporal_key_digit_ends = (
        temporal_key_digit_begins + temporal_key_digit_counts
    )
    source_begins = temporal_key_digit_ends

    axis_documents = _packed_document_ids(axis_document_offsets)
    axis_positions = (
        document_row_offsets.index_select(0, axis_documents)
        + axis_begins.index_select(0, axis_documents)
        + _packed_local_positions(axis_document_offsets)
    )
    output[axis_positions, BASIS_GEOMETRY_RECORD_TAG_COLUMN] = (
        BASIS_GEOMETRY_AXIS_RECORD
    )
    output[
        axis_positions,
        AXIS_LOCAL_ORDINAL_COLUMN : AXIS_DIGIT_COUNT_COLUMN + 1,
    ] = axis_rows.to(torch.int64)

    event_documents = _packed_document_ids(
        refinement_stage_event_document_offsets
    )
    event_positions = (
        document_row_offsets.index_select(0, event_documents)
        + event_begins.index_select(0, event_documents)
        + _packed_local_positions(refinement_stage_event_document_offsets)
    )
    output[event_positions, BASIS_GEOMETRY_RECORD_TAG_COLUMN] = (
        BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD
    )
    output[
        event_positions,
        REFINEMENT_STAGE_EVENT_STAGE_COLUMN : REFINEMENT_STAGE_EVENT_RADIX_COLUMN
        + 1,
    ] = refinement_stage_event_rows.to(torch.int64)

    root_documents = _packed_document_ids(root_span_document_offsets)
    root_positions = (
        document_row_offsets.index_select(0, root_documents)
        + root_begins.index_select(0, root_documents)
        + _packed_local_positions(root_span_document_offsets)
    )
    output[root_positions, BASIS_GEOMETRY_RECORD_TAG_COLUMN] = (
        BASIS_GEOMETRY_ROOT_SPAN_RECORD
    )
    output[
        root_positions,
        ROOT_SPAN_LOCAL_POSITION_COLUMN : ROOT_SPAN_SOURCE_ORDINAL_COLUMN + 1,
    ] = root_span_rows.to(torch.int64)

    key_documents = _packed_document_ids(temporal_key_digit_document_offsets)
    key_positions = (
        document_row_offsets.index_select(0, key_documents)
        + temporal_key_digit_begins.index_select(0, key_documents)
        + _packed_local_positions(temporal_key_digit_document_offsets)
    )
    output[key_positions, BASIS_GEOMETRY_RECORD_TAG_COLUMN] = (
        BASIS_GEOMETRY_TEMPORAL_KEY_DIGIT_RECORD
    )
    output[
        key_positions,
        TEMPORAL_KEY_DIGIT_ROOT_SPAN_POSITION_COLUMN:
        TEMPORAL_KEY_DIGIT_VALUE_COLUMN + 1,
    ] = temporal_key_digit_rows.to(torch.int64)

    source_documents = _packed_document_ids(source_document_offsets)
    source_positions = (
        document_row_offsets.index_select(0, source_documents)
        + source_begins.index_select(0, source_documents)
        + _packed_local_positions(source_document_offsets)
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


def record_rows(
    geometry: PackedIntegerDescriptorRows,
    record_tag: int,
) -> torch.Tensor:
    """Select full-width records carrying one grammar record tag."""

    return geometry.values.index_select(0, record_positions(geometry, record_tag))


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
        document_row_offsets=_exclusive_prefix_offsets(counts),
    )


def axis_record_rows(geometry: PackedIntegerDescriptorRows) -> torch.Tensor:
    """Return axis payloads ordered by document and local axis ordinal."""

    return record_rows(geometry, BASIS_GEOMETRY_AXIS_RECORD)[
        :, AXIS_LOCAL_ORDINAL_COLUMN:AXIS_RECORD_USED_COLUMN_COUNT
    ]


def refinement_stage_event_record_rows(
    geometry: PackedIntegerDescriptorRows,
) -> torch.Tensor:
    """Return stage-event payloads in their source-authored order."""

    return record_rows(
        geometry,
        BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD,
    )[
        :,
        REFINEMENT_STAGE_EVENT_STAGE_COLUMN:
        REFINEMENT_STAGE_EVENT_RECORD_USED_COLUMN_COUNT,
    ]


def root_span_record_rows(
    geometry: PackedIntegerDescriptorRows,
) -> torch.Tensor:
    """Return root identity rows in stable source order."""

    return record_rows(geometry, BASIS_GEOMETRY_ROOT_SPAN_RECORD)[
        :, ROOT_SPAN_LOCAL_POSITION_COLUMN:ROOT_SPAN_RECORD_USED_COLUMN_COUNT
    ]


def temporal_key_digit_record_rows(
    geometry: PackedIntegerDescriptorRows,
) -> torch.Tensor:
    """Return the ragged temporal precedence keys as explicit digit rows."""

    return record_rows(
        geometry,
        BASIS_GEOMETRY_TEMPORAL_KEY_DIGIT_RECORD,
    )[
        :,
        TEMPORAL_KEY_DIGIT_ROOT_SPAN_POSITION_COLUMN:
        TEMPORAL_KEY_DIGIT_RECORD_USED_COLUMN_COUNT,
    ]


def source_record_rows(geometry: PackedIntegerDescriptorRows) -> torch.Tensor:
    """Return the full source-owned payload region, including its local tag."""

    return record_rows(geometry, BASIS_GEOMETRY_SOURCE_RECORD)[:, 1:]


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
    return PackedIntegerDescriptorRows(
        values=values,
        document_row_offsets=geometry.document_row_offsets,
    )


__all__ = [
    "AXIS_BOUNDARY_IDENTIFIER_COLUMN",
    "AXIS_DIGIT_COUNT_COLUMN",
    "AXIS_EXTENT_COLUMN",
    "AXIS_LOCAL_ORDINAL_COLUMN",
    "AXIS_ORIGIN_DENOMINATOR_COLUMN",
    "AXIS_ORIGIN_NUMERATOR_COLUMN",
    "AXIS_RECORD_USED_COLUMN_COUNT",
    "AXIS_ROOT_EXTENT_COLUMN",
    "AXIS_SPACING_DENOMINATOR_COLUMN",
    "AXIS_SPACING_NUMERATOR_COLUMN",
    "AXIS_VALUE_BOUNDARY_IDENTIFIER",
    "AXIS_VALUE_COUNT",
    "AXIS_VALUE_DIGIT_COUNT",
    "AXIS_VALUE_EXTENT",
    "AXIS_VALUE_LOCAL_ORDINAL",
    "AXIS_VALUE_ORIGIN_DENOMINATOR",
    "AXIS_VALUE_ORIGIN_NUMERATOR",
    "AXIS_VALUE_ROOT_EXTENT",
    "AXIS_VALUE_SPACING_DENOMINATOR",
    "AXIS_VALUE_SPACING_NUMERATOR",
    "BASIS_GEOMETRY_AXIS_RECORD",
    "BASIS_GEOMETRY_MINIMUM_DESCRIPTOR_WIDTH",
    "BASIS_GEOMETRY_RECORD_TAG_COLUMN",
    "BASIS_GEOMETRY_REFINEMENT_STAGE_EVENT_RECORD",
    "BASIS_GEOMETRY_ROOT_SPAN_RECORD",
    "BASIS_GEOMETRY_SOURCE_RECORD",
    "BASIS_GEOMETRY_SUMMARY_RECORD",
    "BASIS_GEOMETRY_TEMPORAL_KEY_DIGIT_RECORD",
    "SUMMARY_ADDRESS_COLUMN_COUNT_COLUMN",
    "REFINEMENT_STAGE_EVENT_AXIS_ORDINAL_COLUMN",
    "REFINEMENT_STAGE_EVENT_AXIS_DIGIT_ORDINAL_COLUMN",
    "REFINEMENT_STAGE_EVENT_ORDINAL_COLUMN",
    "REFINEMENT_STAGE_EVENT_RADIX_COLUMN",
    "REFINEMENT_STAGE_EVENT_RECORD_USED_COLUMN_COUNT",
    "REFINEMENT_STAGE_EVENT_STAGE_COLUMN",
    "REFINEMENT_STAGE_EVENT_VALUE_AXIS_ORDINAL",
    "REFINEMENT_STAGE_EVENT_VALUE_AXIS_DIGIT_ORDINAL",
    "REFINEMENT_STAGE_EVENT_VALUE_COUNT",
    "REFINEMENT_STAGE_EVENT_VALUE_ORDINAL",
    "REFINEMENT_STAGE_EVENT_VALUE_RADIX",
    "REFINEMENT_STAGE_EVENT_VALUE_STAGE",
    "ROOT_SPAN_LOCAL_POSITION_COLUMN",
    "ROOT_SPAN_RECORD_USED_COLUMN_COUNT",
    "ROOT_SPAN_SOURCE_ORDINAL_COLUMN",
    "ROOT_SPAN_VALUE_COUNT",
    "ROOT_SPAN_VALUE_LOCAL_POSITION",
    "ROOT_SPAN_VALUE_SOURCE_ORDINAL",
    "SOURCE_RECORD_LOCAL_TAG_COLUMN",
    "SOURCE_RECORD_PAYLOAD_BEGIN_COLUMN",
    "SUMMARY_AXIS_RECORD_COUNT_COLUMN",
    "SUMMARY_BODY_ROW_COUNT_COLUMN",
    "SUMMARY_COMPLETE_ROW_COUNT_COLUMN",
    "SUMMARY_INTRINSIC_RVQ_TOKEN_COUNT_COLUMN",
    "SUMMARY_SUPPORT_RMS_LOG2_Q16_COLUMN",
    "SUMMARY_REALIZED_RVQ_TOKEN_COUNT_COLUMN",
    "SUMMARY_RECORD_USED_COLUMN_COUNT",
    "SUMMARY_REFINEMENT_STAGE_COUNT_COLUMN",
    "SUMMARY_REFINEMENT_STAGE_EVENT_COUNT_COLUMN",
    "SUMMARY_RUNTIME_SCALAR_COUNT_COLUMN",
    "SUMMARY_SOURCE_RECORD_COUNT_COLUMN",
    "SUMMARY_TEMPORAL_KEY_DIGIT_COUNT_COLUMN",
    "SUMMARY_TEMPORAL_AXIS_COUNT_COLUMN",
    "SUMMARY_ROOT_SPAN_COUNT_COLUMN",
    "SUMMARY_VALUE_BODY_ROW_COUNT",
    "SUMMARY_VALUE_COMPLETE_ROW_COUNT",
    "SUMMARY_VALUE_COUNT",
    "SUMMARY_VALUE_INTRINSIC_RVQ_TOKEN_COUNT",
    "SUMMARY_VALUE_SUPPORT_RMS_LOG2_Q16",
    "SUMMARY_VALUE_REALIZED_RVQ_TOKEN_COUNT",
    "SUMMARY_VALUE_RUNTIME_SCALAR_COUNT",
    "TEMPORAL_KEY_DIGIT_AXIS_ORDINAL_COLUMN",
    "TEMPORAL_KEY_DIGIT_RECORD_USED_COLUMN_COUNT",
    "TEMPORAL_KEY_DIGIT_ROOT_SPAN_POSITION_COLUMN",
    "TEMPORAL_KEY_DIGIT_VALUE_COLUMN",
    "TEMPORAL_KEY_DIGIT_VALUE_AXIS_ORDINAL",
    "TEMPORAL_KEY_DIGIT_VALUE_COUNT",
    "TEMPORAL_KEY_DIGIT_VALUE_ROOT_SPAN_POSITION",
    "TEMPORAL_KEY_DIGIT_VALUE_VALUE",
    "SUMMARY_VALUE_ROOT_SPAN_COUNT",
    "axis_record_rows",
    "basis_geometry_with_body_row_counts",
    "pack_basis_geometry",
    "record_positions",
    "record_rows",
    "refinement_stage_event_record_rows",
    "root_span_record_rows",
    "select_records",
    "source_record_rows",
    "summary_positions",
    "summary_rows",
    "temporal_key_digit_record_rows",
]
