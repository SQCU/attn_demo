"""Canonical in-channel metadata for heterogeneous field documents.

Metadata is part of the public token document.  It is never an architectural
side input to an encoder or decoder.  The data module first describes a
sample as a :class:`FieldDocumentDescriptor`, lowers that descriptor to ragged
integer rows, and hands those rows to a shared metadata tokenizer.  Tokens
returned by that tokenizer are then framed as a literal variable-length
prefix::

    META_BEGIN, metadata RVQ tokens ..., META_END, content tokens ...

The descriptor models a graph of spatial domains, channel groups,
serializations, streams, and relations.  Consequently width, height, channel
count, basis, and rate are not independent categorical switches.  A stream
names one serialization of one channel group over one spatial domain, while
relations can state that an SDF, material field, auxiliary field, or another
group supplies semantics for another group.

All schema and semantic identifiers are public integer namespaces owned by
configuration or the source adapter.  This module deliberately does not
enumerate image formats, bases, channel semantics, coordinate systems, or
relation meanings.  Adding a PBR field, an SDF-linked material field, or a
future source-specific channel therefore changes data configuration and its
source adapter rather than DNN source.

The descriptor graph is independent of the historical ``CoefficientBatch``
type, whose single two-dimensional ``bricks`` tensor implies one brick width.
``PackedFieldCoefficientRows`` instead supplies document-to-field,
field-to-row, and row-to-scalar offsets, so a normal field, an RGB albedo
field, a scalar SDF, and auxiliary material fields can coexist without padded
channel axes or shape grouping.

The packed metadata representation is ragged on both axes. ``values`` concatenates the
integer coordinates of every row, ``row_offsets`` delimits those rows, and
``document_row_offsets`` delimits each document's rows.  No same-shape batch,
maximum metadata width, fixed header length, or padded descriptor tensor is
created.

Semantic metadata and execution metadata are disjoint. Domains, channel
semantics, basis parameters, hierarchy, patchification, ordering, declared
stream extent, and field relations are serialized. Packed offsets, ordinary
token ordinals, derived scale indices, validity masks, and attention state are
execution data and never become token features. Source sampling parameters are
neither: they remain provenance and never enter a decoder.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import torch
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
    PackedIntegerMetadataTokens,
)


class FieldMetadataRowTag(IntEnum):
    """Stable structural tags in the canonical descriptor-row grammar."""

    DOCUMENT = 1
    SPATIAL_DOMAIN = 2
    CHANNEL_GROUP = 3
    SERIALIZATION = 4
    STREAM = 5
    RELATION = 6


@dataclass(frozen=True, slots=True)
class FieldMetadataRow:
    """One self-delimiting integer row before metadata tokenization."""

    tag: int
    values: tuple[int, ...]

    @property
    def coordinates(self) -> tuple[int, ...]:
        return (int(self.tag), *self.values)


@dataclass(frozen=True, slots=True)
class SpatialDomainDescriptor:
    """One sampled domain with arbitrary dimensionality and exact extents."""

    identifier: int
    coordinate_system_identifier: int
    extents: tuple[int, ...]
    parameters: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ChannelGroupDescriptor:
    """A semantically related group of channels sampled on one domain."""

    identifier: int
    domain_identifier: int
    semantic_identifier: int
    channel_count: int
    scalar_format_identifier: int
    parameters: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class FieldSerializationDescriptor:
    """Basis, ordering, hierarchy, and block geometry for a channel group."""

    identifier: int
    channel_group_identifier: int
    basis_identifier: int
    ordering_identifier: int
    hierarchy_depth: int
    block_shape: tuple[int, ...]
    patch_cell_counts: tuple[int, ...]
    parameters: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class FieldStreamDescriptor:
    """One rate/extent declaration coupled to a particular serialization."""

    identifier: int
    serialization_identifier: int
    extent_semantic_identifier: int
    extent: tuple[int, ...]
    parameters: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class FieldRelationDescriptor:
    """A directed semantic relation between two channel groups."""

    source_channel_group_identifier: int
    target_channel_group_identifier: int
    semantic_identifier: int
    parameters: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class FieldDocumentDescriptor:
    """Source-independent public description of one field document."""

    format_identifier: int
    schema_version: int
    domains: tuple[SpatialDomainDescriptor, ...]
    channel_groups: tuple[ChannelGroupDescriptor, ...]
    serializations: tuple[FieldSerializationDescriptor, ...]
    streams: tuple[FieldStreamDescriptor, ...]
    relations: tuple[FieldRelationDescriptor, ...] = ()
    parameters: tuple[int, ...] = ()
    extension_rows: tuple[FieldMetadataRow, ...] = ()


class PackedFieldMetadataRows(NamedTuple):
    """Ragged canonical integer rows for unrelated field documents."""

    values: torch.Tensor
    row_offsets: torch.Tensor
    document_row_offsets: torch.Tensor

    @property
    def document_count(self) -> int:
        return self.document_row_offsets.shape[0] - 1


class PackedFieldCoefficientRows(NamedTuple):
    """Doubly ragged coefficient fields without a shared channel width.

    ``values`` concatenates scalar coefficient coordinates. ``row_offsets``
    delimit coefficient blocks, ``field_row_offsets`` delimit one serialized
    field's blocks, and ``document_field_offsets`` delimit the unrelated
    fields belonging to a document. ``field_stream_identifiers`` connects each
    field span to a literal :class:`FieldStreamDescriptor` in metadata.
    """

    values: torch.Tensor
    row_offsets: torch.Tensor
    field_row_offsets: torch.Tensor
    document_field_offsets: torch.Tensor
    field_stream_identifiers: torch.Tensor


class PackedMetadataRowTokens(NamedTuple):
    """Variable-count literal RVQ tokens for canonical metadata rows."""

    token_ids: torch.Tensor
    row_token_offsets: torch.Tensor


class PackedMetadataTokenPrefix(NamedTuple):
    """Literal META_BEGIN/.../META_END prefixes for packed documents."""

    token_ids: torch.Tensor
    document_offsets: torch.Tensor
    descriptor_token_counts: torch.Tensor
    rows: PackedFieldMetadataRows


class PackedFieldTokenStream(NamedTuple):
    """Metadata-prefixed content documents in one public token stream."""

    token_ids: torch.Tensor
    document_offsets: torch.Tensor
    metadata_token_counts: torch.Tensor


def _counted(values: tuple[int, ...]) -> tuple[int, ...]:
    return (len(values), *values)


def canonical_field_metadata_rows(
    descriptor: FieldDocumentDescriptor,
) -> tuple[FieldMetadataRow, ...]:
    """Lower one descriptor graph to a deterministic sequence of rows."""

    rows = [
        FieldMetadataRow(
            FieldMetadataRowTag.DOCUMENT,
            (
                descriptor.format_identifier,
                descriptor.schema_version,
                *_counted(descriptor.parameters),
            ),
        )
    ]
    rows.extend(
        FieldMetadataRow(
            FieldMetadataRowTag.SPATIAL_DOMAIN,
            (
                domain.identifier,
                domain.coordinate_system_identifier,
                *_counted(domain.extents),
                *_counted(domain.parameters),
            ),
        )
        for domain in sorted(
            descriptor.domains,
            key=lambda item: item.identifier,
        )
    )
    rows.extend(
        FieldMetadataRow(
            FieldMetadataRowTag.CHANNEL_GROUP,
            (
                group.identifier,
                group.domain_identifier,
                group.semantic_identifier,
                group.channel_count,
                group.scalar_format_identifier,
                *_counted(group.parameters),
            ),
        )
        for group in sorted(
            descriptor.channel_groups,
            key=lambda item: item.identifier,
        )
    )
    rows.extend(
        FieldMetadataRow(
            FieldMetadataRowTag.SERIALIZATION,
            (
                serialization.identifier,
                serialization.channel_group_identifier,
                serialization.basis_identifier,
                serialization.ordering_identifier,
                serialization.hierarchy_depth,
                *_counted(serialization.block_shape),
                *_counted(serialization.patch_cell_counts),
                *_counted(serialization.parameters),
            ),
        )
        for serialization in sorted(
            descriptor.serializations,
            key=lambda item: item.identifier,
        )
    )
    rows.extend(
        FieldMetadataRow(
            FieldMetadataRowTag.STREAM,
            (
                stream.identifier,
                stream.serialization_identifier,
                stream.extent_semantic_identifier,
                *_counted(stream.extent),
                *_counted(stream.parameters),
            ),
        )
        for stream in sorted(
            descriptor.streams,
            key=lambda item: item.identifier,
        )
    )
    rows.extend(
        FieldMetadataRow(
            FieldMetadataRowTag.RELATION,
            (
                relation.source_channel_group_identifier,
                relation.target_channel_group_identifier,
                relation.semantic_identifier,
                *_counted(relation.parameters),
            ),
        )
        for relation in sorted(
            descriptor.relations,
            key=lambda item: (
                item.source_channel_group_identifier,
                item.target_channel_group_identifier,
                item.semantic_identifier,
                item.parameters,
            ),
        )
    )
    rows.extend(
        sorted(
            descriptor.extension_rows,
            key=lambda item: (int(item.tag), item.values),
        )
    )
    return tuple(rows)


def pack_field_metadata_rows(
    descriptors: tuple[FieldDocumentDescriptor, ...],
    *,
    device: torch.device | str,
) -> PackedFieldMetadataRows:
    """Pack canonical rows without padding documents or row coordinates."""

    rows_by_document = tuple(
        canonical_field_metadata_rows(descriptor)
        for descriptor in descriptors
    )
    rows = tuple(row for document in rows_by_document for row in document)
    row_lengths = tuple(len(row.coordinates) for row in rows)
    row_offsets = [0]
    for length in row_lengths:
        row_offsets.append(row_offsets[-1] + length)
    document_row_offsets = [0]
    for document_rows in rows_by_document:
        document_row_offsets.append(
            document_row_offsets[-1] + len(document_rows)
        )
    return PackedFieldMetadataRows(
        values=torch.tensor(
            tuple(value for row in rows for value in row.coordinates),
            dtype=torch.int64,
            device=device,
        ),
        row_offsets=torch.tensor(
            row_offsets,
            dtype=torch.int64,
            device=device,
        ),
        document_row_offsets=torch.tensor(
            document_row_offsets,
            dtype=torch.int64,
            device=device,
        ),
    )


def fixed_width_metadata_rvq_rows(
    rows: PackedFieldMetadataRows,
    *,
    descriptor_width: int,
) -> PackedIntegerDescriptorRows:
    """Self-delimit logical descriptor rows as fixed-width joint RVQ rows.

    Four structural coordinates precede every payload chunk: logical row tag,
    chunk ordinal, chunk count, and valid payload-coordinate count. The
    remaining configured coordinates contain the corresponding consecutive
    payload span. A long graph row therefore uses more RVQ rows; neither its
    document nor any other document is padded to that length.
    """

    payload_width = descriptor_width - 4
    logical_lengths = rows.row_offsets.diff() - 1
    chunk_counts = torch.div(
        logical_lengths + payload_width - 1,
        payload_width,
        rounding_mode="floor",
    ).clamp_min(1)
    physical_row_offsets = torch.cat(
        (
            chunk_counts.new_zeros(1),
            chunk_counts.cumsum(0),
        )
    )
    physical_count = int(physical_row_offsets[-1])
    physical_positions = torch.arange(
        physical_count,
        dtype=torch.int64,
        device=rows.values.device,
    )
    logical_ids = torch.searchsorted(
        physical_row_offsets[1:],
        physical_positions,
        right=True,
    )
    chunk_ordinals = (
        physical_positions - physical_row_offsets.index_select(0, logical_ids)
    )
    chunk_payload_starts = chunk_ordinals * payload_width
    valid_counts = (
        logical_lengths.index_select(0, logical_ids) - chunk_payload_starts
    ).clamp(min=0, max=payload_width)
    payload_ordinals = torch.arange(
        payload_width,
        dtype=torch.int64,
        device=rows.values.device,
    )
    payload_indices = (
        rows.row_offsets[:-1].index_select(0, logical_ids)[:, None]
        + 1
        + chunk_payload_starts[:, None]
        + payload_ordinals[None, :]
    ).clamp(max=rows.values.shape[0] - 1)
    payload = torch.where(
        payload_ordinals[None, :] < valid_counts[:, None],
        rows.values.index_select(0, payload_indices.reshape(-1)).reshape(
            physical_count,
            payload_width,
        ),
        torch.zeros(
            (physical_count, payload_width),
            dtype=torch.int64,
            device=rows.values.device,
        ),
    )
    logical_tags = rows.values.index_select(0, rows.row_offsets[:-1])
    values = torch.cat(
        (
            logical_tags.index_select(0, logical_ids)[:, None],
            chunk_ordinals[:, None],
            chunk_counts.index_select(0, logical_ids)[:, None],
            valid_counts[:, None],
            payload,
        ),
        dim=-1,
    )
    return PackedIntegerDescriptorRows(
        values=values,
        document_row_offsets=physical_row_offsets.index_select(
            0,
            rows.document_row_offsets,
        ),
    )


def ragged_field_metadata_rows(
    rows: PackedIntegerDescriptorRows,
) -> PackedFieldMetadataRows:
    """Invert self-delimiting fixed-width RVQ rows exactly."""

    values = rows.values.to(torch.int64)
    chunk_ordinals = values[:, 1]
    valid_counts = values[:, 3]
    logical_starts = chunk_ordinals.eq(0)
    logical_ids = logical_starts.to(torch.int64).cumsum(0) - 1
    logical_count = int(logical_starts.sum())
    payload_width = values.shape[1] - 4
    payload_ordinals = torch.arange(
        payload_width,
        dtype=torch.int64,
        device=values.device,
    )
    active_payload = payload_ordinals[None, :] < valid_counts[:, None]
    payload = values[:, 4:][active_payload]
    payload_logical_ids = torch.repeat_interleave(
        logical_ids,
        valid_counts,
    )
    logical_lengths = torch.zeros(
        logical_count,
        dtype=torch.int64,
        device=values.device,
    ).index_add(0, payload_logical_ids, torch.ones_like(payload))
    row_lengths = logical_lengths + 1
    row_offsets = torch.cat(
        (
            row_lengths.new_zeros(1),
            row_lengths.cumsum(0),
        )
    )
    packed_values = torch.empty(
        int(row_offsets[-1]),
        dtype=torch.int64,
        device=values.device,
    )
    packed_values[row_offsets[:-1]] = values[logical_starts, 0]
    payload_destinations = (
        torch.arange(payload.shape[0], device=values.device)
        + payload_logical_ids
        + 1
    )
    packed_values[payload_destinations] = payload
    logical_start_positions = torch.nonzero(
        logical_starts,
        as_tuple=False,
    ).flatten()
    document_row_offsets = torch.searchsorted(
        logical_start_positions,
        rows.document_row_offsets,
    )
    return PackedFieldMetadataRows(
        values=packed_values,
        row_offsets=row_offsets,
        document_row_offsets=document_row_offsets,
    )


def metadata_token_prefix_from_rvq(
    rows: PackedFieldMetadataRows,
    tokens: PackedIntegerMetadataTokens,
) -> PackedMetadataTokenPrefix:
    """Adopt DFT's already-framed exact RVQ output as the public prefix."""

    return PackedMetadataTokenPrefix(
        token_ids=tokens.token_ids,
        document_offsets=tokens.document_token_offsets,
        descriptor_token_counts=tokens.document_token_offsets.diff() - 2,
        rows=rows,
    )


def _take_counted(
    values: tuple[int, ...],
    position: int,
) -> tuple[tuple[int, ...], int]:
    count = values[position]
    start = position + 1
    stop = start + count
    return values[start:stop], stop


def field_document_descriptor_from_rows(
    rows: tuple[FieldMetadataRow, ...],
) -> FieldDocumentDescriptor:
    """Recover the exact public descriptor represented by canonical rows."""

    domains = []
    channel_groups = []
    serializations = []
    streams = []
    relations = []
    extension_rows = []
    format_identifier = 0
    schema_version = 0
    document_parameters: tuple[int, ...] = ()
    for row in rows:
        values = row.values
        if row.tag == FieldMetadataRowTag.DOCUMENT:
            format_identifier = values[0]
            schema_version = values[1]
            document_parameters, _ = _take_counted(values, 2)
        elif row.tag == FieldMetadataRowTag.SPATIAL_DOMAIN:
            extents, position = _take_counted(values, 2)
            parameters, _ = _take_counted(values, position)
            domains.append(
                SpatialDomainDescriptor(
                    identifier=values[0],
                    coordinate_system_identifier=values[1],
                    extents=extents,
                    parameters=parameters,
                )
            )
        elif row.tag == FieldMetadataRowTag.CHANNEL_GROUP:
            parameters, _ = _take_counted(values, 5)
            channel_groups.append(
                ChannelGroupDescriptor(
                    identifier=values[0],
                    domain_identifier=values[1],
                    semantic_identifier=values[2],
                    channel_count=values[3],
                    scalar_format_identifier=values[4],
                    parameters=parameters,
                )
            )
        elif row.tag == FieldMetadataRowTag.SERIALIZATION:
            block_shape, position = _take_counted(values, 5)
            patch_cell_counts, position = _take_counted(values, position)
            parameters, _ = _take_counted(values, position)
            serializations.append(
                FieldSerializationDescriptor(
                    identifier=values[0],
                    channel_group_identifier=values[1],
                    basis_identifier=values[2],
                    ordering_identifier=values[3],
                    hierarchy_depth=values[4],
                    block_shape=block_shape,
                    patch_cell_counts=patch_cell_counts,
                    parameters=parameters,
                )
            )
        elif row.tag == FieldMetadataRowTag.STREAM:
            extent, position = _take_counted(values, 3)
            parameters, _ = _take_counted(values, position)
            streams.append(
                FieldStreamDescriptor(
                    identifier=values[0],
                    serialization_identifier=values[1],
                    extent_semantic_identifier=values[2],
                    extent=extent,
                    parameters=parameters,
                )
            )
        elif row.tag == FieldMetadataRowTag.RELATION:
            parameters, _ = _take_counted(values, 3)
            relations.append(
                FieldRelationDescriptor(
                    source_channel_group_identifier=values[0],
                    target_channel_group_identifier=values[1],
                    semantic_identifier=values[2],
                    parameters=parameters,
                )
            )
        else:
            extension_rows.append(row)
    return FieldDocumentDescriptor(
        format_identifier=format_identifier,
        schema_version=schema_version,
        domains=tuple(domains),
        channel_groups=tuple(channel_groups),
        serializations=tuple(serializations),
        streams=tuple(streams),
        relations=tuple(relations),
        parameters=document_parameters,
        extension_rows=tuple(extension_rows),
    )


def unpack_field_metadata_rows(
    packed: PackedFieldMetadataRows,
) -> tuple[FieldDocumentDescriptor, ...]:
    """Decode packed ragged integer rows back into descriptor graphs."""

    values = packed.values.to(device="cpu").tolist()
    row_offsets = packed.row_offsets.to(device="cpu").tolist()
    document_row_offsets = packed.document_row_offsets.to(
        device="cpu"
    ).tolist()
    rows = tuple(
        FieldMetadataRow(
            tag=values[row_offsets[index]],
            values=tuple(
                values[
                    row_offsets[index] + 1 : row_offsets[index + 1]
                ]
            ),
        )
        for index in range(len(row_offsets) - 1)
    )
    return tuple(
        field_document_descriptor_from_rows(
            rows[document_row_offsets[index] : document_row_offsets[index + 1]]
        )
        for index in range(len(document_row_offsets) - 1)
    )


def frame_metadata_row_tokens(
    rows: PackedFieldMetadataRows,
    row_tokens: PackedMetadataRowTokens,
    *,
    begin_token_id: int,
    end_token_id: int,
) -> PackedMetadataTokenPrefix:
    """Wrap variable-count row tokens in literal per-document delimiters."""

    document_token_starts = row_tokens.row_token_offsets.index_select(
        0,
        rows.document_row_offsets,
    )
    descriptor_counts = document_token_starts.diff()
    prefix_counts = descriptor_counts + 2
    prefix_offsets = torch.cat(
        (
            prefix_counts.new_zeros(1),
            prefix_counts.cumsum(0),
        )
    )
    positions = torch.arange(
        prefix_offsets[-1],
        dtype=torch.int64,
        device=row_tokens.token_ids.device,
    )
    document_ids = torch.searchsorted(
        prefix_offsets[1:],
        positions,
        right=True,
    )
    local_positions = positions - prefix_offsets[:-1].index_select(
        0,
        document_ids,
    )
    descriptor_positions = (
        document_token_starts[:-1].index_select(0, document_ids)
        + (local_positions - 1).clamp(min=0)
    ).clamp(max=row_tokens.token_ids.shape[0] - 1)
    begin = torch.full_like(positions, begin_token_id)
    end = torch.full_like(positions, end_token_id)
    framed = torch.where(
        local_positions.eq(0),
        begin,
        torch.where(
            local_positions.eq(prefix_counts.index_select(0, document_ids) - 1),
            end,
            row_tokens.token_ids.index_select(0, descriptor_positions),
        ),
    )
    return PackedMetadataTokenPrefix(
        token_ids=framed,
        document_offsets=prefix_offsets,
        descriptor_token_counts=descriptor_counts,
        rows=rows,
    )


def frame_field_content_tokens(
    metadata: PackedMetadataTokenPrefix,
    content_token_ids: torch.Tensor,
    content_document_offsets: torch.Tensor,
) -> PackedFieldTokenStream:
    """Concatenate each literal metadata prefix with its content token span."""

    metadata_counts = metadata.document_offsets.diff()
    content_counts = content_document_offsets.diff()
    framed_counts = metadata_counts + content_counts
    framed_offsets = torch.cat(
        (
            framed_counts.new_zeros(1),
            framed_counts.cumsum(0),
        )
    )
    positions = torch.arange(
        framed_offsets[-1],
        dtype=torch.int64,
        device=content_token_ids.device,
    )
    document_ids = torch.searchsorted(
        framed_offsets[1:],
        positions,
        right=True,
    )
    local_positions = positions - framed_offsets[:-1].index_select(
        0,
        document_ids,
    )
    per_row_metadata_counts = metadata_counts.index_select(0, document_ids)
    metadata_positions = (
        metadata.document_offsets[:-1].index_select(0, document_ids)
        + local_positions.clamp(max=per_row_metadata_counts - 1)
    )
    content_positions = (
        content_document_offsets[:-1].index_select(0, document_ids)
        + (local_positions - per_row_metadata_counts).clamp(min=0)
    ).clamp(max=content_token_ids.shape[0] - 1)
    return PackedFieldTokenStream(
        token_ids=torch.where(
            local_positions < per_row_metadata_counts,
            metadata.token_ids.index_select(0, metadata_positions),
            content_token_ids.index_select(0, content_positions),
        ),
        document_offsets=framed_offsets,
        metadata_token_counts=metadata_counts,
    )


__all__ = [
    "ChannelGroupDescriptor",
    "FieldDocumentDescriptor",
    "FieldMetadataRow",
    "FieldMetadataRowTag",
    "FieldRelationDescriptor",
    "FieldSerializationDescriptor",
    "FieldStreamDescriptor",
    "PackedFieldMetadataRows",
    "PackedFieldCoefficientRows",
    "PackedFieldTokenStream",
    "PackedMetadataRowTokens",
    "PackedMetadataTokenPrefix",
    "SpatialDomainDescriptor",
    "canonical_field_metadata_rows",
    "frame_field_content_tokens",
    "frame_metadata_row_tokens",
    "field_document_descriptor_from_rows",
    "fixed_width_metadata_rvq_rows",
    "metadata_token_prefix_from_rvq",
    "pack_field_metadata_rows",
    "ragged_field_metadata_rows",
    "unpack_field_metadata_rows",
]
