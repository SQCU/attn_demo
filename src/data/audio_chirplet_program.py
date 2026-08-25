"""Literal metadata program lowering for audio chirplet documents."""

import torch
from de_fault_transformer.integer_metadata_rvq import PackedIntegerDescriptorRows

from .audio_chirplet_types import (
    AUDIO_CHIRPLET_BLOCK_PROGRAM_TAG,
    AUDIO_CHIRPLET_DOCUMENT_HEADER_TAG,
    AUDIO_CHIRPLET_ROUTE_PROGRAM_TAG,
    DecodedAudioChirpletProgram,
    PackedAudioChirpletDocuments,
)
from .basis_rows import PackedBasisProgramRows, PackedBasisRows
from .model_tensor_packets import (
    BasisDecoderTensorPacket,
    BasisEncoderTensorPacket,
)
from .source_sampling import exclusive_prefix_offsets


def _route_rows(
    documents: PackedAudioChirpletDocuments,
    descriptor_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = documents.rows
    device = rows.values.device
    block_offsets = documents.program_rows.document_row_offsets
    route_frequency_capacity = descriptor_width - 4
    row_blocks = block_offsets[rows.document_ids] + rows.addresses[:, 0]
    block_row_counts = torch.bincount(
        row_blocks,
        minlength=documents.program_rows.values.shape[0],
    )
    block_route_counts = torch.div(
        block_row_counts + route_frequency_capacity - 1,
        route_frequency_capacity,
        rounding_mode="floor",
    )
    route_blocks = torch.repeat_interleave(
        torch.arange(
            block_row_counts.shape[0],
            dtype=torch.int64,
            device=device,
        ),
        block_route_counts,
    )
    route_offsets = exclusive_prefix_offsets(block_route_counts)
    route_ordinals = (
        torch.arange(route_blocks.shape[0], device=device)
        - route_offsets[route_blocks]
    )
    block_value_offsets = exclusive_prefix_offsets(block_row_counts)
    route_lanes = torch.arange(
        route_frequency_capacity,
        device=device,
    )[None, :]
    block_local_positions = (
        route_ordinals[:, None] * route_frequency_capacity + route_lanes
    )
    route_live = block_local_positions < block_row_counts[route_blocks, None]
    source_positions = (
        block_value_offsets[route_blocks, None] + block_local_positions
    ).clamp_max(rows.values.shape[0] - 1)
    route_frequencies = torch.where(
        route_live,
        rows.addresses[:, 1]
        .index_select(0, source_positions.reshape(-1))
        .view_as(source_positions),
        torch.zeros_like(source_positions),
    )
    document_ids = torch.bucketize(
        route_blocks,
        block_offsets[1:],
        right=True,
    )
    route = torch.cat(
        (
            torch.full(
                (route_blocks.shape[0], 1),
                AUDIO_CHIRPLET_ROUTE_PROGRAM_TAG,
                dtype=torch.int64,
                device=device,
            ),
            (route_blocks - block_offsets[document_ids])[:, None],
            route_ordinals[:, None],
            route_live.sum(1, dtype=torch.int64)[:, None],
            route_frequencies,
        ),
        dim=1,
    )
    return route, document_ids


def _metadata_rows(
    documents: PackedAudioChirpletDocuments,
    descriptor_width: int,
) -> PackedBasisProgramRows:
    device = documents.rows.values.device
    document_count = documents.sample_counts.shape[0]
    document_ids = torch.arange(
        document_count,
        dtype=torch.int64,
        device=device,
    )
    block = documents.program_rows.values
    block_offsets = documents.program_rows.document_row_offsets
    block_counts = block_offsets.diff()
    block_document_ids = torch.repeat_interleave(document_ids, block_counts)
    route, route_document_ids = _route_rows(documents, descriptor_width)
    route_counts = torch.bincount(
        route_document_ids,
        minlength=document_count,
    )
    header = torch.stack(
        (
            torch.full_like(document_ids, AUDIO_CHIRPLET_DOCUMENT_HEADER_TAG),
            documents.sample_counts,
            torch.full_like(document_ids, documents.sample_rate),
            documents.channel_counts,
            torch.full_like(document_ids, documents.block_size),
            torch.full_like(document_ids, documents.frequency_count),
            documents.duration_indices,
            documents.rows.document_offsets.diff(),
            block_counts,
            route_counts,
        ),
        dim=1,
    )
    values = torch.cat(
        (
            torch.nn.functional.pad(header, (0, descriptor_width - header.shape[1])),
            torch.nn.functional.pad(block, (0, descriptor_width - block.shape[1])),
            route,
        )
    )
    owners = torch.cat(
        (document_ids, block_document_ids, route_document_ids)
    )
    kinds = torch.cat(
        (
            torch.zeros_like(document_ids),
            torch.ones_like(block_document_ids),
            torch.full_like(route_document_ids, 2),
        )
    )
    order = torch.argsort(kinds, stable=True)
    order = order[torch.argsort(owners[order], stable=True)]
    counts = (
        1
        + block_counts
        + route_counts
    )
    return PackedBasisProgramRows(
        values=values[order],
        document_row_offsets=exclusive_prefix_offsets(counts),
    )


def prepare_audio_chirplet_model_packets(
    documents: PackedAudioChirpletDocuments,
    *,
    metadata_descriptor_width: int,
) -> tuple[BasisEncoderTensorPacket, BasisDecoderTensorPacket]:
    """Compile a literal program prefix followed by ordered H-rank rows."""

    metadata = _metadata_rows(documents, metadata_descriptor_width)
    rows = documents.rows
    return (
        BasisEncoderTensorPacket(
            values=rows.values,
            addresses=rows.addresses,
            valid_counts=rows.valid_counts,
            content_document_offsets=rows.document_offsets,
            metadata_rvq_values=metadata.values,
            metadata_rvq_document_row_offsets=metadata.document_row_offsets,
        ),
        BasisDecoderTensorPacket(
            addresses=rows.addresses,
            valid_counts=rows.valid_counts,
            content_document_offsets=rows.document_offsets,
        ),
    )


def _decoded_program(
    metadata: PackedIntegerDescriptorRows,
) -> DecodedAudioChirpletProgram:
    values = metadata.values.to(torch.int64)
    document_count = metadata.document_row_offsets.shape[0] - 1
    document_ids = torch.arange(
        document_count,
        dtype=torch.int64,
        device=values.device,
    )
    headers = values.index_select(
        0,
        metadata.document_row_offsets[:-1],
    )
    block_counts = headers[:, 8]
    route_counts = headers[:, 9]
    block_documents = torch.repeat_interleave(document_ids, block_counts)
    block_ordinals = (
        torch.arange(
            block_counts.sum(),
            dtype=torch.int64,
            device=values.device,
        )
        - exclusive_prefix_offsets(block_counts)[block_documents]
    )
    block_positions = (
        metadata.document_row_offsets[block_documents]
        + 1
        + block_ordinals
    )
    route_documents = torch.repeat_interleave(document_ids, route_counts)
    route_ordinals = (
        torch.arange(
            route_counts.sum(),
            dtype=torch.int64,
            device=values.device,
        )
        - exclusive_prefix_offsets(route_counts)[route_documents]
    )
    route_positions = (
        metadata.document_row_offsets[route_documents]
        + 1
        + block_counts[route_documents]
        + route_ordinals
    )
    block_values = values.index_select(0, block_positions)[:, :4]
    block_offsets = exclusive_prefix_offsets(block_counts)
    route_values = values.index_select(0, route_positions)
    lanes = torch.arange(
        values.shape[1] - 4,
        dtype=torch.int64,
        device=values.device,
    )
    live = lanes[None, :] < route_values[:, 3, None]
    document_ids = route_documents[:, None].expand_as(live)[live]
    decoder = BasisDecoderTensorPacket(
        addresses=torch.stack(
            (
                route_values[:, 1, None].expand_as(live)[live],
                route_values[:, 4:][live],
            ),
            dim=1,
        ),
        valid_counts=headers[:, 3].index_select(0, document_ids) * 2,
        content_document_offsets=exclusive_prefix_offsets(
            torch.bincount(document_ids, minlength=document_count)
        ),
    )
    return DecodedAudioChirpletProgram(
        headers=headers,
        block_values=block_values,
        block_offsets=block_offsets,
        decoder=decoder,
    )


def audio_chirplet_decoder_packet_from_metadata(
    metadata: PackedIntegerDescriptorRows,
) -> BasisDecoderTensorPacket:
    return _decoded_program(metadata).decoder


def audio_chirplet_documents_from_decoded_metadata(
    template: PackedAudioChirpletDocuments,
    metadata: PackedIntegerDescriptorRows,
    values: torch.Tensor,
) -> PackedAudioChirpletDocuments:
    """Bind coefficient values only to the recovered literal program."""

    decoded = _decoded_program(metadata)
    packet = decoded.decoder
    document_ids = torch.repeat_interleave(
        torch.arange(
            decoded.headers.shape[0],
            dtype=torch.int64,
            device=decoded.headers.device,
        ),
        packet.content_document_offsets.diff(),
    )
    return template._replace(
        rows=PackedBasisRows(
            values=values,
            addresses=packet.addresses,
            valid_counts=packet.valid_counts,
            document_ids=document_ids,
            document_offsets=packet.content_document_offsets,
        ),
        program_rows=PackedBasisProgramRows(
            values=decoded.block_values,
            document_row_offsets=decoded.block_offsets,
        ),
        sample_counts=decoded.headers[:, 1],
        channel_counts=decoded.headers[:, 3],
        duration_indices=decoded.headers[:, 6],
    )


__all__ = [
    "audio_chirplet_decoder_packet_from_metadata",
    "audio_chirplet_documents_from_decoded_metadata",
    "prepare_audio_chirplet_model_packets",
]
