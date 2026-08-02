"""Packed public token schedules for causal coefficient documents."""

from dataclasses import dataclass

import torch

from .coefficients import (
    CoefficientBatch,
    CoefficientGeometry,
    EncoderCoefficientExecution,
    EncoderCoefficientStream,
    coefficient_geometry,
)
from .frame_header import (
    FramedTokenStream,
    OrderedFrameHeaderCodec,
    frame_content_tokens,
)


@dataclass(frozen=True)
class PackedTokenSchedule:
    """Token spans and their causally available coefficient-prefix states."""

    token_offsets: torch.Tensor
    encoder_readout_indices: torch.Tensor


@dataclass(frozen=True)
class PackedTokenPrefixes:
    """Selected token prefixes paired with streamed reconstruction targets."""

    values: torch.Tensor
    token_offsets: torch.Tensor
    geometry: CoefficientGeometry
    targets: CoefficientBatch


@dataclass(frozen=True)
class PackedCoefficientPrefixTargets:
    """One coefficient target document for every causal token state."""

    targets: CoefficientBatch
    source_coefficient_indices: torch.Tensor
    available_content_counts: torch.Tensor


def pack_coefficient_prefix_targets(
    coefficients: CoefficientBatch,
    prefixes_per_document: int,
) -> PackedCoefficientPrefixTargets:
    """Repeat only reconstruction truth, never decoder token documents."""

    device = coefficients.bricks.device
    source_document_count = coefficients.document_count
    repeated_source_documents = torch.arange(
        source_document_count,
        dtype=torch.int64,
        device=device,
    ).repeat_interleave(prefixes_per_document)
    coefficient_counts = coefficients.document_offsets.diff().index_select(
        0,
        repeated_source_documents,
    )
    target_offsets = torch.cat(
        (
            coefficient_counts.new_zeros(1),
            coefficient_counts.cumsum(0),
        )
    )
    target_positions = torch.arange(
        target_offsets[-1],
        dtype=torch.int64,
        device=device,
    )
    target_documents = torch.searchsorted(
        target_offsets[1:].to(torch.int64),
        target_positions,
        right=True,
    )
    local_coefficients = (
        target_positions
        - target_offsets[:-1]
        .to(torch.int64)
        .index_select(0, target_documents)
    )
    source_coefficient_indices = (
        coefficients.document_offsets[:-1]
        .to(torch.int64)
        .index_select(
            0,
            repeated_source_documents.index_select(
                0,
                target_documents,
            ),
        )
        + local_coefficients
    )
    repeated_layouts = tuple(
        layout
        for layout in coefficients.layouts
        for _ in range(prefixes_per_document)
    )
    repeated_block_counts = tuple(
        count
        for count in coefficients.geometry.document_block_counts
        for _ in range(prefixes_per_document)
    )
    targets = CoefficientBatch(
        bricks=coefficients.bricks.index_select(
            0,
            source_coefficient_indices,
        ),
        geometry=coefficient_geometry(
            repeated_layouts,
            device=device,
            document_block_counts=repeated_block_counts,
        ),
        source_parameters=tuple(
            parameter
            for parameter in coefficients.source_parameters
            for _ in range(prefixes_per_document)
        ),
    )
    return PackedCoefficientPrefixTargets(
        targets=targets,
        source_coefficient_indices=source_coefficient_indices,
        available_content_counts=torch.arange(
            1,
            prefixes_per_document + 1,
            dtype=coefficients.document_offsets.dtype,
            device=device,
        ).repeat(source_document_count),
    )


def coefficient_frame_header_tokens(
    frame_header_codec: OrderedFrameHeaderCodec,
    content_counts: torch.Tensor,
    geometry: CoefficientGeometry,
) -> torch.Tensor:
    """Encode authoritative public headers for coefficient documents."""

    return frame_header_codec.encode_layouts(
        content_counts,
        geometry.layouts,
    )


def frame_coefficient_content_tokens(
    frame_header_codec: OrderedFrameHeaderCodec,
    content_token_ids: torch.Tensor,
    content_token_offsets: torch.Tensor,
    geometry: CoefficientGeometry,
) -> FramedTokenStream:
    """Frame packed content IDs using their coefficient-document geometry."""

    return frame_content_tokens(
        coefficient_frame_header_tokens(
            frame_header_codec,
            content_token_offsets.diff(),
            geometry,
        ),
        content_token_ids,
        content_token_offsets,
    )


def prefix_token_schedule(
    coefficients: EncoderCoefficientStream,
    token_counts: tuple[int, ...],
) -> PackedTokenSchedule:
    """Place a caller-selected number of opportunities across every prefix.

    The caller owns rate selection.  This function owns only the value-blind
    monotone map from each document's token ordinal to a coefficient-prefix
    ordinal.  Documents remain concatenated and unrelated lengths never create
    a padded axis.
    """

    counts = torch.tensor(
        token_counts,
        device=coefficients.document_offsets.device,
        dtype=torch.int32,
    )
    token_offsets = torch.cat(
        (
            counts.new_zeros(1),
            counts.cumsum(dim=0, dtype=torch.int32),
        )
    )
    document_ids = torch.repeat_interleave(
        torch.arange(
            coefficients.document_count,
            dtype=torch.int64,
            device=counts.device,
        ),
        counts,
        output_size=sum(token_counts),
    )
    local_tokens = (
        torch.arange(
            document_ids.shape[0],
            dtype=torch.int64,
            device=counts.device,
        )
        - token_offsets[:-1][document_ids]
    )
    coefficient_counts = (
        coefficients.document_offsets[1:]
        - coefficients.document_offsets[:-1]
    )
    local_coefficients = (
        (local_tokens + 1) * coefficient_counts[document_ids] - 1
    ) // counts[document_ids]
    encoder_readout_indices = (
        coefficients.document_offsets[:-1][document_ids]
        + local_coefficients
    )
    return PackedTokenSchedule(
        token_offsets=token_offsets,
        encoder_readout_indices=encoder_readout_indices,
    )


def prefix_token_capacity_schedule(
    coefficients: EncoderCoefficientStream | EncoderCoefficientExecution,
    token_counts: torch.Tensor,
    execution_capacity: int,
) -> PackedTokenSchedule:
    """Place gapless token documents in one fixed masked execution buffer."""

    document_count = coefficients.document_offsets.shape[0] - 1
    token_offsets = torch.cat(
        (
            token_counts.new_zeros(1),
            token_counts.cumsum(0),
        )
    ).to(torch.int32)
    physical_slots = torch.arange(
        execution_capacity,
        dtype=torch.int64,
        device=token_counts.device,
    )
    document_ids = torch.searchsorted(
        token_offsets[1:].to(torch.int64),
        physical_slots,
        right=True,
    ).clamp(max=document_count - 1)
    local_slots = (
        physical_slots
        - token_offsets[:-1].to(torch.int64).index_select(
            0,
            document_ids,
        )
    )
    document_counts = token_counts.index_select(0, document_ids)
    scheduled_slots = torch.minimum(
        local_slots,
        document_counts.to(torch.int64) - 1,
    )
    coefficient_counts = (
        coefficients.document_offsets[1:]
        - coefficients.document_offsets[:-1]
    )
    local_coefficients = (
        (scheduled_slots + 1) * coefficient_counts[document_ids] - 1
    ) // document_counts
    encoder_readout_indices = (
        coefficients.document_offsets[:-1][document_ids]
        + local_coefficients
    )
    return PackedTokenSchedule(
        token_offsets=token_offsets,
        encoder_readout_indices=encoder_readout_indices,
    )


def pack_token_prefixes(
    values: torch.Tensor,
    token_offsets: torch.Tensor,
    coefficients: CoefficientBatch,
    source_documents: tuple[int, ...],
    prefix_counts: tuple[int, ...],
) -> PackedTokenPrefixes:
    """Pack arbitrary per-document token prefixes for one decoder invocation."""

    device = token_offsets.device
    source_ids = torch.tensor(
        source_documents,
        dtype=torch.int64,
        device=device,
    )
    counts = torch.tensor(
        prefix_counts,
        dtype=torch.int32,
        device=device,
    )
    packed_token_offsets = torch.cat(
        (
            counts.new_zeros(1),
            counts.cumsum(dim=0, dtype=torch.int32),
        )
    )
    reconstruction_ids = torch.repeat_interleave(
        torch.arange(
            len(source_documents),
            dtype=torch.int64,
            device=device,
        ),
        counts,
        output_size=sum(prefix_counts),
    )
    local_token_indices = (
        torch.arange(
            reconstruction_ids.shape[0],
            dtype=torch.int64,
            device=device,
        )
        - packed_token_offsets[:-1][reconstruction_ids]
    )
    token_indices = (
        token_offsets[:-1][source_ids[reconstruction_ids]]
        + local_token_indices
    )

    coefficient_count_values = tuple(
        coefficients.geometry.document_block_counts[index]
        for index in source_documents
    )
    coefficient_counts = torch.tensor(
        coefficient_count_values,
        dtype=torch.int32,
        device=device,
    )
    packed_coefficient_offsets = torch.cat(
        (
            coefficient_counts.new_zeros(1),
            coefficient_counts.cumsum(dim=0, dtype=torch.int32),
        )
    )
    target_document_ids = torch.repeat_interleave(
        torch.arange(
            len(source_documents),
            dtype=torch.int64,
            device=device,
        ),
        coefficient_counts,
        output_size=sum(coefficient_count_values),
    )
    local_coefficient_indices = (
        torch.arange(
            target_document_ids.shape[0],
            dtype=torch.int64,
            device=device,
        )
        - packed_coefficient_offsets[:-1][target_document_ids]
    )
    coefficient_indices = (
        coefficients.document_offsets[:-1][
            source_ids[target_document_ids]
        ]
        + local_coefficient_indices
    )
    layouts = tuple(
        coefficients.layouts[index]
        for index in source_documents
    )
    geometry = CoefficientGeometry(
        document_offsets=packed_coefficient_offsets,
        document_block_counts=coefficient_count_values,
        layouts=layouts,
        layout_coordinates=coefficients.layout_coordinates[source_ids],
    )
    targets = CoefficientBatch(
        bricks=coefficients.bricks[coefficient_indices],
        geometry=geometry,
        source_parameters=tuple(
            coefficients.source_parameters[index]
            for index in source_documents
        ),
    )
    return PackedTokenPrefixes(
        values=values[token_indices],
        token_offsets=packed_token_offsets,
        geometry=geometry,
        targets=targets,
    )
