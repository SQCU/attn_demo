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
    token_valid: torch.Tensor


@dataclass(frozen=True)
class PackedTokenPrefixes:
    """Selected token prefixes paired with streamed reconstruction targets."""

    values: torch.Tensor
    token_offsets: torch.Tensor
    decoder_sparse_pair_count: int
    geometry: CoefficientGeometry
    targets: CoefficientBatch


@dataclass(frozen=True)
class PackedTokenPrefixCapacity:
    """Construction-sized replicas of several prefixes of each token stream."""

    values: torch.Tensor
    token_offsets: torch.Tensor
    token_valid: torch.Tensor
    header_token_ids: torch.Tensor
    declared_content_counts: torch.Tensor
    targets: CoefficientBatch
    source_coefficient_indices: torch.Tensor


def pack_token_fraction_prefixes_capacity(
    values: torch.Tensor,
    token_offsets: torch.Tensor,
    frame_header_codec: OrderedFrameHeaderCodec,
    coefficients: CoefficientBatch,
    prefix_numerators: tuple[int, ...],
    prefix_denominator: int,
) -> PackedTokenPrefixCapacity:
    """Construct nested, self-describing framed reconstruction tasks.

    Every rate is a distinct public document. Its header declares the actual
    prefix length consumed by the decoder, so training and literal bitstream
    evaluation apply the same conditioning.
    """

    rates = len(prefix_numerators)
    numerators = torch.tensor(
        prefix_numerators,
        dtype=token_offsets.dtype,
        device=token_offsets.device,
    )
    source_counts = token_offsets.diff()
    prefix_counts = torch.div(
        source_counts[:, None] * numerators[None, :]
        + prefix_denominator
        - 1,
        prefix_denominator,
        rounding_mode="floor",
    ).clamp(min=1)
    flat_prefix_counts = prefix_counts.flatten()
    prefix_offsets = torch.cat(
        (
            flat_prefix_counts.new_zeros(1),
            flat_prefix_counts.cumsum(0),
        )
    )
    output_capacity = values.shape[0] * rates
    output_positions = torch.arange(
        output_capacity,
        dtype=torch.int64,
        device=values.device,
    )
    output_valid = output_positions < prefix_offsets[-1]
    reconstruction_ids = torch.searchsorted(
        prefix_offsets[1:].to(torch.int64),
        output_positions,
        right=True,
    ).clamp(max=flat_prefix_counts.shape[0] - 1)
    source_documents = torch.div(
        reconstruction_ids,
        rates,
        rounding_mode="floor",
    )
    local_positions = (
        output_positions
        - prefix_offsets[:-1].to(torch.int64).index_select(
            0,
            reconstruction_ids,
        )
    )
    source_positions = (
        token_offsets[:-1]
        .to(torch.int64)
        .index_select(0, source_documents)
        + local_positions
    ).clamp(max=values.shape[0] - 1)
    gathered_values = values.index_select(0, source_positions)
    packed_values = torch.where(
        output_valid[:, None],
        gathered_values,
        torch.zeros_like(gathered_values),
    )

    repeated_source_documents = torch.arange(
        coefficients.document_count,
        dtype=torch.int64,
        device=values.device,
    ).repeat_interleave(rates)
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
        device=values.device,
    )
    target_documents = torch.searchsorted(
        target_offsets[1:].to(torch.int64),
        target_positions,
        right=True,
    )
    local_coefficients = (
        target_positions
        - target_offsets[:-1].to(torch.int64).index_select(
            0,
            target_documents,
        )
    )
    coefficient_sources = (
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
        for _ in prefix_numerators
    )
    targets = CoefficientBatch(
        bricks=coefficients.bricks.index_select(
            0,
            coefficient_sources,
        ),
        geometry=coefficient_geometry(
            repeated_layouts,
            device=values.device,
            document_block_counts=tuple(
                count
                for count in coefficients.geometry.document_block_counts
                for _ in prefix_numerators
            ),
        ),
        source_parameters=tuple(
            parameter
            for parameter in coefficients.source_parameters
            for _ in prefix_numerators
        ),
    )
    return PackedTokenPrefixCapacity(
        values=packed_values,
        token_offsets=prefix_offsets,
        token_valid=output_valid,
        header_token_ids=coefficient_frame_header_tokens(
            frame_header_codec,
            flat_prefix_counts,
            targets.geometry,
        ),
        declared_content_counts=flat_prefix_counts,
        targets=targets,
        source_coefficient_indices=coefficient_sources,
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
        token_valid=torch.ones(
            document_ids.shape[0],
            dtype=torch.bool,
            device=document_ids.device,
        ),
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
    token_valid = physical_slots < token_offsets[-1]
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
        token_valid=token_valid,
    )


def token_coefficient_pair_count(
    geometry: CoefficientGeometry,
    token_counts: tuple[int, ...],
) -> int:
    """Return the packed token-to-coefficient routing relation size."""

    return sum(
        token_counts[index] * geometry.document_block_counts[index]
        for index in range(len(token_counts))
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
        decoder_sparse_pair_count=sum(
            prefix_counts[index] * coefficient_count_values[index]
            for index in range(len(prefix_counts))
        ),
        geometry=geometry,
        targets=targets,
    )
