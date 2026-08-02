"""Public framing and literal Morton-prefix token documents."""

from dataclasses import dataclass

import torch

from .coefficients import (
    CoefficientBatch,
    CoefficientGeometry,
)
from .frame_header import (
    FramedTokenStream,
    OrderedFrameHeaderCodec,
    frame_content_tokens,
)


@dataclass(frozen=True)
class PackedTokenPrefixes:
    """Selected token prefixes paired with streamed reconstruction targets."""

    values: torch.Tensor
    token_offsets: torch.Tensor
    geometry: CoefficientGeometry
    targets: CoefficientBatch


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

    coefficient_count_values = tuple(int(value) for value in prefix_counts)
    coefficient_counts = counts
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
