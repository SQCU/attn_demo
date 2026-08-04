"""Legacy fixed-word framing for historical image-token checkpoints.

New codecs use :mod:`src.data.field_document_metadata`. That public grammar
represents arbitrary spatial domains, channel groups, serializations, streams,
and relations as variable-length literal metadata-token prefixes. This module
remains only to load and evaluate checkpoints whose wire format was already
committed to four base-2048 digits; it is not the active framing contract for
new model definitions.

The frame header is four base-2048 digits:

    [H0, H1, H2, H3, A0, ..., A(B-1)]

where ``A`` denotes learned content tokens.  Header positions are ordered and
therefore not permutation invariant.  Their 44-bit word names the complete
content-token budget, absolute width, and absolute height before a decoder
observes the first content token.

This is serialization algebra rather than a learned image representation.  A
model may learn embeddings for the 2048 header symbols, but those embeddings
do not define or modify the wire meaning implemented here.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from .coefficients import (
    CoefficientGeometry,
    CoefficientLayout,
    coefficient_geometry,
)


FRAME_HEADER_TOKEN_COUNT = 4
FRAME_HEADER_VOCABULARY_SIZE = 2048
FRAME_HEADER_DIGIT_BITS = 11
FRAME_HEADER_WORD_BITS = (
    FRAME_HEADER_TOKEN_COUNT * FRAME_HEADER_DIGIT_BITS
)
FRAME_HEADER_DIGIT_MASK = FRAME_HEADER_VOCABULARY_SIZE - 1


class FrameHeaderValues(NamedTuple):
    """Decoded public metadata carried by one ordered header word."""

    content_token_budget: torch.Tensor
    absolute_width: torch.Tensor
    absolute_height: torch.Tensor

    @property
    def aspect_ratio(self) -> torch.Tensor:
        return self.absolute_width.to(torch.float64) / (
            self.absolute_height.to(torch.float64)
        )


class FramedTokenStream(NamedTuple):
    """Packed token documents whose first four rows are ordered headers."""

    token_ids: torch.Tensor
    document_offsets: torch.Tensor


class UnframedTokenStream(NamedTuple):
    """Separated ordered headers and packed learned content-token documents."""

    header_token_ids: torch.Tensor
    content_token_ids: torch.Tensor
    content_document_offsets: torch.Tensor


@dataclass(frozen=True, slots=True)
class OrderedFrameHeaderCodec:
    """Configured bijection between frame metadata and four header symbols.

    Width and height occupy configured mixed-radix domains.  The remaining
    high-order range names the complete content-token budget.  Configuration
    owns the admitted domain; no DNN module contains format-specific bit
    allocations.
    """

    maximum_width: int
    maximum_height: int

    @property
    def word_capacity(self) -> int:
        return 1 << FRAME_HEADER_WORD_BITS

    @property
    def maximum_content_token_budget(self) -> int:
        return (
            self.word_capacity
            // (self.maximum_width * self.maximum_height)
            - 1
        )

    def encode(
        self,
        content_token_budget: torch.Tensor,
        absolute_width: torch.Tensor,
        absolute_height: torch.Tensor,
    ) -> torch.Tensor:
        """Encode metadata tensors into ordered ``[..., 4]`` header IDs."""

        word = (
            (
                content_token_budget.to(torch.int64)
                * self.maximum_width
                + absolute_width.to(torch.int64)
                - 1
            )
            * self.maximum_height
            + absolute_height.to(torch.int64)
            - 1
        )
        shifts = torch.arange(
            FRAME_HEADER_TOKEN_COUNT - 1,
            -1,
            -1,
            dtype=torch.int64,
            device=word.device,
        ) * FRAME_HEADER_DIGIT_BITS
        return (
            word.unsqueeze(-1) >> shifts
        ) & FRAME_HEADER_DIGIT_MASK

    def decode(self, header_tokens: torch.Tensor) -> FrameHeaderValues:
        """Decode ordered ``[..., 4]`` header IDs into public metadata."""

        shifts = torch.arange(
            FRAME_HEADER_TOKEN_COUNT - 1,
            -1,
            -1,
            dtype=torch.int64,
            device=header_tokens.device,
        ) * FRAME_HEADER_DIGIT_BITS
        word = (
            header_tokens.to(torch.int64) << shifts
        ).sum(dim=-1)
        absolute_height = word.remainder(self.maximum_height) + 1
        quotient = torch.div(
            word,
            self.maximum_height,
            rounding_mode="floor",
        )
        absolute_width = quotient.remainder(self.maximum_width) + 1
        content_token_budget = torch.div(
            quotient,
            self.maximum_width,
            rounding_mode="floor",
        )
        return FrameHeaderValues(
            content_token_budget=content_token_budget,
            absolute_width=absolute_width,
            absolute_height=absolute_height,
        )

    def encode_layouts(
        self,
        content_token_budgets: torch.Tensor,
        layouts: tuple[CoefficientLayout, ...],
    ) -> torch.Tensor:
        """Encode one header for every packed coefficient document."""

        device = content_token_budgets.device
        widths = torch.tensor(
            tuple(layout.width for layout in layouts),
            dtype=torch.int64,
            device=device,
        )
        heights = torch.tensor(
            tuple(layout.height for layout in layouts),
            dtype=torch.int64,
            device=device,
        )
        return self.encode(
            content_token_budgets,
            widths,
            heights,
        )


def coefficient_geometry_from_frame_headers(
    frame_header_codec: OrderedFrameHeaderCodec,
    header_token_ids: torch.Tensor,
    *,
    channels: int,
    levels: int,
    cells_per_brick: int,
) -> CoefficientGeometry:
    """Parse public frame headers into a streamed coefficient geometry."""

    values = frame_header_codec.decode(header_token_ids)
    layouts = tuple(
        CoefficientLayout(
            height=int(values.absolute_height[index]),
            width=int(values.absolute_width[index]),
            channels=channels,
            levels=levels,
            cells_per_brick=cells_per_brick,
        )
        for index in range(header_token_ids.shape[0])
    )
    return coefficient_geometry(
        layouts,
        device=header_token_ids.device,
        document_block_counts=tuple(
            min(layout.brick_count, int(values.content_token_budget[index]))
            for index, layout in enumerate(layouts)
        ),
    )


def frame_content_tokens(
    header_token_ids: torch.Tensor,
    content_token_ids: torch.Tensor,
    content_document_offsets: torch.Tensor,
) -> FramedTokenStream:
    """Prepend four ordered header IDs to every packed content document."""

    content_counts = (
        content_document_offsets[1:] - content_document_offsets[:-1]
    )
    framed_counts = content_counts + FRAME_HEADER_TOKEN_COUNT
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
        framed_offsets[1:].to(torch.int64),
        positions,
        right=True,
    )
    local_positions = (
        positions
        - framed_offsets[:-1].to(torch.int64).index_select(
            0,
            document_ids,
        )
    )
    header_positions = local_positions.clamp(
        max=FRAME_HEADER_TOKEN_COUNT - 1
    )
    content_positions = (
        content_document_offsets[:-1]
        .to(torch.int64)
        .index_select(0, document_ids)
        + (local_positions - FRAME_HEADER_TOKEN_COUNT).clamp(min=0)
    ).clamp(max=content_token_ids.shape[0] - 1)
    return FramedTokenStream(
        token_ids=torch.where(
            local_positions < FRAME_HEADER_TOKEN_COUNT,
            header_token_ids[
                document_ids,
                header_positions,
            ],
            content_token_ids.index_select(0, content_positions),
        ),
        document_offsets=framed_offsets,
    )


def unframe_content_tokens(
    framed_token_ids: torch.Tensor,
    framed_document_offsets: torch.Tensor,
) -> UnframedTokenStream:
    """Separate four ordered header IDs from every packed token document."""

    framed_counts = (
        framed_document_offsets[1:] - framed_document_offsets[:-1]
    )
    content_counts = framed_counts - FRAME_HEADER_TOKEN_COUNT
    content_offsets = torch.cat(
        (
            content_counts.new_zeros(1),
            content_counts.cumsum(0),
        )
    )
    content_positions = torch.arange(
        content_offsets[-1],
        dtype=torch.int64,
        device=framed_token_ids.device,
    )
    document_ids = torch.searchsorted(
        content_offsets[1:].to(torch.int64),
        content_positions,
        right=True,
    )
    local_positions = (
        content_positions
        - content_offsets[:-1].to(torch.int64).index_select(
            0,
            document_ids,
        )
    )
    source_positions = (
        framed_document_offsets[:-1]
        .to(torch.int64)
        .index_select(0, document_ids)
        + FRAME_HEADER_TOKEN_COUNT
        + local_positions
    )
    header_positions = (
        framed_document_offsets[:-1].to(torch.int64)[:, None]
        + torch.arange(
            FRAME_HEADER_TOKEN_COUNT,
            dtype=torch.int64,
            device=framed_token_ids.device,
        )[None, :]
    )
    return UnframedTokenStream(
        header_token_ids=framed_token_ids[header_positions],
        content_token_ids=framed_token_ids.index_select(
            0,
            source_positions,
        ),
        content_document_offsets=content_offsets,
    )


__all__ = [
    "FRAME_HEADER_DIGIT_BITS",
    "FRAME_HEADER_TOKEN_COUNT",
    "FRAME_HEADER_VOCABULARY_SIZE",
    "FRAME_HEADER_WORD_BITS",
    "FrameHeaderValues",
    "FramedTokenStream",
    "OrderedFrameHeaderCodec",
    "UnframedTokenStream",
    "coefficient_geometry_from_frame_headers",
    "frame_content_tokens",
    "unframe_content_tokens",
]
