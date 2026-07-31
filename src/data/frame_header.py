"""Ordered categorical framing for self-describing image-token documents.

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

from .coefficients import CoefficientLayout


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


__all__ = [
    "FRAME_HEADER_DIGIT_BITS",
    "FRAME_HEADER_TOKEN_COUNT",
    "FRAME_HEADER_VOCABULARY_SIZE",
    "FRAME_HEADER_WORD_BITS",
    "FrameHeaderValues",
    "OrderedFrameHeaderCodec",
]
