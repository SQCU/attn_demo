"""Shared Morton/layout embeddings over packed sequence spans."""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from src.data.frame_header import (
    FRAME_HEADER_VOCABULARY_SIZE,
)
from src.data.dnn_inputs import (
    EmbeddingRows,
    PackedAttentionExecution,
    PreparedFramedTokenInput,
)

from .mpsae_config import MortonFourierConfig


class PackedMortonFourierEmbedding(nn.Module):
    """Fourier features of local Morton rank and public document layout.

    Every sine/cosine pair receives the local ordinal at a successive
    radix-sized period.  A shared learned projection contributes public layout
    phase.  There are no position tables or parameters indexed by a document,
    resolution, aspect ratio, coefficient value, or source identity.
    """

    def __init__(
        self,
        config: MortonFourierConfig,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        pair_count = config.dimension // 2
        self.layout_phase = nn.Linear(
            config.layout_dimensions,
            pair_count,
            bias=False,
            device=device,
            dtype=dtype,
        )
        inverse_periods = torch.exp(
            -math.log(config.radix)
            * torch.arange(
                1,
                pair_count + 1,
                dtype=torch.float32,
                device=device,
            )
        )
        self.register_buffer(
            "inverse_periods",
            inverse_periods,
            persistent=False,
        )
        self.dimension = config.dimension

    def forward(self, rows: EmbeddingRows) -> torch.Tensor:
        """Embed data-prepared public ordinals and per-row layout features."""

        document_layout_phase = F.linear(
            rows.layout_features.float(),
            self.layout_phase.weight.float(),
        )
        phase = (
            rows.local_ordinals[:, None].float()
            * self.inverse_periods.float()[None, :]
            + document_layout_phase
        )
        angles = math.tau * phase
        features = torch.stack(
            (
                torch.sin(angles),
                torch.cos(angles),
            ),
            dim=-1,
        ).flatten(-2)
        return features.to(dtype=self.layout_phase.weight.dtype)


class PackedSplitEmbedding(nn.Module):
    """Concatenate shared learned content with packed sequence coordinates."""

    def __init__(
        self,
        input_dim: int,
        model_dim: int,
        addresses: PackedMortonFourierEmbedding,
        *,
        bias: bool,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.addresses = addresses
        self.content = nn.Linear(
            input_dim,
            model_dim - addresses.dimension,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        values: torch.Tensor,
        rows: EmbeddingRows,
    ) -> torch.Tensor:
        return torch.cat(
            (
                self.addresses(rows),
                self.content(values),
            ),
            dim=-1,
        )


class PackedFramedEmbeddingOutput(NamedTuple):
    """One causal framed sequence plus its content-state gather map."""

    values: torch.Tensor
    attention: PackedAttentionExecution
    content_state_indices: torch.Tensor
    content_execution: PackedAttentionExecution


class PackedFramedTokenEmbedding(nn.Module):
    """Embed exact frame headers and learned content rows in one sequence."""

    def __init__(
        self,
        content_dim: int,
        model_dim: int,
        addresses: PackedMortonFourierEmbedding,
        *,
        bias: bool,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        content_width = model_dim - addresses.dimension
        self.addresses = addresses
        self.header = nn.Embedding(
            FRAME_HEADER_VOCABULARY_SIZE,
            content_width,
            device=device,
            dtype=dtype,
        )
        self.content = nn.Linear(
            content_dim,
            content_width,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        prepared: PreparedFramedTokenInput,
    ) -> PackedFramedEmbeddingOutput:
        """Embed data-prepared ordered header and content rows."""

        header_rows = self.header(prepared.header_token_ids)
        content_rows = self.content(prepared.content_values)
        payload = torch.where(
            prepared.header_rows[:, None],
            header_rows,
            content_rows,
        )
        values = torch.cat(
            (self.addresses(prepared.embedding_rows), payload),
            dim=-1,
        )
        return PackedFramedEmbeddingOutput(
            values=torch.where(
                prepared.attention.active_lanes[:, None],
                values,
                torch.zeros_like(values),
            ),
            attention=prepared.attention,
            content_state_indices=prepared.content_state_indices,
            content_execution=prepared.content_execution,
        )


__all__ = [
    "PackedFramedEmbeddingOutput",
    "PackedFramedTokenEmbedding",
    "PackedMortonFourierEmbedding",
    "PackedSplitEmbedding",
]
