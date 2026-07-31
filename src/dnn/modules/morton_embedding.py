"""Shared Morton/layout embeddings over packed sequence spans."""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from src.data.frame_header import (
    FRAME_HEADER_TOKEN_COUNT,
    FRAME_HEADER_VOCABULARY_SIZE,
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

    def forward_with_positions(
        self,
        sequence_offsets: torch.Tensor,
        layout_coordinates: torch.Tensor,
        output_size: int,
        *,
        ordinal_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        counts = sequence_offsets[1:] - sequence_offsets[:-1]
        document_ids = torch.repeat_interleave(
            torch.arange(
                counts.shape[0],
                dtype=torch.int64,
                device=counts.device,
            ),
            counts,
            output_size=output_size,
        )
        local_ordinals = (
            torch.arange(
                document_ids.shape[0],
                dtype=torch.int64,
                device=counts.device,
            )
            - sequence_offsets[:-1][document_ids]
        ) + ordinal_offset
        document_layout_phase = F.linear(
            layout_coordinates.float(),
            self.layout_phase.weight.float(),
        )
        layout_phase = document_layout_phase.index_select(
            0,
            document_ids,
        )
        phase = (
            local_ordinals[:, None].float()
            * self.inverse_periods.float()[None, :]
            + layout_phase
        )
        angles = math.tau * phase
        features = torch.stack(
            (
                torch.sin(angles),
                torch.cos(angles),
            ),
            dim=-1,
        ).flatten(-2)
        return (
            features.to(dtype=self.layout_phase.weight.dtype),
            local_ordinals,
        )

    def forward(
        self,
        sequence_offsets: torch.Tensor,
        layout_coordinates: torch.Tensor,
        output_size: int,
        *,
        ordinal_offset: int = 0,
    ) -> torch.Tensor:
        features, _ = self.forward_with_positions(
            sequence_offsets,
            layout_coordinates,
            output_size,
            ordinal_offset=ordinal_offset,
        )
        return features

    def forward_execution_capacity(
        self,
        sequence_offsets: torch.Tensor,
        layout_coordinates: torch.Tensor,
        output_size: int,
        *,
        ordinal_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed a gapless packed prefix followed by an inactive flat suffix."""

        ordinals = torch.arange(
            output_size,
            dtype=torch.int64,
            device=sequence_offsets.device,
        )
        live = ordinals < sequence_offsets[-1]
        document_ids = torch.searchsorted(
            sequence_offsets[1:].to(torch.int64),
            ordinals,
            right=True,
        ).clamp(max=layout_coordinates.shape[0] - 1)
        local_ordinals = (
            ordinals
            - sequence_offsets[:-1].to(torch.int64).index_select(
                0,
                document_ids,
            )
        ) + ordinal_offset
        document_layout_phase = F.linear(
            layout_coordinates.float(),
            self.layout_phase.weight.float(),
        )
        layout_phase = document_layout_phase.index_select(
            0,
            document_ids,
        )
        phase = (
            local_ordinals[:, None].float()
            * self.inverse_periods.float()[None, :]
            + layout_phase
        )
        angles = math.tau * phase
        features = torch.stack(
            (
                torch.sin(angles),
                torch.cos(angles),
            ),
            dim=-1,
        ).flatten(-2)
        return (
            torch.where(
                live[:, None],
                features,
                torch.zeros_like(features),
            ).to(dtype=self.layout_phase.weight.dtype),
            local_ordinals,
            live,
        )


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

    def forward_with_positions(
        self,
        values: torch.Tensor,
        sequence_offsets: torch.Tensor,
        layout_coordinates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        addresses, positions = self.addresses.forward_with_positions(
            sequence_offsets,
            layout_coordinates,
            values.shape[0],
        )
        return (
            torch.cat(
                (
                    addresses,
                    self.content(values),
                ),
                dim=-1,
            ),
            positions,
        )

    def forward(
        self,
        values: torch.Tensor,
        sequence_offsets: torch.Tensor,
        layout_coordinates: torch.Tensor,
    ) -> torch.Tensor:
        embedded, _ = self.forward_with_positions(
            values,
            sequence_offsets,
            layout_coordinates,
        )
        return embedded

    def forward_execution_capacity(
        self,
        values: torch.Tensor,
        sequence_offsets: torch.Tensor,
        layout_coordinates: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed fixed storage while leaving its inactive suffix exactly zero."""

        addresses, positions, valid = (
            self.addresses.forward_execution_capacity(
                sequence_offsets,
                layout_coordinates,
                values.shape[0],
            )
        )
        embedded = torch.cat(
            (
                addresses,
                self.content(values),
            ),
            dim=-1,
        )
        return (
            torch.where(
                valid[:, None],
                embedded,
                torch.zeros_like(embedded),
            ),
            positions,
            valid,
        )


class PackedFramedEmbeddingOutput(NamedTuple):
    """One causal framed sequence plus its content-state gather map."""

    values: torch.Tensor
    positions: torch.Tensor
    valid: torch.Tensor
    framed_offsets: torch.Tensor
    content_state_indices: torch.Tensor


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

    def _framing(
        self,
        content_offsets: torch.Tensor,
        output_size: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        content_counts = content_offsets[1:] - content_offsets[:-1]
        framed_counts = content_counts + FRAME_HEADER_TOKEN_COUNT
        framed_offsets = torch.cat(
            (
                framed_counts.new_zeros(1),
                framed_counts.cumsum(0),
            )
        )
        framed_positions = torch.arange(
            output_size,
            dtype=torch.int64,
            device=content_offsets.device,
        )
        framed_valid = framed_positions < framed_offsets[-1]
        framed_documents = torch.searchsorted(
            framed_offsets[1:].to(torch.int64),
            framed_positions,
            right=True,
        ).clamp(max=content_counts.shape[0] - 1)
        framed_local = (
            framed_positions
            - framed_offsets[:-1].to(torch.int64).index_select(
                0,
                framed_documents,
            )
        )
        content_positions = torch.arange(
            output_size - FRAME_HEADER_TOKEN_COUNT * content_counts.shape[0],
            dtype=torch.int64,
            device=content_offsets.device,
        )
        content_valid = content_positions < content_offsets[-1]
        content_documents = torch.searchsorted(
            content_offsets[1:].to(torch.int64),
            content_positions,
            right=True,
        ).clamp(max=content_counts.shape[0] - 1)
        content_state_indices = torch.where(
            content_valid,
            content_positions
            + FRAME_HEADER_TOKEN_COUNT * (content_documents + 1),
            torch.zeros_like(content_positions),
        )
        return (
            framed_offsets,
            framed_positions,
            framed_documents,
            framed_local,
            content_state_indices,
        )

    def forward_execution_capacity(
        self,
        content_values: torch.Tensor,
        content_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        declared_content_counts: torch.Tensor,
        layout_coordinates: torch.Tensor,
    ) -> PackedFramedEmbeddingOutput:
        """Frame live ragged documents inside one construction-sized suffix."""

        output_size = (
            content_values.shape[0]
            + FRAME_HEADER_TOKEN_COUNT * header_token_ids.shape[0]
        )
        (
            framed_offsets,
            framed_positions,
            framed_documents,
            framed_local,
            content_state_indices,
        ) = self._framing(content_offsets, output_size)
        framed_valid = framed_positions < framed_offsets[-1]
        header_rows = self.header(
            header_token_ids[
                framed_documents,
                framed_local.clamp(
                    min=0,
                    max=FRAME_HEADER_TOKEN_COUNT - 1,
                ),
            ]
        )
        content_indices = (
            content_offsets[:-1]
            .to(torch.int64)
            .index_select(0, framed_documents)
            + (framed_local - FRAME_HEADER_TOKEN_COUNT).clamp(min=0)
        ).clamp(max=content_values.shape[0] - 1)
        content_rows = self.content(
            content_values.index_select(0, content_indices)
        )
        payload = torch.where(
            (framed_local < FRAME_HEADER_TOKEN_COUNT)[:, None],
            header_rows,
            content_rows,
        )
        opportunity_layout = torch.cat(
            (
                layout_coordinates,
                declared_content_counts.to(torch.float32).log2()[:, None],
            ),
            dim=-1,
        )
        addresses, positions, address_valid = (
            self.addresses.forward_execution_capacity(
                framed_offsets,
                opportunity_layout,
                output_size,
            )
        )
        values = torch.cat((addresses, payload), dim=-1)
        return PackedFramedEmbeddingOutput(
            values=torch.where(
                framed_valid[:, None],
                values,
                torch.zeros_like(values),
            ),
            positions=positions,
            valid=framed_valid & address_valid,
            framed_offsets=framed_offsets,
            content_state_indices=content_state_indices,
        )

    def forward(
        self,
        content_values: torch.Tensor,
        content_offsets: torch.Tensor,
        header_token_ids: torch.Tensor,
        declared_content_counts: torch.Tensor,
        layout_coordinates: torch.Tensor,
    ) -> PackedFramedEmbeddingOutput:
        """Frame a gapless packed content stream without an inactive suffix."""

        return self.forward_execution_capacity(
            content_values,
            content_offsets,
            header_token_ids,
            declared_content_counts,
            layout_coordinates,
        )


__all__ = [
    "PackedFramedEmbeddingOutput",
    "PackedFramedTokenEmbedding",
    "PackedMortonFourierEmbedding",
    "PackedSplitEmbedding",
]
