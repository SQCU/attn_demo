"""Shared Morton/layout embeddings over packed sequence spans."""

import math

import torch
import torch.nn.functional as F
from torch import nn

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
        )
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
    ) -> torch.Tensor:
        features, _ = self.forward_with_positions(
            sequence_offsets,
            layout_coordinates,
            output_size,
        )
        return features

    def forward_execution_capacity(
        self,
        sequence_offsets: torch.Tensor,
        layout_coordinates: torch.Tensor,
        output_size: int,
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
        )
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


__all__ = [
    "PackedMortonFourierEmbedding",
    "PackedSplitEmbedding",
]
