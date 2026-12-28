"""Residual VQ over ordinary blocks of a causal graph-field sequence."""

from __future__ import annotations

from typing import NamedTuple

import torch

from torch import nn

from src.data.header import (
    PackedBasisGraphField,
    basis_graph_field_document_relation,
    exclusive_prefix_offsets,
    live_scalar_mask,
)
class PackedTokenDocuments(NamedTuple):
    token_ids: torch.Tensor
    document_offsets: torch.Tensor


class GraphFieldRVQConfig(NamedTuple):
    field_width: int
    block_width: int
    stage_count: int
    codebook_size: int

    @property
    def vocabulary_size(self) -> int:
        return self.stage_count * self.codebook_size


class GraphFieldRVQEncoding(NamedTuple):
    """Codes plus one unreduced fit numerator per source field row."""

    code: PackedTokenDocuments
    reconstructed_values: torch.Tensor
    row_fit_numerators: torch.Tensor


class _GraphFieldBlocks(NamedTuple):
    values: torch.Tensor
    document_offsets: torch.Tensor
    row_block_ids: torch.Tensor
    row_block_ordinals: torch.Tensor
    valid_counts: torch.Tensor


def _graph_field_blocks(
    field: PackedBasisGraphField,
    block_width: int,
) -> _GraphFieldBlocks:
    """Split the already ordered field rows into document-local float blocks."""

    row_document_ids, row_document_offsets = basis_graph_field_document_relation(
        field
    )
    document_lengths = row_document_offsets.diff()
    document_block_counts = torch.div(
        document_lengths + block_width - 1,
        block_width,
        rounding_mode="floor",
    )
    document_block_offsets = exclusive_prefix_offsets(document_block_counts)
    row_ordinals = torch.arange(
        field.values.shape[0],
        dtype=torch.int64,
        device=field.values.device,
    ) - row_document_offsets.index_select(0, row_document_ids)
    block_ids = document_block_offsets.index_select(
        0,
        row_document_ids,
    ) + torch.div(row_ordinals, block_width, rounding_mode="floor")
    block_ordinals = torch.remainder(row_ordinals, block_width)
    block_count = int(document_block_offsets[-1].to("cpu"))
    blocks = field.values.new_zeros(
        block_count,
        block_width,
        field.values.shape[1],
    )
    blocks.flatten(0, 1).index_copy_(
        0,
        block_ids * block_width + block_ordinals,
        field.values,
    )
    block_valid_counts = torch.zeros(
        block_count,
        dtype=torch.int64,
        device=field.values.device,
    ).scatter_reduce(
        0,
        block_ids,
        block_ordinals + 1,
        reduce="amax",
        include_self=True,
    )
    return _GraphFieldBlocks(
        values=blocks,
        document_offsets=document_block_offsets,
        row_block_ids=block_ids,
        row_block_ordinals=block_ordinals,
        valid_counts=block_valid_counts,
    )


class GraphFieldResidualVQ(nn.Module):
    """Quantize causal graph-field rows without embedding graph coordinates."""

    def __init__(
        self,
        config: GraphFieldRVQConfig,
        *,
        device: torch.device | str,
    ) -> None:
        super().__init__()
        self.codebook = nn.Parameter(
            torch.randn(
                config.stage_count,
                config.codebook_size,
                config.block_width,
                config.field_width,
                device=device,
                dtype=torch.float32,
            )
            * (config.block_width * config.field_width) ** -0.5
        )
        self.base_field = nn.Parameter(
            torch.zeros(
                config.field_width,
                device=device,
                dtype=torch.float32,
            )
        )
        self.config = config

    @property
    def vocabulary_size(self) -> int:
        return self.config.vocabulary_size

    def forward(
        self,
        field: PackedBasisGraphField,
    ) -> GraphFieldRVQEncoding:
        source = field.values.to(torch.float32)
        blocks = _graph_field_blocks(field, self.config.block_width)
        match blocks.values.shape[0]:
            case 0:
                return GraphFieldRVQEncoding(
                    code=PackedTokenDocuments(
                        token_ids=field.document_offsets.new_empty(0),
                        document_offsets=blocks.document_offsets,
                    ),
                    reconstructed_values=source.new_empty(source.shape),
                    row_fit_numerators=source.new_empty(0),
                )
            case _:
                pass
        live = live_scalar_mask(blocks.values, blocks.valid_counts)
        live = live[..., None].expand_as(blocks.values).to(torch.float32)
        reconstructed = self.base_field.expand_as(blocks.values)
        selected_by_stage: list[torch.Tensor] = []
        for stage in range(self.config.stage_count):
            residual = (blocks.values - reconstructed).detach()
            flattened_residual = (residual * live).flatten(1)
            flattened_codebook = self.codebook[stage].flatten(1)
            errors = (
                flattened_residual.square().sum(1, keepdim=True)
                + live.flatten(1)
                @ flattened_codebook.square().transpose(0, 1)
                - 2.0
                * flattened_residual
                @ flattened_codebook.transpose(0, 1)
            ) / (
                blocks.valid_counts.clamp_min(1).to(torch.float32)[:, None]
                * self.config.field_width
            )
            selected = torch.argmin(errors, dim=1)
            selected_by_stage.append(selected)
            reconstructed = reconstructed + self.codebook[stage].index_select(
                0,
                selected,
            )
        selected = torch.stack(selected_by_stage, dim=1)
        stage_offsets = self.config.codebook_size * torch.arange(
            self.config.stage_count,
            dtype=torch.int64,
            device=source.device,
        )
        token_ids = (selected + stage_offsets[None, :]).reshape(-1)
        token_offsets = blocks.document_offsets * self.config.stage_count
        reconstructed_values = reconstructed[
            blocks.row_block_ids,
            blocks.row_block_ordinals,
        ]
        row_fit_numerators = (
            (reconstructed_values - source.detach()).square()
            + 0.25 * (reconstructed_values.detach() - source).square()
        ).sum(1)
        return GraphFieldRVQEncoding(
            code=PackedTokenDocuments(token_ids, token_offsets),
            reconstructed_values=reconstructed_values,
            row_fit_numerators=row_fit_numerators,
        )


__all__ = [
    "GraphFieldRVQConfig",
    "GraphFieldRVQEncoding",
    "GraphFieldResidualVQ",
    "PackedTokenDocuments",
]
