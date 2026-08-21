"""Full AdaLN-free sparse MiniMax-H3 denoiser composition."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .minimax_h3_sparse_ffn import (
    AdaLNFreeH3SparseBlock,
    H3ExpertRouting,
    H3FourierTimestepCarrier,
)
from .minimax_h3_sparse_attention import H3SparseAttentionOperands


class H3PackedExecutionLayout(NamedTuple):
    """The sole packed-row, timestep, modality, and attention authority."""

    timestep_features: torch.Tensor
    timestep_indices: torch.Tensor
    modality_ids: torch.Tensor
    condition_indices: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    text_attention: tuple[H3SparseAttentionOperands, ...]
    attention: tuple[H3SparseAttentionOperands, ...]


def construct_h3_packed_execution_layout(
    timestep_features: torch.Tensor,
    timestep_indices: torch.Tensor,
    modality_ids: torch.Tensor,
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
    text_indices: torch.Tensor,
    text_attention: tuple[H3SparseAttentionOperands, ...],
    attention: tuple[H3SparseAttentionOperands, ...],
) -> H3PackedExecutionLayout:
    """Derive all condition rows once from timestep and modality ownership."""

    condition_indices = timestep_indices.to(torch.int64) * 3 + modality_ids.to(torch.int64)
    return H3PackedExecutionLayout(
        timestep_features, timestep_indices, modality_ids, condition_indices,
        video_indices, audio_indices, text_indices, text_attention, attention,
    )


class SparseH3DenoiserOutput(NamedTuple):
    """Teacher-compatible video/audio outputs and explicit block route records."""

    sample: torch.Tensor
    audio_sample: torch.Tensor
    text_refiner_routes: tuple[H3ExpertRouting, ...]
    block_routes: tuple[H3ExpertRouting, ...]


class SparseH3DenoiserHidden(NamedTuple):
    """Packed terminal sequence and its explicit route records."""

    sequence: torch.Tensor
    text_refiner_routes: tuple[H3ExpertRouting, ...]
    block_routes: tuple[H3ExpertRouting, ...]


class SparseH3TokenRefinerOutput(NamedTuple):
    hidden: torch.Tensor
    routes: tuple[H3ExpertRouting, ...]


class SparseH3TokenRefiner(torch.nn.Module):
    """Plain text refiner expressed through the same sparse block ABI."""

    def __init__(
        self,
        blocks: tuple[AdaLNFreeH3SparseBlock, ...],
        condition_logits: tuple[torch.Tensor, ...],
        condition_amplitudes: tuple[torch.Tensor, ...],
        final_norm: torch.nn.Module,
    ) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(blocks)
        self.condition_logits = torch.nn.ParameterList(
            tuple(torch.nn.Parameter(value.float()) for value in condition_logits)
        )
        self.condition_amplitudes = torch.nn.ParameterList(
            tuple(torch.nn.Parameter(value.float()) for value in condition_amplitudes)
        )
        self.final_norm = final_norm

    def forward(
        self,
        hidden: torch.Tensor,
        attention_operands: tuple[H3SparseAttentionOperands, ...],
    ) -> SparseH3TokenRefinerOutput:
        routes = []
        for block, logits, amplitudes, operands in zip(
            self.blocks,
            self.condition_logits,
            self.condition_amplitudes,
            attention_operands,
            strict=True,
        ):
            row_logits = logits[0][None, None, :].expand(
                hidden.shape[0], hidden.shape[1], -1
            )
            row_amplitudes = amplitudes[0][None, None, :].expand_as(row_logits)
            result = block(hidden, operands, row_logits, row_amplitudes)
            hidden = result.hidden
            routes.append(result.ffn.routing)
        return SparseH3TokenRefinerOutput(self.final_norm(hidden), tuple(routes))


class AdaLNFreeSparseH3Body(torch.nn.Module):
    """Shared H3 body ending at the packed, normalized residual sequence."""

    def __init__(
        self,
        video_input: torch.nn.Module,
        audio_input: torch.nn.Module,
        text_input: torch.nn.Module,
        text_refiner: SparseH3TokenRefiner,
        timestep_carrier: H3FourierTimestepCarrier,
        blocks: tuple[AdaLNFreeH3SparseBlock, ...],
        condition_logits: tuple[torch.Tensor, ...],
        condition_amplitudes: tuple[torch.Tensor, ...],
        output_norm: torch.nn.Module,
    ) -> None:
        super().__init__()
        self.video_input = video_input
        self.audio_input = audio_input
        self.text_input = text_input
        self.text_refiner = text_refiner
        self.timestep_carrier = timestep_carrier
        self.blocks = torch.nn.ModuleList(blocks)
        self.condition_logits = torch.nn.ParameterList(
            tuple(torch.nn.Parameter(value.float()) for value in condition_logits)
        )
        self.condition_amplitudes = torch.nn.ParameterList(
            tuple(torch.nn.Parameter(value.float()) for value in condition_amplitudes)
        )
        self.output_norm = output_norm

    def forward(
        self,
        video_hidden: torch.Tensor,
        audio_hidden: torch.Tensor,
        text_hidden: torch.Tensor,
        layout: H3PackedExecutionLayout,
    ) -> SparseH3DenoiserHidden:
        video = self.video_input(video_hidden)
        audio = self.audio_input(audio_hidden)
        text_refiner = self.text_refiner(
            self.text_input(text_hidden),
            layout.text_attention,
        )
        text = text_refiner.hidden
        sequence_rows = layout.condition_indices.shape[0]
        hidden = torch.zeros(
            video.shape[0],
            sequence_rows,
            video.shape[-1],
            device=video.device,
            dtype=video.dtype,
        )
        hidden = hidden.index_copy(1, layout.video_indices, video)
        hidden = hidden.index_copy(1, layout.audio_indices, audio)
        hidden = hidden.index_copy(1, layout.text_indices, text)
        time_table = self.timestep_carrier(layout.timestep_features).to(hidden.dtype)
        hidden = hidden + time_table.index_select(0, layout.timestep_indices)[None, :, :]

        route_records = []
        for block, logits, amplitudes, operands in zip(
            self.blocks,
            self.condition_logits,
            self.condition_amplitudes,
            layout.attention,
            strict=True,
        ):
            row_logits = logits.index_select(0, layout.condition_indices)[None, :, :].expand(
                hidden.shape[0],
                -1,
                -1,
            )
            row_amplitudes = amplitudes.index_select(
                0,
                layout.condition_indices,
            )[None, :, :].expand_as(row_logits)
            block_output = block(
                hidden,
                operands,
                row_logits,
                row_amplitudes,
            )
            hidden = block_output.hidden
            route_records.append(block_output.ffn.routing)

        hidden = self.output_norm(hidden)
        return SparseH3DenoiserHidden(
            hidden,
            text_refiner.routes,
            tuple(route_records),
        )


class AdaLNFreeSparseH3Denoiser(torch.nn.Module):
    """Trainable H3 body plus its ordinary full-row output projections."""

    def __init__(
        self,
        body: AdaLNFreeSparseH3Body,
        video_output: torch.nn.Module,
        audio_output: torch.nn.Module,
    ) -> None:
        super().__init__()
        self.body = body
        self.video_output = video_output
        self.audio_output = audio_output

    def forward(
        self,
        video_hidden: torch.Tensor,
        audio_hidden: torch.Tensor,
        text_hidden: torch.Tensor,
        layout: H3PackedExecutionLayout,
    ) -> SparseH3DenoiserOutput:
        hidden = self.body(
            video_hidden,
            audio_hidden,
            text_hidden,
            layout,
        )
        return SparseH3DenoiserOutput(
            self.video_output(hidden.sequence).index_select(1, layout.video_indices),
            self.audio_output(hidden.sequence).index_select(1, layout.audio_indices),
            hidden.text_refiner_routes,
            hidden.block_routes,
        )


__all__ = [
    "AdaLNFreeSparseH3Body",
    "AdaLNFreeSparseH3Denoiser",
    "H3PackedExecutionLayout",
    "SparseH3DenoiserHidden",
    "SparseH3TokenRefiner",
    "SparseH3TokenRefinerOutput",
    "construct_h3_packed_execution_layout",
    "SparseH3DenoiserOutput",
]
