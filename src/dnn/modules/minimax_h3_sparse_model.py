"""Full AdaLN-free sparse MiniMax-H3 denoiser composition."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .minimax_h3_sparse_ffn import (
    AdaLNFreeH3SparseBlock,
    H3FourierTimestepCarrier,
)


class SparseH3DenoiserOutput(NamedTuple):
    """Teacher-compatible video/audio outputs and explicit block route records."""

    sample: torch.Tensor
    audio_sample: torch.Tensor
    text_refiner_routes: tuple[object, ...]
    block_routes: tuple[object, ...]


class SparseH3TokenRefinerOutput(NamedTuple):
    hidden: torch.Tensor
    routes: tuple[object, ...]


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
        attention_operands: tuple[object, ...],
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


class AdaLNFreeSparseH3Denoiser(torch.nn.Module):
    """H3-shaped sparse student with one embedding-boundary time carrier."""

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
        video_output: torch.nn.Module,
        audio_output: torch.nn.Module,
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
        self.video_output = video_output
        self.audio_output = audio_output

    def forward(
        self,
        video_hidden: torch.Tensor,
        audio_hidden: torch.Tensor,
        text_hidden: torch.Tensor,
        timestep_features: torch.Tensor,
        timestep_indices: torch.Tensor,
        condition_indices: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        text_attention_operands: tuple[object, ...],
        attention_operands: tuple[object, ...],
    ) -> SparseH3DenoiserOutput:
        video = self.video_input(video_hidden)
        audio = self.audio_input(audio_hidden)
        text_refiner = self.text_refiner(
            self.text_input(text_hidden),
            text_attention_operands,
        )
        text = text_refiner.hidden
        sequence_rows = condition_indices.shape[0]
        hidden = torch.zeros(
            video.shape[0],
            sequence_rows,
            video.shape[-1],
            device=video.device,
            dtype=video.dtype,
        )
        hidden = hidden.index_copy(1, video_indices, video)
        hidden = hidden.index_copy(1, audio_indices, audio)
        hidden = hidden.index_copy(1, text_indices, text)
        time_table = self.timestep_carrier(timestep_features).to(hidden.dtype)
        hidden = hidden + time_table.index_select(0, timestep_indices)[None, :, :]

        route_records = []
        for block, logits, amplitudes, operands in zip(
            self.blocks,
            self.condition_logits,
            self.condition_amplitudes,
            attention_operands,
            strict=True,
        ):
            row_logits = logits.index_select(0, condition_indices)[None, :, :].expand(
                hidden.shape[0],
                -1,
                -1,
            )
            row_amplitudes = amplitudes.index_select(
                0,
                condition_indices,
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
        video_prediction = self.video_output(hidden).index_select(1, video_indices)
        audio_prediction = self.audio_output(hidden).index_select(1, audio_indices)
        return SparseH3DenoiserOutput(
            video_prediction,
            audio_prediction,
            text_refiner.routes,
            tuple(route_records),
        )


__all__ = [
    "AdaLNFreeSparseH3Denoiser",
    "SparseH3TokenRefiner",
    "SparseH3TokenRefinerOutput",
    "SparseH3DenoiserOutput",
]
