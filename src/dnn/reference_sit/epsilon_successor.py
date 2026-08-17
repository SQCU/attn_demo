"""The checkpoint's three identical epsilon-conditioned causal heads."""

from typing import NamedTuple

import torch
from torch import nn
from dc_attention import DCAttentionConfig, DCAttentionLayer

from .causal_mask import packed_causal_block_mask


class ReferenceCausalHeadConfig(NamedTuple):
    hidden_dim: int
    conditioning_dim: int
    output_dim: int
    num_heads: int
    normalization_eps: float
    projection_bias: bool
    context_length: int
    attention_backend: str
    rope_dims: tuple[int, ...]
    rope_kind: str
    rope_theta: float
    rotary_dims: int


class ReferenceEpsilonSuccessorConfig(NamedTuple):
    teacher: ReferenceCausalHeadConfig
    student: ReferenceCausalHeadConfig | None
    decoder: ReferenceCausalHeadConfig
    probe_only: bool


class ReferenceEpsilonSuccessorPredictions(NamedTuple):
    teacher_logits: torch.Tensor
    student_logits: torch.Tensor | None
    decoder_logits: torch.Tensor


class ReferenceCausalAuxiliaryHead(nn.Module):
    """Causally contextualize residual rows before conditional projection."""

    def __init__(
        self,
        config: ReferenceCausalHeadConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.input_norm = nn.LayerNorm(
            config.hidden_dim,
            eps=config.normalization_eps,
            **factory,
        )
        self.qkv = nn.Linear(
            config.hidden_dim,
            3 * config.hidden_dim,
            bias=config.projection_bias,
            **factory,
        )
        self.attention = DCAttentionLayer(
            DCAttentionConfig(
                head_dim=config.hidden_dim // config.num_heads,
                num_heads=config.num_heads,
                rope_dims=list(config.rope_dims),
                mask_types=[],
                local_window=config.context_length,
                hidden_dim=None,
                output_projection=False,
                ctx_len=config.context_length,
                attention_backend=config.attention_backend,
                rope_kind=config.rope_kind,
                rope_theta=config.rope_theta,
                rotary_dims=config.rotary_dims,
            )
        ).to(device=device, dtype=dtype)
        self.attention_output = nn.Linear(
            config.hidden_dim,
            config.hidden_dim,
            bias=config.projection_bias,
            **factory,
        )
        self.output_norm = nn.LayerNorm(
            config.hidden_dim,
            eps=config.normalization_eps,
            **factory,
        )
        self.state_projection = nn.Linear(
            config.hidden_dim,
            config.output_dim,
            bias=config.projection_bias,
            **factory,
        )
        self.condition_projection = nn.Linear(
            config.conditioning_dim,
            config.output_dim,
            bias=False,
            **factory,
        )
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_dim // config.num_heads

    def forward(
        self,
        states: torch.Tensor,
        document_offsets: torch.Tensor,
        positions: torch.Tensor,
        query_indices: torch.Tensor,
        conditions: torch.Tensor,
    ) -> torch.Tensor:
        physical_rows = torch.arange(
            states.shape[0],
            device=states.device,
            dtype=document_offsets.dtype,
        )
        document_ids = torch.bucketize(
            physical_rows,
            document_offsets[1:].to(states.device),
            right=True,
        )
        qkv = self.qkv(self.input_norm(states)).reshape(
            states.shape[0],
            3,
            self.num_heads,
            self.head_dim,
        )
        query, key, value = tuple(
            component.permute(1, 0, 2).unsqueeze(0)
            for component in qkv.unbind(1)
        )
        attended = self.attention(
            q=query,
            k=key,
            v=value,
            block_mask=packed_causal_block_mask(document_ids),
            positions=[positions],
        )
        attended = (
            attended.squeeze(0)
            .permute(1, 0, 2)
            .reshape(states.shape[0], -1)
        )
        contextual = self.output_norm(
            states + self.attention_output(attended)
        ).index_select(0, query_indices)
        return (
            self.state_projection(contextual)[:, None, :]
            + self.condition_projection(conditions.to(contextual.dtype))
        )


class ReferenceEpsilonSuccessorPredictor(nn.Module):
    def __init__(
        self,
        config: ReferenceEpsilonSuccessorConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.teacher = ReferenceCausalAuxiliaryHead(
            config.teacher,
            device=device,
            dtype=dtype,
        )
        self.student = (
            None
            if config.student is None
            else ReferenceCausalAuxiliaryHead(
                config.student,
                device=device,
                dtype=dtype,
            )
        )
        self.decoder = ReferenceCausalAuxiliaryHead(
            config.decoder,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        teacher_states: torch.Tensor,
        student_states: torch.Tensor,
        encoder_document_offsets: torch.Tensor,
        encoder_positions: torch.Tensor,
        encoder_query_indices: torch.Tensor,
        decoder_states: torch.Tensor,
        decoder_document_offsets: torch.Tensor,
        decoder_positions: torch.Tensor,
        decoder_query_indices: torch.Tensor,
        conditions: torch.Tensor,
    ) -> ReferenceEpsilonSuccessorPredictions:
        teacher_logits = self.teacher(
            teacher_states,
            encoder_document_offsets,
            encoder_positions,
            encoder_query_indices,
            conditions,
        )
        student_logits = (
            None
            if self.student is None
            else self.student(
                student_states,
                encoder_document_offsets,
                encoder_positions,
                encoder_query_indices,
                conditions,
            )
        )
        decoder_logits = self.decoder(
            decoder_states,
            decoder_document_offsets,
            decoder_positions,
            decoder_query_indices,
            conditions,
        )
        return ReferenceEpsilonSuccessorPredictions(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            decoder_logits=decoder_logits,
        )


__all__ = [
    "ReferenceCausalHeadConfig",
    "ReferenceEpsilonSuccessorConfig",
    "ReferenceEpsilonSuccessorPredictions",
    "ReferenceEpsilonSuccessorPredictor",
]
