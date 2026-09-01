"""One projected-attention configuration and construction boundary."""

from typing import NamedTuple

import torch
from dc_attention import ProjectedAttention


class ProjectedAttentionConfig(NamedTuple):
    """Operands shared by every projected causal-attention application."""

    num_heads: int
    context_length: int
    attention_backend: str
    attention_native_kernel_target: str | None
    rope_native_kernel_target: str | None
    rope_dims: tuple[int, ...]
    rope_kind: str
    rope_theta: float
    rotary_dims: int


def configured_projected_attention(
    config: ProjectedAttentionConfig,
    hidden_dim: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> ProjectedAttention:
    """Construct the sole attention operation from its intact operand product."""

    match config:
        case ProjectedAttentionConfig(
            num_heads,
            context_length,
            attention_backend,
            attention_native_kernel_target,
            rope_native_kernel_target,
            rope_dims,
            rope_kind,
            rope_theta,
            rotary_dims,
        ):
            return ProjectedAttention(
                head_dim=hidden_dim // num_heads,
                num_heads=num_heads,
                rope_dims=rope_dims,
                context_length=context_length,
                attention_backend=attention_backend,
                native_kernel_target=attention_native_kernel_target,
                rope_native_kernel_target=rope_native_kernel_target,
                rope_kind=rope_kind,
                rope_theta=rope_theta,
                rotary_dims=rotary_dims,
            ).to(device=device, dtype=dtype)


__all__ = ["ProjectedAttentionConfig", "configured_projected_attention"]
