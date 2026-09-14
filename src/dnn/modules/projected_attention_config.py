"""One projected-attention configuration and construction boundary."""

from typing import NamedTuple

import torch
from dc_attention import ProjectedAttention


class ProjectedAttentionConfig(NamedTuple):
    """Operands shared by every projected causal-attention application."""

    num_heads: int
    context_length: int
    attention_backend: str
    flex_kernel_backend: str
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

    operands = config._asdict()
    operands["native_kernel_target"] = operands.pop(
        "attention_native_kernel_target"
    )
    kernel_backend = operands.pop("flex_kernel_backend")
    return ProjectedAttention(
        flex_kernel_options={"BACKEND": kernel_backend},
        head_dim=hidden_dim // config.num_heads,
        **operands,
    ).to(device=device, dtype=dtype)


__all__ = ["ProjectedAttentionConfig", "configured_projected_attention"]
