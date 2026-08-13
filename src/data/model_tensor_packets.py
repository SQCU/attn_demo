"""Tensor-only public packets crossing the spectral codec boundary."""

import torch


EncoderTensorPacket = tuple[
    tuple[torch.Tensor, ...],
    torch.Tensor,
    tuple[torch.Tensor, ...],
    torch.Tensor,
    torch.Tensor,
]
"""Encoder operands in their public positional order."""

DecoderExecutionTensorPacket = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[torch.Tensor, ...],
]
"""Decoder execution operands in their public positional order."""


__all__ = ["DecoderExecutionTensorPacket", "EncoderTensorPacket"]
