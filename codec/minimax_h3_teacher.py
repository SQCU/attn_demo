"""Diffusers MiniMax-H3 extraction and exact teacher FFN algebra.

Only this construction boundary knows the Diffusers module layout.  The
compiler consumes plain tensor products after extraction and therefore does
not depend on Diffusers at import or execution time.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class H3TeacherFFN(NamedTuple):
    """One block's dense SwiGLU and pre-FFN RMSNorm parameters."""

    gate_weight: torch.Tensor
    up_weight: torch.Tensor
    down_weight: torch.Tensor
    norm_weight: torch.Tensor
    norm_eps: float


class H3AdaLNFamily(NamedTuple):
    """Six modulation fields on a finite timestep-by-modality base."""

    shift_attention: torch.Tensor
    scale_attention: torch.Tensor
    gate_attention: torch.Tensor
    shift_ffn: torch.Tensor
    scale_ffn: torch.Tensor
    gate_ffn: torch.Tensor


class H3TeacherBlock(NamedTuple):
    """Compiler-facing view of one official Diffusers H3 block."""

    ffn: H3TeacherFFN
    adaln_weight: torch.Tensor
    adaln_bias: torch.Tensor
    attention: torch.nn.Module


def extract_diffusers_h3_block(block) -> H3TeacherBlock:
    """Extract the official ``MiniMaxH3TransformerBlock`` tensor layout.

    Diffusers SwiGLU stores ``[up, gate]`` in ``ff.net[0].proj`` and the
    output projection in ``ff.net[2]``.  H3 uses bias-free FFN projections.
    """

    ffn = extract_diffusers_h3_ffn(block)
    return H3TeacherBlock(
        ffn=ffn,
        adaln_weight=block.adaln_proj.linear.weight.detach(),
        adaln_bias=block.adaln_proj.linear.bias.detach(),
        attention=block.attn,
    )


def extract_diffusers_h3_ffn(block) -> H3TeacherFFN:
    """Extract the shared FFN layout from a main or text-refiner block."""

    fused = block.ff.net[0].proj.weight.detach()
    up_weight, gate_weight = fused.chunk(2, dim=0)
    return H3TeacherFFN(
        gate_weight=gate_weight,
        up_weight=up_weight,
        down_weight=block.ff.net[2].weight.detach(),
        norm_weight=block.norm2.weight.detach(),
        norm_eps=float(block.norm2.eps),
    )


def identity_h3_adaln_family(ffn: H3TeacherFFN) -> H3AdaLNFamily:
    """Represent a plain pre-norm block as one identity conditioning chart."""

    zeros = torch.zeros(
        1,
        ffn.gate_weight.shape[1],
        device=ffn.gate_weight.device,
        dtype=ffn.gate_weight.dtype,
    )
    ones = torch.ones_like(zeros)
    return H3AdaLNFamily(zeros, zeros, ones, zeros, zeros, ones)


def evaluate_h3_adaln_family(
    time_embeddings: torch.Tensor,
    block: H3TeacherBlock,
) -> H3AdaLNFamily:
    """Materialize the teacher-only modulation table for one block."""

    projected = torch.nn.functional.linear(
        torch.nn.functional.silu(time_embeddings),
        block.adaln_weight,
        block.adaln_bias,
    )
    hidden = block.ffn.gate_weight.shape[1]
    rows = projected.reshape(-1, 6 * hidden)
    fields = rows.chunk(6, dim=-1)
    return H3AdaLNFamily(*fields)


def h3_rms_norm(hidden: torch.Tensor, ffn: H3TeacherFFN) -> torch.Tensor:
    """Evaluate H3's learned non-affine-denominator RMS normalization."""

    denominator = hidden.float().square().mean(dim=-1, keepdim=True)
    normalized = hidden * torch.rsqrt(denominator + ffn.norm_eps).to(hidden.dtype)
    return normalized * ffn.norm_weight


def h3_conditioned_ffn(
    normalized_hidden: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    output_gate: torch.Tensor,
    ffn: H3TeacherFFN,
) -> torch.Tensor:
    """Evaluate the exact conditioned dense FFN residual from extracted tensors."""

    modulated = normalized_hidden * (1.0 + scale) + shift
    gate = torch.nn.functional.linear(modulated, ffn.gate_weight)
    up = torch.nn.functional.linear(modulated, ffn.up_weight)
    activated = torch.nn.functional.silu(gate) * up
    return output_gate * torch.nn.functional.linear(activated, ffn.down_weight)


def h3_conditioned_ffn_from_residual(
    hidden: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    output_gate: torch.Tensor,
    ffn: H3TeacherFFN,
) -> torch.Tensor:
    """Evaluate the conditioned residual directly from a block-stream state."""

    return h3_conditioned_ffn(
        h3_rms_norm(hidden, ffn),
        shift,
        scale,
        output_gate,
        ffn,
    )


__all__ = [
    "H3AdaLNFamily",
    "H3TeacherBlock",
    "H3TeacherFFN",
    "evaluate_h3_adaln_family",
    "extract_diffusers_h3_block",
    "extract_diffusers_h3_ffn",
    "h3_conditioned_ffn",
    "h3_conditioned_ffn_from_residual",
    "h3_rms_norm",
    "identity_h3_adaln_family",
]
