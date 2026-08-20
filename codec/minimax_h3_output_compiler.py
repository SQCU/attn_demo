"""Closed-form removal of MiniMax-H3's final output AdaLN."""

from __future__ import annotations

from typing import NamedTuple

import torch

from codec.minimax_h3_affine_compiler import joint_affine_refit


class H3OutputProjectionRefit(NamedTuple):
    """Ordinary video/audio heads fitted to exact modulated teacher targets."""

    video_weight: torch.Tensor
    video_bias: torch.Tensor
    audio_weight: torch.Tensor
    audio_bias: torch.Tensor
    video_residual: torch.Tensor
    audio_residual: torch.Tensor


def refit_adaln_free_output_heads(
    student_normalized_inputs: torch.Tensor,
    teacher_hidden: torch.Tensor,
    time_embeddings: torch.Tensor,
    timestep_indices: torch.Tensor,
    teacher,
) -> H3OutputProjectionRefit:
    """Compile final timestep modulation into two ordinary affine heads.

    ``student_normalized_inputs`` includes the student's boundary timestep
    carrier and plain final RMSNorm.  The targets evaluate the official H3
    output AdaLN and both teacher heads exactly on the same captured rows.
    """

    modulation = torch.nn.functional.linear(
        torch.nn.functional.silu(time_embeddings).to(
            teacher.norm_out.linear.weight.dtype
        ),
        teacher.norm_out.linear.weight,
        teacher.norm_out.linear.bias,
    )
    shift, scale = modulation.chunk(2, dim=-1)
    teacher_normalized = teacher.norm_out.norm(teacher_hidden)
    teacher_modulated = teacher_normalized * (
        1.0 + scale.index_select(0, timestep_indices)
    ) + shift.index_select(0, timestep_indices)
    video_target = torch.nn.functional.linear(
        teacher_modulated.to(teacher.proj_out.weight.dtype),
        teacher.proj_out.weight,
        teacher.proj_out.bias,
    )
    audio_target = torch.nn.functional.linear(
        teacher_modulated.to(teacher.audio_proj_out.weight.dtype),
        teacher.audio_proj_out.weight,
        teacher.audio_proj_out.bias,
    )
    video = joint_affine_refit(student_normalized_inputs, video_target)
    audio = joint_affine_refit(student_normalized_inputs, audio_target)
    return H3OutputProjectionRefit(
        video.weight,
        video.bias,
        audio.weight,
        audio.bias,
        video.residual,
        audio.residual,
    )


__all__ = ["H3OutputProjectionRefit", "refit_adaln_free_output_heads"]
