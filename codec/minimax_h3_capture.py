"""Dense H3 block captures for compiler and student-policy correction data."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch

from codec.minimax_h3_checkpoint import H3DeployedTeacherProjectionMap
from codec.minimax_h3_task import H3TaskProgram
from codec.minimax_h3_teacher import H3AdaLNFamily


class H3TeacherBlockCapture(NamedTuple):
    """The behavior boundaries used by the sparse compiler, not every activation."""

    input: torch.Tensor
    attention_input: torch.Tensor
    attention_residual: torch.Tensor
    ffn_input: torch.Tensor
    ffn_residual: torch.Tensor
    output: torch.Tensor


class H3TeacherStackCapture(NamedTuple):
    """Ordered block captures and the final dense residual stream."""

    blocks: tuple[H3TeacherBlockCapture, ...]
    output: torch.Tensor


class H3BehaviorJVP(NamedTuple):
    value: torch.Tensor
    tangent: torch.Tensor


class H3TeacherObservationProgram(NamedTuple):
    """All task, packing, perturbation, and split choices for one observation."""

    task: H3TaskProgram
    condition_indices: torch.Tensor
    rotary: tuple[torch.Tensor, torch.Tensor]
    attention_mask: torch.Tensor | None
    jvp_directions: tuple[torch.Tensor, ...]
    fit_rows: torch.Tensor
    holdout_rows: torch.Tensor


class H3TeacherObservationArchive(NamedTuple):
    """One immutable deployed-teacher observation consumed by the compiler."""

    teacher: H3DeployedTeacherProjectionMap
    program: H3TeacherObservationProgram
    stack: H3TeacherStackCapture
    behavior_jvps: tuple[H3BehaviorJVP, ...]


def capture_h3_teacher_block(
    hidden: torch.Tensor,
    block,
    family: H3AdaLNFamily,
    condition_indices: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
) -> H3TeacherBlockCapture:
    """Execute the official H3 block algebra while retaining behavior seams."""

    attention_input = block.norm1(hidden)
    attention_input = attention_input * (
        1.0 + family.scale_attention.index_select(0, condition_indices)
    ) + family.shift_attention.index_select(0, condition_indices)
    attention_output = block.attn(attention_input, rotary, attention_mask)
    attention_residual = (
        family.gate_attention.index_select(0, condition_indices) * attention_output
    )
    after_attention = hidden + attention_residual
    ffn_input = block.norm2(after_attention)
    ffn_input = ffn_input * (
        1.0 + family.scale_ffn.index_select(0, condition_indices)
    ) + family.shift_ffn.index_select(0, condition_indices)
    ffn_output = block.ff(ffn_input)
    ffn_residual = family.gate_ffn.index_select(0, condition_indices) * ffn_output
    output = after_attention + ffn_residual
    return H3TeacherBlockCapture(
        hidden,
        attention_input,
        attention_residual,
        ffn_input,
        ffn_residual,
        output,
    )


def capture_h3_teacher_stack(
    hidden: torch.Tensor,
    blocks: tuple[torch.nn.Module, ...],
    families: tuple[H3AdaLNFamily, ...],
    condition_indices: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
) -> H3TeacherStackCapture:
    """Capture all H3 denoiser blocks in their declared construction order."""

    captures = []
    state = hidden
    for block, family in zip(blocks, families, strict=True):
        capture = capture_h3_teacher_block(
            state,
            block,
            family,
            condition_indices,
            rotary,
            attention_mask,
        )
        captures.append(capture)
        state = capture.output
    return H3TeacherStackCapture(tuple(captures), state)


def h3_behavior_jvp(
    operation: Callable[[torch.Tensor], torch.Tensor],
    hidden: torch.Tensor,
    tangent: torch.Tensor,
) -> H3BehaviorJVP:
    """Evaluate one behavior boundary and its directional derivative together."""

    value, jvp = torch.func.jvp(operation, (hidden,), (tangent,))
    return H3BehaviorJVP(value, jvp)


def observe_h3_deployed_teacher_stack(
    teacher: H3DeployedTeacherProjectionMap,
    hidden: torch.Tensor,
    blocks: tuple[torch.nn.Module, ...],
    families: tuple[H3AdaLNFamily, ...],
    program: H3TeacherObservationProgram,
) -> H3TeacherObservationArchive:
    """Capture values and perturbation responses under one authored program."""

    stack = capture_h3_teacher_stack(
        hidden,
        blocks,
        families,
        program.condition_indices,
        program.rotary,
        program.attention_mask,
    )

    def operation(state: torch.Tensor) -> torch.Tensor:
        return capture_h3_teacher_stack(
            state,
            blocks,
            families,
            program.condition_indices,
            program.rotary,
            program.attention_mask,
        ).output

    behavior_jvps = tuple(
        h3_behavior_jvp(operation, hidden, direction)
        for direction in program.jvp_directions
    )
    return H3TeacherObservationArchive(teacher, program, stack, behavior_jvps)


__all__ = [
    "H3BehaviorJVP",
    "H3TeacherObservationArchive",
    "H3TeacherObservationProgram",
    "H3TeacherBlockCapture",
    "H3TeacherStackCapture",
    "capture_h3_teacher_block",
    "capture_h3_teacher_stack",
    "h3_behavior_jvp",
    "observe_h3_deployed_teacher_stack",
]
